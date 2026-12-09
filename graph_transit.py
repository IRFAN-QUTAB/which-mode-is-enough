"""
graph_transit.py  -  step 6: public-transport layer from GTFS (frequency based, one time window)
==============================================================================================

Builds a frequency-based multilayer transit network for one analysis window (default: the city's
Thursday, 08:00-09:00) and links it to the walking layer ("one layer per line", Sfiligoj,
Massobrio & Cats 2026):
  (:TransitStop)                       a GTFS stop / platform
  (:RouteStop)                         line L at stop S, heading to next stop N
  (:TransitStop)-[:BOARD {t_wait}]->(:RouteStop)
        waiting time = half the headway of that line at that stop in the window
        (Canestrini & Giannopoulos 2025; headway = window length / departures)
  (:RouteStop)-[:RIDE {t_ride, n_trips}]->(:RouteStop)   mean in-vehicle time in the window
  (:RouteStop)-[:ALIGHT {t: 0}]->(:TransitStop)
  (:TransitStop)-[:ACCESS {distance, t_walk}]-(:SidewalkNode)   nearest sidewalk node, 1.4 m/s
Transfers = alight, walk on the sidewalk network, board again.

Feeds (folders inside --gtfs, see config.py):
  barcelona  TMB (metro, bus, funicular), google_transit (FGC), fomento_transit (Renfe, only
             Rodalies routes 51*), TBX and TBS (TRAM)
  paris      IDFM_area (Ile-de-France Mobilites, cut to the study area by prepare_paris.py gtfs)
Handled: empty stop times (interpolated by distance along the trip), padded fields (stripped),
frequencies.txt.

Two uses:
  (default)          writes the layer of the main window (08:00-09:00) to Neo4j
  --cache D --tag T  builds ANOTHER window (--start/--end) and saves it only as files in the
                     access-model cache D under tag T (ts_T, board_T, ride_T, alight_T,
                     access_T .pkl); Neo4j is only read (sidewalk nodes).  access_model.py
                     window / hourly call this themselves when a window is missing.

Example:
  python graph_transit.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
     -g ".../Data/gtfs" -b ".../0301100100_UNITATS_ADM_POLIGONS.json"
"""

import argparse
import datetime as dt
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from neo4j import GraphDatabase

import config

BATCH = 5000
MODE = {0: 'tram', 1: 'metro', 2: 'rail', 3: 'bus', 7: 'funicular'}


def read(feed_dir, name, usecols=None, **kw):
    path = os.path.join(feed_dir, name)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, dtype=str, skipinitialspace=True, keep_default_na=False, **kw)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
    if usecols:
        df = df[[c for c in usecols if c in df.columns]]
    return df


def to_sec(s):
    """'HH:MM:SS' (HH may be >= 24) -> seconds; '' -> NaN."""
    s = s.fillna('').astype(str)
    out = np.full(len(s), np.nan)
    ok = s.str.count(':') == 2
    parts = s[ok].str.split(':', expand=True).astype(float)
    out[ok.values] = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return out


def active_services(feed_dir, date):
    d = dt.datetime.strptime(date, '%Y%m%d')
    dow = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'][d.weekday()]
    sv = set()
    cal = read(feed_dir, 'calendar.txt')
    if cal is not None and len(cal):
        sv |= set(cal[(cal.start_date <= date) & (cal.end_date >= date) & (cal[dow] == '1')].service_id)
    cd = read(feed_dir, 'calendar_dates.txt')
    if cd is not None and len(cd):
        sv |= set(cd[(cd.date == date) & (cd.exception_type == '1')].service_id)
        sv -= set(cd[(cd.date == date) & (cd.exception_type == '2')].service_id)
    return sv


def load_feed(folder, code, prefix, gtfs_dir, date, area):
    fd = os.path.join(gtfs_dir, folder)
    routes = read(fd, 'routes.txt', ['route_id', 'route_short_name', 'route_type'])
    trips = read(fd, 'trips.txt', ['route_id', 'service_id', 'trip_id'])
    stops = read(fd, 'stops.txt', ['stop_id', 'stop_name', 'stop_lat', 'stop_lon'])
    sv = active_services(fd, date)
    trips = trips[trips.service_id.isin(sv)]
    if prefix:
        trips = trips[trips.route_id.str.startswith(prefix)]
    tids = set(trips.trip_id)

    chunks = []
    for ch in pd.read_csv(os.path.join(fd, 'stop_times.txt'), dtype=str, chunksize=1_000_000,
                          skipinitialspace=True, keep_default_na=False):
        ch.columns = [c.strip() for c in ch.columns]
        ch = ch[['trip_id', 'arrival_time', 'departure_time', 'stop_id', 'stop_sequence']]
        for c in ch.columns:
            ch[c] = ch[c].str.strip()
        chunks.append(ch[ch.trip_id.isin(tids)])
    st = pd.concat(chunks, ignore_index=True)
    st['seq'] = st.stop_sequence.astype(int)
    st['arr'] = to_sec(st.arrival_time)
    st['dep'] = to_sec(st.departure_time)
    st['arr'] = st['arr'].fillna(st['dep'])
    st['dep'] = st['dep'].fillna(st['arr'])

    stops['lat'] = stops.stop_lat.astype(float)
    stops['lon'] = stops.stop_lon.astype(float)
    st = st.merge(stops[['stop_id', 'lat', 'lon']], on='stop_id', how='left')
    st = st.dropna(subset=['lat']).sort_values(['trip_id', 'seq']).reset_index(drop=True)

    # --- interpolate missing times by distance along the trip -----------------
    n_missing = int(st['dep'].isna().sum())
    if n_missing:
        g = gpd.GeoSeries(gpd.points_from_xy(st.lon, st.lat), crs=4326).to_crs(25831)
        x, y = g.x.values, g.y.values
        same = st.trip_id.values[1:] == st.trip_id.values[:-1]
        step = np.r_[0.0, np.where(same, np.hypot(np.diff(x), np.diff(y)), 0.0)]
        st['cum'] = pd.Series(step).groupby(st.trip_id.values).cumsum().values
        filled_arr = st['arr'].values.copy()
        filled_dep = st['dep'].values.copy()
        for _, idx in st.groupby('trip_id').indices.items():
            d = st['dep'].values[idx]
            m = np.isnan(d)
            if m.any() and (~m).sum() >= 2:
                c = st['cum'].values[idx]
                v = np.interp(c[m], c[~m], d[~m])
                filled_arr[idx[m]] = v
                filled_dep[idx[m]] = v
        st['arr'], st['dep'] = filled_arr, filled_dep
        st = st.dropna(subset=['dep'])
    print(f"  {code}: {len(trips)} trips on {date}, {len(st)} stop events, "
          f"{n_missing} missing times interpolated")

    # --- frequency-based trips (e.g. TMB funicular) ---------------------------
    freq = read(fd, 'frequencies.txt')
    freq_trips = {}
    if freq is not None and len(freq):
        freq['s'] = to_sec(freq.start_time)
        freq['e'] = to_sec(freq.end_time)
        freq['h'] = freq.headway_secs.astype(float)
        for r in freq.itertuples():
            if r.trip_id in tids:
                freq_trips.setdefault(r.trip_id, []).append((r.s, r.e, r.h))

    st = st.merge(trips[['trip_id', 'route_id']], on='trip_id')
    st = st.merge(routes[['route_id', 'route_short_name', 'route_type']], on='route_id', how='left')

    # stop inside the study area?
    pts = gpd.GeoSeries(gpd.points_from_xy(st.lon, st.lat), crs=4326).to_crs(25831)
    st['inside'] = pts.within(area).values
    st['feed'] = code
    stops['feed'] = code
    return st, stops, freq_trips


def build_layer(st, freq_trips, w0, w1):
    """Return RouteStop, BOARD, RIDE, ALIGHT tables for the window [w0, w1)."""
    st = st.sort_values(['trip_id', 'seq']).reset_index(drop=True)
    nxt = st.groupby('trip_id').shift(-1)
    nxt2 = st.groupby('trip_id').shift(-2)
    seg = pd.DataFrame({
        'feed': st.feed, 'trip_id': st.trip_id, 'route_id': st.route_id,
        'route_short_name': st.route_short_name, 'route_type': st.route_type,
        'stop': st.stop_id, 'next': nxt.stop_id, 'next2': nxt2.stop_id.fillna('END'),
        'dep': st.dep, 'arr_next': nxt.arr,
        'inside': st.inside & nxt.inside.fillna(False).astype(bool),
    }).dropna(subset=['next'])
    seg = seg[seg.inside]

    # frequency trips: shift their template so that the first departure
    # falls in the window, count departures from headway
    seg['is_freq'] = seg.trip_id.isin(freq_trips.keys())
    reg = seg[~seg.is_freq & (seg.dep >= w0) & (seg.dep < w1)].copy()
    reg['n'] = 1.0
    fr_rows = []
    for tid, specs in freq_trips.items():
        s = seg[seg.trip_id == tid]
        if s.empty:
            continue
        for (fs, fe, h) in specs:
            overlap = max(0.0, min(fe, w1) - max(fs, w0))
            if overlap > 0:
                t = s.copy()
                t['n'] = overlap / h
                fr_rows.append(t)
    win = pd.concat([reg] + fr_rows, ignore_index=True) if fr_rows else reg
    win['ride'] = (win.arr_next - win.dep).clip(lower=1.0)

    key = lambda f, r, s, n: f + '|' + r + '|' + s + '|' + n
    win['rs_from'] = [key(*v) for v in zip(win.feed, win.route_id, win.stop, win.next)]
    win['rs_to'] = [key(*v) for v in zip(win.feed, win.route_id, win.next, win.next2)]

    # BOARD: departures per RouteStop in the window -> headway -> wait
    board = win.groupby(['rs_from', 'feed', 'route_id', 'route_short_name', 'route_type', 'stop'],
                        dropna=False).n.sum().reset_index()
    board['headway'] = (w1 - w0) / board.n
    board['wait'] = board.headway / 2.0

    ride = win.groupby(['rs_from', 'rs_to']).agg(t_ride=('ride', 'mean'), n_trips=('n', 'sum')).reset_index()

    # RouteStop nodes = all rs_from + rs_to
    a = win[['rs_from', 'feed', 'route_id', 'route_short_name', 'route_type', 'stop']].rename(columns={'rs_from': 'rs'})
    b = win[['rs_to', 'feed', 'route_id', 'route_short_name', 'route_type', 'next']].rename(
        columns={'rs_to': 'rs', 'next': 'stop'})
    rs = pd.concat([a, b]).drop_duplicates('rs')
    alight = rs[['rs', 'feed', 'stop']]
    return rs, board, ride, alight


class App:
    def __init__(self, uri, user, pwd):
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd), notifications_min_severity="OFF")

    def close(self):
        self.driver.close()

    def run(self, q, **p):
        with self.driver.session() as s:
            return list(s.run(q, **p))

    def write(self, q, rows, label):
        t0 = time.time()
        for i in range(0, len(rows), BATCH):
            with self.driver.session() as s:
                s.execute_write(lambda tx: tx.run(q, rows=rows[i:i + BATCH]).consume())
        print(f"  {label}: {len(rows)} written ({time.time() - t0:.0f} s)")


Q_STOP = """UNWIND $rows AS r
CREATE (:TransitStop {stop_key: r.k, feed: r.feed, stop_id: r.sid, name: r.name,
        modes: r.modes, lat: r.lat, lon: r.lon, location: point({latitude: r.lat, longitude: r.lon})})"""


Q_RS = """UNWIND $rows AS r
CREATE (:RouteStop {rs_key: r.k, feed: r.feed, route_id: r.route, line: r.line, mode: r.mode, stop_key: r.stop})"""


Q_BOARD = """UNWIND $rows AS r
MATCH (s:TransitStop {stop_key: r.stop}), (x:RouteStop {rs_key: r.rs})
CREATE (s)-[:BOARD {t_wait: r.wait, headway: r.hw, departures: r.n}]->(x)"""


Q_RIDE = """UNWIND $rows AS r
MATCH (a:RouteStop {rs_key: r.a}), (b:RouteStop {rs_key: r.b})
CREATE (a)-[:RIDE {t_ride: r.t, n_trips: r.n}]->(b)"""


Q_ALIGHT = """UNWIND $rows AS r
MATCH (x:RouteStop {rs_key: r.rs}), (s:TransitStop {stop_key: r.stop})
CREATE (x)-[:ALIGHT {t: 0.0}]->(s)"""


Q_ACCESS = """UNWIND $rows AS r
MATCH (s:TransitStop {stop_key: r.stop}), (w:SidewalkNode {sw_id: r.sw})
CREATE (w)-[:ACCESS {distance: r.d, t_walk: r.t}]->(s)
CREATE (s)-[:ACCESS {distance: r.d, t_walk: r.t}]->(w)"""



def study_area(boundary, buffer_m):
    adm = gpd.read_file(boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    city = adm[adm['TIPUS_UA'] == 'TERME'].to_crs(25831).geometry
    city = city.union_all() if hasattr(city, 'union_all') else city.unary_union
    return city, city.buffer(buffer_m)


def read_feeds(feeds, gtfs, date, area):
    all_st, all_stops, all_freq = [], [], {}
    for folder, code, prefix in feeds:
        if not os.path.isdir(os.path.join(gtfs, folder)):
            print(f"  WARNING: folder {folder} not found - skipped")
            continue
        st, stops, fq = load_feed(folder, code, prefix, gtfs, date, area)
        st['stop_id'] = code + '|' + st['stop_id']
        stops['stop_key'] = code + '|' + stops['stop_id']
        all_st.append(st)
        all_stops.append(stops)
        all_freq.update(fq)
    return pd.concat(all_st, ignore_index=True), pd.concat(all_stops, ignore_index=True), all_freq


def report(board, stops, start, end):
    board['mode'] = board.route_type.map(lambda v: MODE.get(int(v), 'other') if str(v).isdigit() else 'other')
    print(f"\n=== Transit layer summary (window {start}-{end}) ===")
    for f in board.feed.unique():
        b = board[board.feed == f]
        print(f"  {f:6s}: {stops[stops.stop_key.str.startswith(f + '|')].shape[0]:5d} stops, "
              f"{b.route_id.nunique():4d} lines")
    print("  Mean / median waiting time by mode (min):")
    for m, g in board.groupby('mode'):
        print(f"    {m:10s}: mean {g.wait.mean() / 60:5.1f}, median {g.wait.median() / 60:5.1f}  "
              f"(n = {len(g)} line-stop-directions)")


def nearest_sidewalk(app, stops, max_access_m):
    sw = pd.DataFrame([r.data() for r in app.run(
        "MATCH (w:SidewalkNode) RETURN w.sw_id AS sw, w.lat AS lat, w.lon AS lon")])
    swg = gpd.GeoDataFrame(sw, geometry=gpd.points_from_xy(sw.lon, sw.lat), crs=4326).to_crs(25831)
    sg = gpd.GeoDataFrame(stops[['stop_key']].reset_index(drop=True),
                          geometry=gpd.points_from_xy(stops.lon.astype(float), stops.lat.astype(float)),
                          crs=4326).to_crs(25831)
    near = gpd.sjoin_nearest(sg, swg[['sw', 'geometry']], how='inner', max_distance=max_access_m, distance_col='d')
    return sg, near.sort_values('d').drop_duplicates('stop_key')


def save_window(o):
    """Build the transit layer for window o.start-o.end and save it as tag o.tag in o.cache
    (Neo4j is only read).  For 08:00-09:00 the files equal the ones exported from Neo4j."""
    t_start = time.time()
    feeds = config.get(o.city)['feeds']
    w0 = int(o.start[:2]) * 3600 + int(o.start[3:5]) * 60
    w1 = int(o.end[:2]) * 3600 + int(o.end[3:5]) * 60
    city, area = study_area(o.boundary, o.buffer_m)
    print(f"Reading GTFS for {o.date}, window {o.start}-{o.end} ...")
    st, stops, freq = read_feeds(feeds, o.gtfs, o.date, area)
    rs, board, ride, alight = build_layer(st, freq, w0, w1)
    stops = stops[stops.stop_key.isin(set(rs.stop))].drop_duplicates('stop_key').copy()
    report(board, stops, o.start, o.end)
    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    _, near = nearest_sidewalk(app, stops, o.max_access_m)
    app.close()
    os.makedirs(o.cache, exist_ok=True)
    out = {
        'ts': pd.DataFrame({'id': stops.stop_key.values, 'lat': stops.lat.astype(float).values,
                            'lon': stops.lon.astype(float).values}),
        'board': pd.DataFrame({'ts': board.stop.values, 'rs': board.rs_from.values,
                               't': board.wait.astype(float).round(1).values}),
        'ride': pd.DataFrame({'a': ride.rs_from.values, 'b': ride.rs_to.values,
                              't': ride.t_ride.astype(float).round(1).values}),
        'alight': pd.DataFrame({'rs': alight.rs.values, 'ts': alight.stop.values}),
        'access': pd.DataFrame({'sw': near.sw.astype(int).values, 'ts': near.stop_key.values,
                                'd': near.d.astype(float).round(2).values}),
    }
    print(f"\nSaving window {o.start}-{o.end} as tag '{o.tag}' in {o.cache} (Neo4j not changed):")
    for k, df in out.items():
        df.to_pickle(os.path.join(o.cache, f'{k}_{o.tag}.pkl'))
        print(f"  {k}_{o.tag}.pkl: {len(df)} rows")
    print(f"Execution time: {time.time() - t_start:.1f} s")


def add_options(ap):
    config.add_city_arg(ap)
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--gtfs', '-g', required=True, help='Data/gtfs (one folder per feed, see config.py)')
    ap.add_argument('--boundary', '-b', required=True, help='administrative units (TERME), EPSG:25831')
    ap.add_argument('--buffer_m', type=float, default=4000, help='same buffer as the road layer')
    ap.add_argument('--date', default=None, help='analysis day YYYYMMDD (default: config.py)')
    ap.add_argument('--start', default='08:00', help='window start HH:MM (default 08:00)')
    ap.add_argument('--end', default='09:00', help='window end HH:MM (default 09:00)')
    ap.add_argument('--max_access_m', type=float, default=300, help='stop -> sidewalk link max distance')
    return ap


def main():
    ap = add_options(argparse.ArgumentParser(description='GTFS transit layer (frequency-based, one window).'))
    ap.add_argument('--walk_ms', type=float, default=1.4)
    ap.add_argument('--cache', default=None, help='save this window to the access cache instead of Neo4j')
    ap.add_argument('--tag', default=None, help='window name in the cache, e.g. 1011')
    ap.add_argument('--force', action='store_true')
    o = ap.parse_args()
    o.date = o.date or config.get(o.city)['date']
    config.check_date(o.date)
    if o.cache:
        if not o.tag:
            raise SystemExit('--cache needs --tag')
        save_window(o)
        return
    t_start = time.time()
    feeds = config.get(o.city)['feeds']
    w0 = int(o.start[:2]) * 3600 + int(o.start[3:5]) * 60
    w1 = int(o.end[:2]) * 3600 + int(o.end[3:5]) * 60

    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    if app.run("MATCH (n:SidewalkNode) RETURN count(n) AS c")[0]['c'] == 0:
        app.close()
        raise SystemExit("No SidewalkNode found - run graph_sidewalks.py first.")
    n_ts = app.run("MATCH (n:TransitStop) RETURN count(n) AS c")[0]['c']
    if n_ts > 0 and not o.force:
        app.close()
        raise SystemExit(f"{n_ts} TransitStop nodes already exist. Delete the transit layer first:\n"
                         "  MATCH (n) WHERE n:TransitStop OR n:RouteStop DETACH DELETE n")

    city, area = study_area(o.boundary, o.buffer_m)
    print(f"Reading GTFS for {o.date}, window {o.start}-{o.end} ...")
    st, stops, all_freq = read_feeds(feeds, o.gtfs, o.date, area)
    rs, board, ride, alight = build_layer(st, all_freq, w0, w1)

    used = set(rs.stop)
    stops = stops[stops.stop_key.isin(used)].drop_duplicates('stop_key').copy()
    modes = (rs.assign(m=rs.route_type.map(lambda v: MODE.get(int(v), 'other') if str(v).isdigit() else 'other'))
               .groupby('stop').m.agg(lambda s: sorted(set(s))))
    stops['modes'] = stops.stop_key.map(modes)
    report(board, stops, o.start, o.end)

    print("\nWriting to Neo4j ...")
    for q in ["CREATE INDEX IF NOT EXISTS FOR (n:TransitStop) ON (n.stop_key)",
              "CREATE INDEX IF NOT EXISTS FOR (n:RouteStop) ON (n.rs_key)",
              "CREATE POINT INDEX IF NOT EXISTS FOR (n:TransitStop) ON (n.location)"]:
        app.run(q)
    app.run("CALL db.awaitIndexes(300)")
    app.write(Q_STOP, [dict(k=r.stop_key, feed=r.feed, sid=r.stop_id, name=r.stop_name,
                            modes=r.modes if isinstance(r.modes, list) else [],
                            lat=float(r.lat), lon=float(r.lon)) for r in stops.itertuples()], 'TransitStop')
    app.write(Q_RS, [dict(k=r.rs, feed=r.feed, route=r.route_id, line=r.route_short_name,
                          mode=MODE.get(int(r.route_type), 'other') if str(r.route_type).isdigit() else 'other',
                          stop=r.stop) for r in rs.itertuples()], 'RouteStop')
    app.write(Q_BOARD, [dict(stop=r.stop, rs=r.rs_from, wait=round(float(r.wait), 1),
                             hw=round(float(r.headway), 1), n=round(float(r.n), 2))
                        for r in board.itertuples()], 'BOARD')
    app.write(Q_RIDE, [dict(a=r.rs_from, b=r.rs_to, t=round(float(r.t_ride), 1), n=round(float(r.n_trips), 2))
                       for r in ride.itertuples()], 'RIDE')
    app.write(Q_ALIGHT, [dict(rs=r.rs, stop=r.stop) for r in alight.itertuples()], 'ALIGHT')

    sg, near = nearest_sidewalk(app, stops, o.max_access_m)
    app.write(Q_ACCESS, [dict(stop=r.stop_key, sw=int(r.sw), d=round(float(r.d), 2),
                              t=round(float(r.d) / o.walk_ms, 2)) for r in near.itertuples()],
              'ACCESS (x2 directions)')
    in_city = sg.within(city)
    no_acc_city = int((in_city & ~sg.stop_key.isin(near.stop_key)).sum())
    print(f"  access distance: median {near.d.median():.1f} m, 95th pct {near.d.quantile(0.95):.1f} m")
    print(f"  stops inside the city without a sidewalk node within {o.max_access_m:.0f} m: {no_acc_city}")
    print(f"  stops in the buffer (outside the city, no sidewalk data): {int((~in_city).sum())}")

    r = app.run("""MATCH (s:TransitStop) WITH count(s) AS stops
                   MATCH (x:RouteStop) WITH stops, count(x) AS rs
                   MATCH ()-[b:BOARD]->() WITH stops, rs, count(b) AS board
                   MATCH ()-[d:RIDE]->() WITH stops, rs, board, count(d) AS ride
                   MATCH ()-[a:ACCESS]->() RETURN stops, rs, board, ride, count(a) AS access""")[0]
    print("\n=== Transit layer in Neo4j ===")
    for k in ['stops', 'rs', 'board', 'ride', 'access']:
        print(f"  {k:7s}: {r[k]}")
    app.close()
    print(f"Execution time: {time.time() - t_start:.1f} s")


if __name__ == '__main__':
    main()
