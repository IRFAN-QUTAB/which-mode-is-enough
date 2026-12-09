"""
access_model.py  -  step 8: 15-minute access, minimum sufficient mode, realism penalty
=====================================================================================

Sub-commands:
  export  reads the whole multilayer graph from Neo4j ONCE and saves it in a cache folder
          (pickle).  Run it again only if the graph changes.
  run     computes, from the cache, the minutes from every sidewalk node (origin = residents) to
          the nearest facility of each of the 11 services, for each mode and scenario, and
          writes CSV results (optionally the main labels to Neo4j).
  window  the same for another transit time window (main + 65+ scenarios); the window's transit
          layer is built with graph_transit.py if it is not yet in the cache (Neo4j only read).
  hourly  window for every hour 07-23 with the hour's car congestion (TomTom 2025) ->
          hourly_summary.csv.

Method
------
* Multi-source Dijkstra on the REVERSED graph from all facilities of one service
  (scipy.sparse.csgraph, min_only): one run gives every node its minutes to the nearest
  facility.  Search limit 30 min, so 10/15/20-min thresholds can be read.
* State-expanded graph ("one vehicle use"): walking layer BEFORE the vehicle, vehicle layer,
  walking layer AFTER the vehicle.  Parking / bike lock time is paid exactly once.
* Modes
    walk     WALKING NETWORK = sidewalk network (WALK) + INTERLAYER + NEAR_WALK, plus
               - OSM pedestrian ways (footway, pedestrian street, living street, path, steps,
                 corridor, bridleway): always walkable.  They are pedestrian squares,
                 shared-surface streets, crossings, footbridges and stairs that the sidewalk data
                 do not contain (an audit of 50 places, see sidewalk_audit.py, found 78 % of
                 the sidewalk-rule barriers to be such ways).  For the 65+ runs (flat speed
                 < 1.4 m/s) steps are not used.
               - OSM road edges where the sidewalk data have no coverage (no sidewalk edge
                 within 25 m, or outside the municipality); never motorway / trunk / cycleway.
             --network sidewalk_only gives the original rule without OSM pedestrian ways
             (scenario 'sidewalk_only' in run --scenarios all; sensitivity).
             POIs without NEAR_WALK are reached through their NEAR_BIKE junction.
    bike     walk -> unlock 30 s -> bike on bike-allowed ROUTE edges (one-way rules + contraflow;
             LTS <= 2 in the realistic case) -> lock 30 s -> walk.  15 km/h, Parkin & Rotheram
             slope rule; if slower than walking the cyclist pushes.
    transit  walk + ACCESS + BOARD (half-headway wait) + RIDE + ALIGHT (+ walking transfers).
             Stops without ACCESS (buffer) are linked to the nearest road junction within 300 m.
    car      walk -> car on driveable ROUTE edges with t_car x (1 + congestion) -> parking
             time -> walk.
* Walking speed: Tobler, scaled so that flat = 1.4 m/s (0.75 m/s = 2.7 km/h for the 65+ run).
  Slope = dz / max(length, 10 m), capped at +/-25 %.  Short links are walked on the flat.
* Label (per node, threshold T): walking-sufficient -> cycling-dependent (low stress) ->
  transit-dependent -> car-dependent -> underserved = the first mode that reaches ALL 11
  services within T.  Also stored: number of services reached per mode.

Scenarios (run --scenarios all)
-------------------------------
  main          realistic: walking network above, LTS<=2, waiting, congestion (city, morning) +
                parking 5 min, slope
  apparent      none of the five constraints (road walking, any street for bikes, no waiting,
                free-flow car without parking, flat terrain)
  add_<c>       apparent + one constraint c       (c = sidewalk, lts, wait, carc, slope)
  drop_<c>      main without one constraint c
  elderly       main with walking 0.75 m/s (weighted by pop65)
  bike12 / bike16, park0 / park10 / park15, freeflow (congestion 0)
  nobuffer      OSM services in the buffer not used as destinations
  nofill        walking strictly on the sidewalk network (no OSM road fill, no pedestrian ways)
  sidewalk_only main without the OSM pedestrian ways (original rule; sensitivity)

Outputs (--out, default <city folder>/Results/access)
  minutes_<scenario>.csv.gz    sw_id + minutes per mode x service (empty = more than 30 min)
  labels_<scenario>.csv.gz     sw_id, population, pop65, district, barri, label_T10/15/20,
                               n_<mode>_T15 (services reached)
  summary.csv                  population shares per label for every scenario x threshold
  by_district.csv, by_barri.csv  label shares for main and elderly (T = 15)
  decomposition.csv            realism penalty (one-at-a-time and all-but-one)

Examples
  python access_model.py export --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
        -b ".../0301100100_UNITATS_ADM_POLIGONS.json" --cache ".../Data/access_cache"
  python access_model.py run --city barcelona --cache ".../Data/access_cache" --out ".../Results/access"
  python access_model.py window --city barcelona --cache ".../Data/access_cache" --start 10:00 --end 11:00 --tag 1011
  python access_model.py hourly --city barcelona --cache ".../Data/access_cache"
"""

import argparse
import copy
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from neo4j import GraphDatabase
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import config

SERVICES = ['social_services', 'library', 'cap', 'secondary_school', 'elderly_day_centre',
            'primary_school', 'pre_kindergarten', 'metro_tram_stop', 'supermarket',
            'pharmacy', 'bus_stop']
MODES = ['walk', 'bike', 'transit', 'car']
LABELS = ['walking-sufficient', 'cycling-dependent', 'transit-dependent',
          'car-dependent', 'underserved']
NO_WALK_HW = ('motorway', 'trunk', 'cycleway')       # substring match on highway
LIMIT_S = 30 * 60
FILL_M = 25.0
EPS = 1e-6
PED_HW = ('footway', 'pedestrian', 'living_street', 'path', 'steps', 'corridor', 'bridleway')
ADULT_V = 1.4                                       # flat walking speed below this = 65+ run (no steps)


# ============================================================================
#  EXPORT  (Neo4j -> cache)
# ============================================================================

def q(session, query, cols):
    data = {c: [] for c in cols}
    for rec in session.run(query):
        for c in cols:
            data[c].append(rec[c])
    return pd.DataFrame(data)


def export(o):
    t0 = time.time()
    os.makedirs(o.cache, exist_ok=True)
    drv = GraphDatabase.driver(o.neo4jURL, auth=(o.neo4juser, o.neo4jpwd), notifications_min_severity="OFF")
    with drv.session() as s:
        def get(name, query, cols):
            t = time.time()
            df = q(s, query, cols)
            df.to_pickle(os.path.join(o.cache, f'{name}.pkl'))
            print(f"  {name:12s}: {len(df):>9d} rows ({time.time() - t:.0f} s)")
        if not o.only_transit:
            get('sw', """MATCH (n:SidewalkNode) RETURN n.sw_id AS id, n.lat AS lat, n.lon AS lon,
                         n.elev AS z, n.population AS pop, n.pop65 AS pop65,
                         n.district AS district, n.barri AS barri""",
                ['id', 'lat', 'lon', 'z', 'pop', 'pop65', 'district', 'barri'])
            get('walk', """MATCH (a:SidewalkNode)-[w:WALK]->(b:SidewalkNode)
                           RETURN a.sw_id AS a, b.sw_id AS b, w.length AS len""", ['a', 'b', 'len'])
            get('rj', """MATCH (n:RoadJunction) WHERE n.lat IS NOT NULL
                         RETURN n.osmnode_id AS id, n.lat AS lat, n.lon AS lon, n.elev AS z""",
                ['id', 'lat', 'lon', 'z'])
            get('route', """MATCH (a:RoadJunction)-[r:ROUTE]->(b:RoadJunction)
                            RETURN a.osmnode_id AS u, b.osmnode_id AS v, toFloat(r.length) AS len,
                                   toString(r.highway) AS hw, r.driveable AS drv,
                                   r.bike_allowed AS bike, r.lts AS lts, r.t_car AS tcar,
                                   r.contraflow AS cf""",
                ['u', 'v', 'len', 'hw', 'drv', 'bike', 'lts', 'tcar', 'cf'])
            get('inter', """MATCH (w:SidewalkNode)-[i:INTERLAYER]->(j:RoadJunction)
                            RETURN w.sw_id AS sw, j.osmnode_id AS rj, i.distance AS d""", ['sw', 'rj', 'd'])
            get('poi', """MATCH (p:POI) RETURN p.poi_id AS id, p.poi_type AS type, p.source AS src,
                          p.in_city AS city""", ['id', 'type', 'src', 'city'])
            t = time.time()
            pxy = q(s, "MATCH (p:POI) RETURN p.poi_id AS id, p.lat AS lat, p.lon AS lon", ['id', 'lat', 'lon'])
            pxy.set_index('id').to_pickle(os.path.join(o.cache, 'poi_xy.pkl'))
            print(f"  {'poi_xy':12s}: {len(pxy):>9d} rows ({time.time() - t:.0f} s)")
            get('nwalk', """MATCH (p:POI)-[x:NEAR_WALK]->(w:SidewalkNode)
                            RETURN p.poi_id AS p, w.sw_id AS n, x.distance AS d""", ['p', 'n', 'd'])
            get('nbike', """MATCH (p:POI)-[x:NEAR_BIKE]->(j:RoadJunction)
                            RETURN p.poi_id AS p, j.osmnode_id AS n, x.distance AS d""", ['p', 'n', 'd'])
            get('ncar', """MATCH (p:POI)-[x:NEAR_CAR]->(j:RoadJunction)
                           RETURN p.poi_id AS p, j.osmnode_id AS n, x.distance AS d""", ['p', 'n', 'd'])
        tag = o.tag
        get(f'ts_{tag}', """MATCH (s:TransitStop) RETURN s.stop_key AS id, s.lat AS lat, s.lon AS lon""",
            ['id', 'lat', 'lon'])
        get(f'board_{tag}', """MATCH (s:TransitStop)-[b:BOARD]->(x:RouteStop)
                               RETURN s.stop_key AS ts, x.rs_key AS rs, b.t_wait AS t""", ['ts', 'rs', 't'])
        get(f'ride_{tag}', """MATCH (a:RouteStop)-[r:RIDE]->(b:RouteStop)
                              RETURN a.rs_key AS a, b.rs_key AS b, r.t_ride AS t""", ['a', 'b', 't'])
        get(f'alight_{tag}', """MATCH (x:RouteStop)-[:ALIGHT]->(s:TransitStop)
                                RETURN x.rs_key AS rs, s.stop_key AS ts""", ['rs', 'ts'])
        get(f'access_{tag}', """MATCH (w:SidewalkNode)-[a:ACCESS]->(s:TransitStop)
                                RETURN w.sw_id AS sw, s.stop_key AS ts, a.distance AS d""", ['sw', 'ts', 'd'])
    drv.close()
    if not o.only_transit:
        adm = gpd.read_file(o.boundary)
        if adm.crs is None or adm.total_bounds[0] > 1000:
            adm = adm.set_crs(25831, allow_override=True)
        city = adm[adm['TIPUS_UA'] == 'TERME'].to_crs(25831).geometry
        city = city.union_all() if hasattr(city, 'union_all') else city.unary_union
        pd.to_pickle(city, os.path.join(o.cache, 'city.pkl'))
    print(f"Cache written to {o.cache} ({time.time() - t0:.0f} s)")


# ============================================================================
#  STATIC NETWORK DATA (built once per run)
# ============================================================================

def utm(lat, lon):
    g = gpd.GeoSeries(gpd.points_from_xy(np.asarray(lon, float), np.asarray(lat, float)), crs=4326).to_crs(25831)
    return g.x.values, g.y.values


class Net:
    def __init__(self, cache, tag):
        L = lambda n: pd.read_pickle(os.path.join(cache, f'{n}.pkl'))
        t0 = time.time()
        sw, rj = L('sw'), L('rj')
        self.Ns, self.Nr = len(sw), len(rj)
        self.sw = sw.reset_index(drop=True)
        swi = {v: i for i, v in enumerate(sw['id'].tolist())}
        rji = {v: i for i, v in enumerate(rj['id'].tolist())}
        self.zs = sw['z'].astype(float).values
        self.zr = rj['z'].astype(float).values
        sx, sy = utm(sw.lat, sw.lon)
        rx, ry = utm(rj.lat, rj.lon)

        # --- sidewalk WALK edges (both directions are stored) ---------------------------
        w = L('walk')
        self.wa = w['a'].map(swi).values.astype(np.int64)
        self.wb = w['b'].map(swi).values.astype(np.int64)
        self.wl = w['len'].astype(float).values

        # --- road ROUTE edges ---------------------------------------------------------------
        r = L('route')
        keys = list(rji)
        ok = r['u'].isin(keys) & r['v'].isin(keys)
        r = r[ok].reset_index(drop=True)
        self.ru = r['u'].map(rji).values.astype(np.int64)
        self.rv = r['v'].map(rji).values.astype(np.int64)
        self.rl = r['len'].astype(float).values
        hw = r['hw'].fillna('').astype(str)
        self.r_drv = (r['drv'] == True).values & ~(r['cf'] == True).values
        self.r_bike = (r['bike'] == True).values
        self.r_lts = pd.to_numeric(r['lts'], errors='coerce').fillna(9).values
        self.r_tcar = pd.to_numeric(r['tcar'], errors='coerce').values
        self.r_walk = ~hw.str.contains('|'.join(NO_WALK_HW)).values & ~(r['cf'] == True).values
        car_hw = hw.str.contains('motorway|trunk').values

        # sidewalk-gap fill: walkable road edge whose midpoint is > 25 m from every sidewalk
        # edge, or which lies outside the municipality (no sidewalk data there)
        city = L('city')
        mx = (rx[self.ru] + rx[self.rv]) / 2
        my = (ry[self.ru] + ry[self.rv]) / 2
        mid = shapely.points(mx, my)
        segs = shapely.linestrings(np.stack([np.c_[sx[self.wa], sy[self.wa]],
                                             np.c_[sx[self.wb], sy[self.wb]]], axis=1))
        tree = shapely.STRtree(segs)
        near = np.zeros(len(mid), bool)
        idx = np.where(self.r_walk)[0]
        hit = tree.query(mid[idx], predicate='dwithin', distance=FILL_M)[0]
        near[idx[np.unique(hit)]] = True
        shapely.prepare(city)
        inside = shapely.contains(city, mid)
        self.r_fill = self.r_walk & (~near | ~inside)
        print(f"  road edges: {len(self.ru)}; walkable {self.r_walk.sum()}, "
              f"sidewalk-gap fill {self.r_fill.sum()} ({(self.r_fill & inside).sum()} inside the city)")
        # OSM pedestrian ways: always walkable (steps not for the 65+ runs)
        ped = hw.str.contains('|'.join(PED_HW)).values & self.r_walk
        steps = hw.str.contains('steps').values & self.r_walk
        self.r_fill_pw = self.r_fill | ped
        self.r_fill_pw_nosteps = self.r_fill | (ped & ~steps)
        print(f"  OSM pedestrian ways added to the walking network: {(ped & ~self.r_fill).sum()} edges "
              f"({(steps & ~self.r_fill).sum()} steps, not used below {ADULT_V} m/s)")

        # --- INTERLAYER (deduplicated sidewalk <-> junction) -------------------------------
        it = L('inter').drop_duplicates(['sw', 'rj'])
        self.ia = it['sw'].map(swi).values.astype(np.int64)
        self.ib = it['rj'].map(rji).values.astype(np.int64)
        self.idist = it['d'].astype(float).values

        # junction flags
        self.j_bike = np.zeros(self.Nr, bool)
        self.j_bike[self.ru[self.r_bike]] = True
        self.j_bike[self.rv[self.r_bike]] = True
        self.j_car = np.zeros(self.Nr, bool)
        self.j_car[self.ru[self.r_drv & ~car_hw]] = True
        self.j_car[self.rv[self.r_drv & ~car_hw]] = True

        # nearest WALKABLE junction (INTERLAYER may point to a junction that only has
        # cycleway / trunk edges, which pedestrians do not use)
        wj = np.unique(np.r_[self.ru[self.r_walk], self.rv[self.r_walk]])
        self.wj_tree = shapely.STRtree(shapely.points(rx[wj], ry[wj]))
        (a, b), d = self.wj_tree.query_nearest(shapely.points(sx, sy), max_distance=300,
                                               return_distance=True, all_matches=False)
        self.sj_s, self.sj_j, self.sj_d = a, wj[b], d
        print(f"  sidewalk nodes linked to a walkable road junction (<= 300 m): {len(a)} / {self.Ns}")

        # --- POIs and their links -------------------------------------------------------------
        poi = L('poi').reset_index(drop=True)
        self.poi = poi
        self.Np = len(poi)
        pi = {v: i for i, v in enumerate(poi['id'].tolist())}
        nw, nb, nc = L('nwalk'), L('nbike'), L('ncar')
        self.nw_p, self.nw_n, self.nw_d = nw['p'].map(pi).values, nw['n'].map(swi).values, nw['d'].astype(float).values
        self.nb_p, self.nb_n, self.nb_d = nb['p'].map(pi).values, nb['n'].map(rji).values, nb['d'].astype(float).values
        self.nc_p, self.nc_n, self.nc_d = nc['p'].map(pi).values, nc['n'].map(rji).values, nc['d'].astype(float).values
        has_w = np.zeros(self.Np, bool)
        has_w[self.nw_p] = True
        # POI -> nearest walkable junction (walking egress on the road network; for POIs
        # without NEAR_WALK also in the sidewalk case)
        pxy = pd.read_pickle(os.path.join(cache, 'poi_xy.pkl')) if os.path.exists(
            os.path.join(cache, 'poi_xy.pkl')) else None
        if pxy is None:
            raise SystemExit("poi_xy.pkl missing in the cache - run 'export' again.")
        px, py = utm(pxy.loc[poi['id'], 'lat'].values, pxy.loc[poi['id'], 'lon'].values)
        (a, b), d = self.wj_tree.query_nearest(shapely.points(px, py), return_distance=True, all_matches=False)
        self.pj_p, self.pj_j, self.pj_d = a, wj[b], d
        self.pj_nowalk = ~has_w[a]

        # --- transit (one time window = tag) ----------------------------------------------------
        ts = L(f'ts_{tag}').reset_index(drop=True)
        tsi = {v: i for i, v in enumerate(ts['id'].tolist())}
        bo, ri, al, ac = L(f'board_{tag}'), L(f'ride_{tag}'), L(f'alight_{tag}'), L(f'access_{tag}')
        rs_keys = pd.unique(pd.concat([bo['rs'], ri['a'], ri['b'], al['rs']]))
        rsi = {v: i for i, v in enumerate(rs_keys)}
        self.Nt, self.Nq = len(ts), len(rs_keys)
        self.bo_t, self.bo_q, self.bo_w = bo['ts'].map(tsi).values, bo['rs'].map(rsi).values, bo['t'].astype(float).values
        self.ri_a, self.ri_b, self.ri_t = ri['a'].map(rsi).values, ri['b'].map(rsi).values, ri['t'].astype(float).values
        self.al_q, self.al_t = al['rs'].map(rsi).values, al['ts'].map(tsi).values
        ac = ac.drop_duplicates(['sw', 'ts'])
        self.ac_s, self.ac_t, self.ac_d = ac['sw'].map(swi).values, ac['ts'].map(tsi).values, ac['d'].astype(float).values
        # stops without ACCESS -> nearest walkable junction within 300 m
        tx, ty = utm(ts.lat, ts.lon)
        no = np.setdiff1d(np.arange(self.Nt), self.ac_t)
        wj = np.unique(np.r_[self.ru[self.r_walk], self.rv[self.r_walk]])
        jt = shapely.STRtree(shapely.points(rx[wj], ry[wj]))
        (a, b), d = jt.query_nearest(shapely.points(tx[no], ty[no]), max_distance=300,
                                     return_distance=True, all_matches=False)
        self.fa_t, self.fa_j, self.fa_d = no[a], wj[b], d
        print(f"  transit ({tag}): {self.Nt} stops, {self.Nq} route-stops; "
              f"{len(no)} stops without ACCESS, {len(a)} linked to a road junction")
        print(f"  network loaded ({time.time() - t0:.0f} s)")


# ============================================================================
#  SPEEDS
# ============================================================================

def slope(dz, length, on):
    if not on:
        return np.zeros(len(length))
    s = np.nan_to_num(dz, nan=0.0) / np.maximum(length, 10.0)
    return np.clip(s, -0.25, 0.25)


def walk_speed(s, v_flat):
    """Tobler's hiking function scaled to v_flat on the flat (Rahman et al. 2026)."""
    return v_flat * np.exp(-3.5 * np.abs(s + 0.05)) / np.exp(-3.5 * 0.05)


def bike_speed(s, v_flat_kmh, v_walk):
    """Parkin & Rotheram (2010): -1.44 km/h per % uphill, +0.86 km/h per % downhill
    (bonus capped at 5 %); never slower than pushing the bike (walking speed)."""
    pct = s * 100
    v = v_flat_kmh + np.where(pct < 0, 0.86 * np.minimum(-pct, 5.0), -1.44 * pct)
    return np.maximum(v / 3.6, walk_speed(s, v_walk))


# ============================================================================
#  GRAPH BUILDING  (blocks of node ids; edges collected as arrays)
# ============================================================================

class G:
    def __init__(self):
        self.n = 0
        self.src, self.dst, self.w = [], [], []

    def block(self, size):
        off = self.n
        self.n += size
        return off

    def add(self, a, b, w):
        a = np.asarray(a, np.int64)
        b = np.asarray(b, np.int64)
        w = np.broadcast_to(np.asarray(w, float), a.shape).astype(float)
        ok = (a >= 0) & (b >= 0) & np.isfinite(w)
        self.src.append(a[ok]); self.dst.append(b[ok]); self.w.append(np.maximum(w[ok], EPS))

    def reversed_csr(self):
        s = np.concatenate(self.src); d = np.concatenate(self.dst); w = np.concatenate(self.w)
        o = np.lexsort((w, s, d))                       # keep the cheapest of parallel edges
        s, d, w = s[o], d[o], w[o]
        first = np.r_[True, (d[1:] != d[:-1]) | (s[1:] != s[:-1])]
        return csr_matrix((w[first], (d[first], s[first])), shape=(self.n, self.n))


def nan_to_neg(x):
    x = np.asarray(x, float)
    return np.where(np.isnan(x), -1, x).astype(np.int64)


def fill_edges(N, P):
    """Road edges walkable in addition to the sidewalk network (see the header: walk)."""
    if P.get('network', 'pedways') == 'sidewalk_only':
        return N.r_fill
    return N.r_fill_pw_nosteps if P['v_walk'] < ADULT_V - 1e-9 else N.r_fill_pw


def add_walk_layer(g, N, P, sw_off, rj_off, poi_off):
    """One walking layer (sidewalk + road junction copies) + walking egress to POIs."""
    v = P['v_walk']
    if P['sidewalk']:
        s = slope(N.zs[N.wb] - N.zs[N.wa], N.wl, P['slope'])
        g.add(sw_off + N.wa, sw_off + N.wb, N.wl / walk_speed(s, v))
        m = fill_edges(N, P) if P['fill'] else np.zeros(len(N.ru), bool)
    else:
        m = N.r_walk                                     # "road-network assumption"
    u, w_, L = N.ru[m], N.rv[m], N.rl[m]
    s = slope(N.zr[w_] - N.zr[u], L, P['slope'])
    g.add(rj_off + u, rj_off + w_, L / walk_speed(s, v))
    g.add(rj_off + w_, rj_off + u, L / walk_speed(-s, v))   # walking ignores one-way rules
    t = N.idist / v
    g.add(sw_off + N.ia, rj_off + N.ib, t)
    g.add(rj_off + N.ib, sw_off + N.ia, t)
    t = N.sj_d / v                                   # door/sidewalk <-> nearest walkable junction
    g.add(sw_off + N.sj_s, rj_off + N.sj_j, t)
    g.add(rj_off + N.sj_j, sw_off + N.sj_s, t)
    # egress to the door
    if P['sidewalk']:
        g.add(sw_off + nan_to_neg(N.nw_n), poi_off + N.nw_p, N.nw_d / v)
        k = N.pj_nowalk
        g.add(rj_off + N.pj_j[k], poi_off + N.pj_p[k], N.pj_d[k] / v)
    else:
        g.add(rj_off + N.pj_j, poi_off + N.pj_p, N.pj_d / v)


def build(mode, N, P):
    g = G()
    A_sw, A_rj = g.block(N.Ns), g.block(N.Nr)
    POI = g.block(N.Np)
    add_walk_layer(g, N, P, A_sw, A_rj, POI)
    v = P['v_walk']
    if mode == 'bike':
        B = g.block(N.Nr)
        Z_sw, Z_rj = g.block(N.Ns), g.block(N.Nr)
        add_walk_layer(g, N, P, Z_sw, Z_rj, POI)
        m = N.r_bike & ((N.r_lts <= 2) if P['lts'] else True)
        u, w_, L = N.ru[m], N.rv[m], N.rl[m]
        s = slope(N.zr[w_] - N.zr[u], L, P['slope'])
        g.add(B + u, B + w_, L / bike_speed(s, P['v_bike'], v))
        j = np.where(N.j_bike)[0]
        g.add(A_rj + j, B + j, 30.0)                       # unlock (Fink et al. 2024)
        g.add(B + j, Z_rj + j, 30.0)                       # lock
        g.add(B + nan_to_neg(N.nb_n), POI + N.nb_p, N.nb_d / v + 30.0)
    elif mode == 'car':
        C = g.block(N.Nr)
        Z_sw, Z_rj = g.block(N.Ns), g.block(N.Nr)
        add_walk_layer(g, N, P, Z_sw, Z_rj, POI)
        m = N.r_drv & np.isfinite(N.r_tcar)
        g.add(C + N.ru[m], C + N.rv[m], N.r_tcar[m] * (1 + P['cong']))
        j = np.where(N.j_car)[0]
        g.add(A_rj + j, C + j, 0.0)
        g.add(C + j, Z_rj + j, P['park'])
        g.add(C + nan_to_neg(N.nc_n), POI + N.nc_p, N.nc_d / v + P['park'])
    elif mode == 'transit':
        TS, RS = g.block(N.Nt), g.block(N.Nq)
        t = N.ac_d / v
        g.add(A_sw + nan_to_neg(N.ac_s), TS + nan_to_neg(N.ac_t), t)
        g.add(TS + nan_to_neg(N.ac_t), A_sw + nan_to_neg(N.ac_s), t)
        t = N.fa_d / v
        g.add(A_rj + N.fa_j, TS + N.fa_t, t)
        g.add(TS + N.fa_t, A_rj + N.fa_j, t)
        g.add(TS + nan_to_neg(N.bo_t), RS + nan_to_neg(N.bo_q), N.bo_w if P['wait'] else 0.0)
        g.add(RS + nan_to_neg(N.ri_a), RS + nan_to_neg(N.ri_b), N.ri_t)
        g.add(RS + nan_to_neg(N.al_q), TS + nan_to_neg(N.al_t), 0.0)
    return g.reversed_csr(), A_sw, POI


def mode_minutes(mode, N, P):
    """minutes (Ns x 11) from every sidewalk node to the nearest facility of each service."""
    t0 = time.time()
    R, A_sw, POI = build(mode, N, P)
    out = np.full((N.Ns, len(SERVICES)), np.nan)
    for k, sname in enumerate(SERVICES):
        sel = N.poi['type'].values == sname
        if not P['buffer']:
            sel &= N.poi['src'].values != 'osm'
        src = POI + np.where(sel)[0]
        if len(src) == 0:
            continue
        d = dijkstra(R, directed=True, indices=src, min_only=True, limit=LIMIT_S)
        m = d[A_sw:A_sw + N.Ns] / 60.0
        m[~np.isfinite(m)] = np.nan
        out[:, k] = m
    print(f"    {mode:7s} done ({R.shape[0]:,} nodes, {R.nnz:,} edges, {time.time() - t0:.0f} s)")
    return out


# ============================================================================
#  SCENARIOS
# ============================================================================

BASE = dict(sidewalk=True, lts=True, wait=True, carc=True, slope=True, fill=True, buffer=True,
            v_walk=1.4, v_bike=15.0, cong=0.588, park=300.0, elderly=False, network='pedways')
CONSTRAINTS = ['sidewalk', 'lts', 'wait', 'carc', 'slope']


def scenarios(which, cong, park):
    base = dict(BASE, cong=cong, park=park)
    app = dict(base, **{c: False for c in CONSTRAINTS})
    S = {'main': base}
    if which == 'main':
        return S
    S['apparent'] = app
    for c in CONSTRAINTS:
        S[f'add_{c}'] = dict(app, **{c: True})
        S[f'drop_{c}'] = dict(base, **{c: False})
    S['elderly'] = dict(base, v_walk=0.75, elderly=True)
    S['bike12'] = dict(base, v_bike=12.0)
    S['bike16'] = dict(base, v_bike=16.4)
    S['park0'] = dict(base, park=0.0)
    S['park10'] = dict(base, park=600.0)
    S['park15'] = dict(base, park=900.0)
    S['freeflow'] = dict(base, cong=0.0)
    S['nobuffer'] = dict(base, buffer=False)
    S['nofill'] = dict(base, fill=False)
    S['sidewalk_only'] = dict(base, network='sidewalk_only')
    return S


def mode_params(mode, P):
    """Only the parameters that change this mode's travel times (for caching)."""
    q = dict(sidewalk=P['sidewalk'], slope=P['slope'], fill=P['fill'], buffer=P['buffer'], v_walk=P['v_walk'],
             network=P.get('network', 'pedways'))
    if mode == 'bike':
        q.update(lts=P['lts'], v_bike=P['v_bike'])
    if mode == 'transit':
        q.update(wait=P['wait'])
    if mode == 'car':
        q.update(cong=P['cong'] if P['carc'] else 0.0, park=P['park'] if P['carc'] else 0.0)
    return q


def labels(M, T):
    """M: dict mode -> minutes (Ns x 11). Returns label index (0..4) and services reached."""
    n = {m: (M[m] <= T).sum(axis=1) for m in MODES}
    lab = np.full(len(n['walk']), 4)
    for i, m in reversed(list(enumerate(MODES))):
        lab[n[m] == len(SERVICES)] = i
    return lab, n


def shares(lab, w):
    tot = w.sum()
    return {LABELS[i]: 100 * w[lab == i].sum() / tot if tot > 0 else np.nan for i in range(5)}


def run(o, S=None):
    t_all = time.time()
    os.makedirs(o.out, exist_ok=True)
    print("Loading network from cache ...")
    N = Net(o.cache, o.tag)
    S = S or scenarios(o.scenarios, o.cong, o.park)
    if getattr(o, 'network', 'pedways') == 'sidewalk_only':
        S = {k: dict(P, network='sidewalk_only') for k, P in S.items()}
    pop = N.sw['pop'].fillna(0).astype(float).values
    p65 = N.sw['pop65'].fillna(0).astype(float).values
    cache, results, summ = {}, {}, []
    for name, P in S.items():
        print(f"\nScenario {name}")
        M = {}
        for mode in MODES:
            key = (mode, tuple(sorted(mode_params(mode, P).items())))
            if key not in cache:
                Pm = dict(P)
                if not P['carc']:
                    Pm.update(cong=0.0, park=0.0)
                cache[key] = mode_minutes(mode, N, Pm)
            else:
                print(f"    {mode:7s} reused")
            M[mode] = cache[key]
        results[name] = M
        w = p65 if P['elderly'] else pop
        cols = {'sw_id': N.sw['id'].values}
        for m in MODES:
            for k, sname in enumerate(SERVICES):
                cols[f'{m}_{sname}'] = np.round(M[m][:, k], 2)
        pd.DataFrame(cols).to_csv(os.path.join(o.out, f'minutes_{name}.csv.gz'), index=False)
        lab_df = pd.DataFrame({'sw_id': N.sw['id'].values, 'population': pop, 'pop65': p65,
                               'district': N.sw['district'].values, 'barri': N.sw['barri'].values})
        for T in (10, 15, 20):
            lab, n = labels(M, T)
            lab_df[f'label_T{T}'] = [LABELS[i] for i in lab]
            if T == 15:
                for m in MODES:
                    lab_df[f'n_{m}_T15'] = n[m]
            row = dict(scenario=name, threshold=T, weight='pop65' if P['elderly'] else 'population')
            row.update(shares(lab, w))
            summ.append(row)
            if P['elderly']:                         # sensitivity: older adults without cycling
                M2 = dict(M, bike=np.full_like(M['bike'], np.nan))
                lab2, _ = labels(M2, T)
                row2 = dict(scenario='elderly_nobike', threshold=T, weight='pop65')
                row2.update(shares(lab2, w))
                summ.append(row2)
        lab_df.to_csv(os.path.join(o.out, f'labels_{name}.csv.gz'), index=False)
        r15 = [r for r in summ if r['scenario'] == name and r['threshold'] == 15][0]
        print("    T=15: " + ", ".join(f"{k} {r15[k]:.1f} %" for k in LABELS))

    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(o.out, 'summary.csv'), index=False)

    # --- by district / barri (main + elderly, T = 15) --------------------------------------------
    for level in ('district', 'barri'):
        rows = []
        for name in [s for s in ('main', 'elderly') if s in results]:
            lab, _ = labels(results[name], 15)
            w = p65 if S[name]['elderly'] else pop
            df = pd.DataFrame({level: N.sw[level].values, 'lab': lab, 'w': w}).dropna(subset=[level])
            for key, g in df.groupby(level):
                r = {'scenario': name, level: int(key), 'residents': g.w.sum()}
                r.update(shares(g.lab.values, g.w.values))
                rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(o.out, f'by_{level}.csv'), index=False)

    # --- realism decomposition ----------------------------------------------------------------
    if 'apparent' in results:
        rows = []
        base_lab, _ = labels(results['apparent'], 15)
        main_lab, _ = labels(results['main'], 15)
        def row(step, lab, ref=None, worse=True):
            r = dict(step=step)
            r.update(shares(lab, pop))
            r['sustainable'] = pop[lab <= 2].sum() / pop.sum() * 100
            if ref is not None:
                r['residents_label_worse'] = pop[lab > ref].sum()
                r['residents_label_better'] = pop[lab < ref].sum()
            return r
        rows.append(row('apparent (no constraint)', base_lab))
        for c in CONSTRAINTS:
            la, _ = labels(results[f'add_{c}'], 15)
            rows.append(row(f'apparent + {c}', la, base_lab))
        for c in CONSTRAINTS:
            ld, _ = labels(results[f'drop_{c}'], 15)
            rows.append(row(f'main - {c}', ld, main_lab))
        rows.append(row('main (all constraints)', main_lab, base_lab))
        pd.DataFrame(rows).to_csv(os.path.join(o.out, 'decomposition.csv'), index=False)
        print("\nRealism decomposition (T=15, % of residents; worse/better = residents whose label changes"
              " vs apparent for '+', vs main for '-'):")
        print(f"  {'step':26s} {'walk':>6s} {'bike':>6s} {'trans':>6s} {'car':>6s} {'under':>6s} {'worse':>9s} {'better':>9s}")
        for r in rows:
            print(f"  {r['step']:26s} " + " ".join(f"{r[k]:6.1f}" for k in LABELS) +
                  f" {r.get('residents_label_worse', float('nan')):9.0f} {r.get('residents_label_better', float('nan')):9.0f}")

    # --- main labels to Neo4j ----------------------------------------------------------------
    if getattr(o, "neo4jURL", None):
        lab, n = labels(results['main'], 15)
        rows = [dict(id=int(i), l=LABELS[a], w=int(n['walk'][k]), b=int(n['bike'][k]),
                     t=int(n['transit'][k]), c=int(n['car'][k]))
                for k, (i, a) in enumerate(zip(N.sw['id'].values, lab))]
        if 'elderly' in results:
            le, _ = labels(results['elderly'], 15)
            for k in range(len(rows)):
                rows[k]['e'] = LABELS[le[k]]
        drv = GraphDatabase.driver(o.neo4jURL, auth=(o.neo4juser, o.neo4jpwd), notifications_min_severity="OFF")
        qy = """UNWIND $rows AS r MATCH (w:SidewalkNode {sw_id: r.id})
                SET w.mode_label = r.l, w.mode_label_65 = r.e,
                    w.n_walk15 = r.w, w.n_bike15 = r.b, w.n_transit15 = r.t, w.n_car15 = r.c"""
        for i in range(0, len(rows), 5000):
            with drv.session() as s:
                s.execute_write(lambda tx: tx.run(qy, rows=rows[i:i + 5000]).consume())
        drv.close()
        print(f"\nLabels written to {len(rows)} SidewalkNodes (mode_label, mode_label_65, n_*15)")

    print(f"\nResults in {o.out}  (total {time.time() - t_all:.0f} s)")


# ============================================================================
#  OTHER TIME WINDOWS
# ============================================================================

def window_scenarios(which, cong, park):
    base = dict(BASE, cong=cong, park=park)
    return {'main': base, 'elderly': dict(base, v_walk=0.75, elderly=True)}


def ensure_window(o):
    """Transit layer of window o.tag in the cache; built with graph_transit.py if missing."""
    need = [f'{k}_{o.tag}.pkl' for k in ('ts', 'board', 'ride', 'alight', 'access')]
    if all(os.path.exists(os.path.join(o.cache, f)) for f in need):
        print(f"  transit window {o.tag}: already in the cache")
        return
    if not (o.gtfs and o.boundary and o.neo4jURL):
        raise SystemExit(f"transit window {o.tag} is not in the cache: give -g, -b and -n/-u/-p to build it")
    import graph_transit
    graph_transit.save_window(o)


def window(o):
    o.out = o.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(o.cache))), 'Results',
                                  f'access_{o.tag}')
    ensure_window(o)
    print(f"\n=== access for window {o.start}-{o.end} (tag {o.tag}) -> {o.out} ===")
    run(o, window_scenarios('window', o.cong, o.park))


def read_tomtom(path):
    """CSV with columns hour (0-23), minutes, seconds: TomTom travel time per 10 km (Thursday)."""
    t = pd.read_csv(path)
    if sorted(t['hour'].astype(int).tolist()) != list(range(24)):
        raise SystemExit(f"{path}: need one row for every hour 0-23")
    t = t.sort_values('hour')
    m = pd.to_numeric(t['minutes'], errors='coerce')
    s = pd.to_numeric(t['seconds'], errors='coerce').fillna(0)
    if m.isna().any():
        raise SystemExit(f"{path}: travel time missing for hours {t.loc[m.isna(), 'hour'].tolist()}")
    vals = (m + s / 60).tolist()
    if min(vals) < 10 or max(vals) > 90:
        raise SystemExit(f"{path}: implausible travel times per 10 km: {vals}")
    return vals


def hourly(o):
    """Car congestion per hour: congestion(h) = time10km(h) / free_flow - 1 (TomTom 2025, Thursday),
    free_flow = yearly average time / (1 + yearly average congestion); values below free flow = 0."""
    city = config.get(o.city)
    tt = read_tomtom(o.tomtom) if o.tomtom else city['tomtom_thu_min']
    if tt is None:
        raise SystemExit(f"--city {o.city}: give --tomtom (CSV hour,minutes,seconds)")
    free_flow = city['tomtom_avg_min'] / (1 + city['tomtom_avg_cong'])
    cong = lambda h: max(0.0, tt[h] / free_flow - 1.0)
    out = o.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(o.cache))), 'Results', 'access_hourly')
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({'hour': list(range(24)), 'time10km_min': [round(t, 3) for t in tt],
                  'congestion': [round(cong(h), 4) for h in range(24)]}).to_csv(
        os.path.join(out, 'congestion_by_hour.csv'), index=False)
    rows = []
    for h in range(o.first, o.last + 1):
        a = copy.copy(o)
        a.start, a.end, a.tag = f'{h:02d}:00', f'{h + 1:02d}:00', f'h{h:02d}'
        a.cong = cong(h)
        a.out = os.path.join(out, a.tag)
        print(f"\n################ {a.start}-{a.end}  (car congestion {a.cong:.3f}) ################")
        window(a)
        s = pd.read_csv(os.path.join(a.out, 'summary.csv'))
        s.insert(0, 'congestion', round(a.cong, 4))
        s.insert(0, 'hour', h)
        rows.append(s)
        pd.concat(rows).to_csv(os.path.join(out, 'hourly_summary.csv'), index=False)   # saved after every hour
    hs = pd.concat(rows)
    print("\n=== Hourly profile (T = 15, % residents; elderly weighted by pop65) ===")
    t = hs[hs.threshold == 15]
    for scen in ['main', 'elderly_nobike']:
        print(f"  {scen}:")
        for _, r in t[t.scenario == scen].iterrows():
            print(f"    {int(r['hour']):02d}:00  walk {r['walking-sufficient']:5.1f}  bike {r['cycling-dependent']:5.1f}  "
                  f"transit {r['transit-dependent']:5.1f}  car {r['car-dependent']:5.1f}  under {r['underserved']:5.1f}")
    print(f"\nHourly summary: {os.path.join(out, 'hourly_summary.csv')}")


def main():
    ap = argparse.ArgumentParser(description='15-minute access, minimum sufficient mode, realism penalty.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    e = sub.add_parser('export', help='Neo4j -> cache')
    config.add_city_arg(e)
    e.add_argument('--neo4jURL', '-n', required=True)
    e.add_argument('--neo4juser', '-u', required=True)
    e.add_argument('--neo4jpwd', '-p', required=True)
    e.add_argument('--boundary', '-b', required=True)
    e.add_argument('--cache', required=True)
    e.add_argument('--tag', default='0809', help='name of the transit time window (default 0809)')
    e.add_argument('--only_transit', action='store_true', help='export only the transit layer')

    def common(p, out_help):
        config.add_city_arg(p)
        p.add_argument('--cache', required=True, help='Data/access_cache (made by export)')
        p.add_argument('--out', default=None, help=out_help)
        p.add_argument('--cong', type=float, default=None, help='car congestion (default: config.py)')
        p.add_argument('--park', type=float, default=300.0, help='parking time in seconds (default 300)')
        p.add_argument('--network', default='pedways', choices=['pedways', 'sidewalk_only'],
                       help='walking network (default: sidewalks + OSM pedestrian ways)')

    r = sub.add_parser('run', help='all scenarios for the main window')
    common(r, 'default <city folder>/Results/access')
    r.add_argument('--tag', default='0809', help='transit window to use (default 0809)')
    r.add_argument('--scenarios', default='all', choices=['main', 'all'])
    r.add_argument('--neo4jURL', '-n', default=None, help='if given, the main labels are written to Neo4j')
    r.add_argument('--neo4juser', '-u', default=None)
    r.add_argument('--neo4jpwd', '-p', default=None)

    for name in ('window', 'hourly'):
        w = sub.add_parser(name, help='another time window' if name == 'window' else 'every hour 07-23')
        common(w, 'default <city folder>/Results/access_<tag>' if name == 'window'
               else 'default <city folder>/Results/access_hourly')
        if name == 'window':
            w.add_argument('--start', required=True, help='window start HH:MM')
            w.add_argument('--end', required=True, help='window end HH:MM')
            w.add_argument('--tag', required=True, help='window name, e.g. 1011')
        else:
            w.add_argument('--first', type=int, default=7, help='first start hour (default 7)')
            w.add_argument('--last', type=int, default=22, help='last start hour (default 22)')
            w.add_argument('--tomtom', default=None, help='Paris: TomTom CSV (hour, minutes, seconds)')
        # only needed when a window is not yet in the cache (graph_transit.py, Neo4j only read)
        w.add_argument('--gtfs', '-g', default=None)
        w.add_argument('--boundary', '-b', default=None)
        w.add_argument('--buffer_m', type=float, default=4000)
        w.add_argument('--date', default=None)
        w.add_argument('--max_access_m', type=float, default=300)
        w.add_argument('--neo4jURL', '-n', default=None)
        w.add_argument('--neo4juser', '-u', default=None)
        w.add_argument('--neo4jpwd', '-p', default=None)
    o = ap.parse_args()
    city = config.get(o.city)
    if o.cmd == 'export':
        return export(o)
    if o.cong is None:
        o.cong = city['cong_morning'] if o.cmd == 'run' else city['cong_day']
    if o.cmd == 'run':
        o.out = o.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(o.cache))), 'Results', 'access')
        return run(o)
    o.date = o.date or city['date']
    o.scenarios = 'window'
    if o.cmd == 'window':
        return window(o)
    return hourly(o)


if __name__ == '__main__':
    main()
