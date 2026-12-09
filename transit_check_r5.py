"""
transit_check_r5.py  -  step 10: check the transit minutes against a full timetable router (R5)
===============================================================================================

The transit minutes of access_model.py use one vehicle trip with a half-headway wait.  They are
checked against r5py / R5 (Conveyal; Fink et al. 2022), the standard open-source multimodal
router, which routes on the real GTFS timetable and returns the MEDIAN travel time over all
departure minutes of the window (waiting, transfers and common lines come from the timetable).

Set-up (same inputs as graph_transit.py; feeds and day from config.py):
  barcelona  TMB, FGC, Rodalies (Renfe routes starting with '51', cut exactly as graph_transit.py),
             TBX, TBS; OSM Catalonia extract; Thursday 8 Oct 2026
  paris      IDFM_area (prepare_paris.py gtfs); OSM Ile-de-France extract; Thursday 15 Oct 2026
  departures 08:00-09:00, TRANSIT + WALK at 5.04 km/h (= 1.4 m/s), max 30 min, destinations = all
  facilities (city + 4 km buffer).

Sub-commands
------------
  sample   --n random populated sidewalk nodes (seed --seed): per service and overall n pairs,
           Spearman rho, median difference (model - R5), mean absolute difference, share within
           +-5 min, agreement and Cohen kappa on "reachable within 15 min", agreement on "all 11
           services within 15 min by transit"; scatter figure.
  tier     every populated node that is NOT walking-sufficient at the smallest T (the only nodes
           where the transit tier matters; --scope fail_walk_bike: failing walk AND bike).  Their
           model transit minutes are replaced by the R5 minutes and the labels recomputed
           (with cycling: walk -> bike -> transit -> car; no cycling: walk -> transit -> car;
           T = 10/15/20), by nodes and residents, with the label transition matrix and a
           stratified agreement check (per original label and per district).
           R5 also returns walk-only trips on every street (no sidewalk rule, flat), so the
           variant "R5 vehicle trips" uses an R5 time only where it beats walking on the road
           network (scenario apparent) by more than --veh_margin min; this isolates the transit
           effect.  The R5 matrix is computed in chunks of --chunk origins (<out>/r5_chunks/); a run
           that stops continues with the missing chunks; --analyse_only re-uses the saved chunks.

Expected differences: R5 walks on OSM streets (no slope, no sidewalk network); the model walks on
the walking network with Tobler slope speed; R5 allows transfers, the model uses one vehicle trip
with in-vehicle transfers along the route.

Outputs (--out, default <city folder>/Results/transit_check)
  sample  r5_minutes.csv, transit_check_stats.csv, transit_check.png / .pdf
  tier    tier_r5_minutes.csv.gz, tier_label_shares.csv, tier_walk_only_share.csv,
          tier_transitions.csv, tier_agreement_strata.csv, tier_labels_r5.csv.gz

Requirements (once): Java 21 (e.g. Eclipse Temurin 21 JDK, JAVA_HOME set) and pip install r5py
(tested with r5py 1.1.7).  The first run downloads R5 (~100 MB) and builds the network.

Examples
  python transit_check_r5.py sample --city barcelona --cache ".../Data/access_cache" ^
     --results ".../Results/access" --gtfs ".../Data/gtfs" --osm ".../Data/osm/cataluna-261008.osm.pbf"
  python transit_check_r5.py tier   --city barcelona --cache ".../Data/access_cache" ^
     --results ".../Results/access" --gtfs ".../Data/gtfs" --osm ".../Data/osm/cataluna-261008.osm.pbf"
"""

import argparse
import datetime as dt
import glob
import io
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

import config

SERVICES = ['social_services', 'library', 'cap', 'secondary_school', 'elderly_day_centre',
            'primary_school', 'pre_kindergarten', 'metro_tram_stop', 'supermarket', 'pharmacy', 'bus_stop']
T = 15.0
NAMES = ['walking-sufficient', 'cycling-dependent', 'transit-dependent', 'car-dependent', 'underserved']
ORDER = {'with cycling': ['walk', 'bike', 'transit', 'car'], 'no cycling': ['walk', 'transit', 'car']}
NAME_OF = {'walk': NAMES[0], 'bike': NAMES[1], 'transit': NAMES[2], 'car': NAMES[3]}


def feeds(city):
    """(folder, route_id prefix or None) for the city, from config.py."""
    return [(folder, prefix) for folder, _, prefix in config.get(city)['feeds']]


# ============================================================================
#  GTFS: zip each folder (Renfe cut to the Rodalies routes, as graph_transit.py)
# ============================================================================

def zip_feed(folder, prefix, dst):
    names = [f for f in os.listdir(folder) if f.endswith('.txt')]
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as z:
        if prefix is None:
            for f in names:
                z.write(os.path.join(folder, f), f)
            return
        def rd(f):                    # the Renfe files pad every field with blanks: strip them
            d = pd.read_csv(os.path.join(folder, f), dtype=str, keep_default_na=False)
            d.columns = d.columns.str.strip()
            return d.apply(lambda c: c.str.strip())
        trips = rd('trips.txt')
        trips = trips[trips.route_id.str.startswith(prefix)]          # same filter as transit_layer.py
        trips = trips.drop(columns=['shape_id'], errors='ignore')     # shapes.txt is not copied
        routes = rd('routes.txt')
        routes = routes[routes.route_id.isin(trips.route_id)]
        st = rd('stop_times.txt')
        st = st[st.trip_id.isin(trips.trip_id)]
        stops = rd('stops.txt')
        keep = set(st.stop_id)
        if 'parent_station' in stops:
            keep |= set(stops.loc[stops.stop_id.isin(keep), 'parent_station']) - {''}
        stops = stops[stops.stop_id.isin(keep)]
        cut = {'routes.txt': routes, 'trips.txt': trips, 'stop_times.txt': st, 'stops.txt': stops}
        for f in names:
            if f in ('shapes.txt', 'transfers.txt'):
                continue
            d = cut[f] if f in cut else rd(f)
            buf = io.StringIO()
            d.to_csv(buf, index=False)
            z.writestr(f, buf.getvalue())
        print(f"    Renfe cut to routes '{prefix}*': {len(routes)} routes, {len(trips)} trips, {len(stops)} stops")



def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return np.nan
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def label(M, T, order):
    """M: dict mode -> (n x 11) minutes (NaN/inf = not reached). First mode with all <= T."""
    out = np.full(len(next(iter(M.values()))), NAMES[4], dtype=object)
    done = np.zeros(len(out), bool)
    for m in order:
        ok = (np.nan_to_num(M[m], nan=np.inf) <= T).all(axis=1) & ~done
        out[ok] = NAME_OF[m]
        done |= ok
    return out


# ============================================================================
#  sample: random origins
# ============================================================================

def sample(o):
    t0 = time.time()
    out = o.out
    os.makedirs(os.path.join(out, 'gtfs_r5'), exist_ok=True)

    sys.argv = [sys.argv[0], '--max-memory', o.max_memory]          # read by r5py at import
    import geopandas as gpd
    import r5py

    # --- origins and destinations -------------------------------------------------------
    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl'))
    popd = sw[sw['pop'].fillna(0) > 0]
    org = popd.sample(n=min(o.n, len(popd)), random_state=o.seed)
    origins = gpd.GeoDataFrame({'id': org['id'].astype(int).values},
                               geometry=gpd.points_from_xy(org.lon.astype(float), org.lat.astype(float)), crs=4326)
    poi = pd.read_pickle(os.path.join(o.cache, 'poi.pkl'))
    pxy = pd.read_pickle(os.path.join(o.cache, 'poi_xy.pkl'))
    poi = poi.join(pxy, on='id')
    poi['k'] = np.arange(len(poi))
    dest = gpd.GeoDataFrame({'id': poi['k'].values},
                            geometry=gpd.points_from_xy(poi.lon.astype(float), poi.lat.astype(float)), crs=4326)
    print(f"Origins {len(origins)} (random populated sidewalk nodes, seed {o.seed}); destinations {len(dest)}")

    # --- GTFS zips ------------------------------------------------------------------------
    print("Preparing GTFS ...")
    zips = []
    for folder, prefix in feeds(o.city):
        if folder in o.skip:
            print(f"  {folder}: skipped (--skip)")
            continue
        src = os.path.join(o.gtfs, folder)
        if not os.path.isdir(src):
            print(f"  {folder}: folder not found - skipped")
            continue
        dst = os.path.join(out, 'gtfs_r5', folder + '.zip')
        if not os.path.exists(dst):
            zip_feed(src, prefix, dst)
        zips.append(dst)
        print(f"  {folder}: {dst}")

    # --- R5 -------------------------------------------------------------------------------
    print("Building the R5 network (first time: several minutes) ...")
    try:
        tn = r5py.TransportNetwork(o.osm, zips, allow_errors=True)   # r5py >= 1.0: tolerate minor GTFS errors
    except TypeError:
        tn = r5py.TransportNetwork(o.osm, zips)
    dep = dt.datetime.strptime(f"{o.date} {o.start}", '%Y-%m-%d %H:%M')
    kw = dict(origins=origins, destinations=dest, departure=dep,
              departure_time_window=dt.timedelta(minutes=o.window_min),
              transport_modes=[r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK],
              speed_walking=5.04, max_time=dt.timedelta(minutes=30),
              max_time_walking=dt.timedelta(minutes=30))
    print(f"Travel-time matrix ({len(origins)} x {len(dest)}), departures {dep:%Y-%m-%d %H:%M} "
          f"+ {o.window_min} min ...")
    if hasattr(r5py, 'TravelTimeMatrix'):
        ttm = pd.DataFrame(r5py.TravelTimeMatrix(tn, **kw))
    else:                                                     # r5py < 0.1.0
        ttm = r5py.TravelTimeMatrixComputer(tn, **kw).compute_travel_times()
    ttm = ttm.rename(columns={'from_id': 'o', 'to_id': 'k'})
    ttm['service'] = poi['type'].values[ttm['k'].astype(int).values]
    r5 = ttm.groupby(['o', 'service'])['travel_time'].min().unstack()
    r5 = r5.reindex(index=origins['id'].values, columns=SERVICES)

    # --- model ---------------------------------------------------------------------------
    mm = pd.read_csv(os.path.join(o.results, 'minutes_main.csv.gz')).set_index('sw_id')
    acc = mm.loc[origins['id'].values, [f'transit_{s}' for s in SERVICES]]
    acc.columns = SERVICES

    long = pd.DataFrame({'sw_id': np.repeat(origins['id'].values, len(SERVICES)),
                         'service': np.tile(SERVICES, len(origins)),
                         'r5_min': r5.values.ravel(), 'access_min': acc.values.ravel()})
    long.to_csv(os.path.join(out, 'r5_minutes.csv'), index=False)

    rows = []
    for s in SERVICES + ['all']:
        d = long if s == 'all' else long[long.service == s]
        a = d.access_min.fillna(np.inf).values
        b = d.r5_min.fillna(np.inf).values
        both = np.isfinite(a) & np.isfinite(b)
        diff = a[both] - b[both]
        rho = stats.spearmanr(a[both], b[both])[0] if both.sum() > 2 else np.nan
        rows.append(dict(service=s, n_pairs=len(d), n_both_reached=int(both.sum()),
                         spearman_rho=round(rho, 3), median_diff_min=round(np.median(diff), 2),
                         mean_abs_diff_min=round(np.abs(diff).mean(), 2),
                         share_within_5min=round(100 * (np.abs(diff) <= 5).mean(), 1),
                         access_le15_pct=round(100 * (a <= T).mean(), 1), r5_le15_pct=round(100 * (b <= T).mean(), 1),
                         agree_le15_pct=round(100 * ((a <= T) == (b <= T)).mean(), 1),
                         kappa_le15=round(kappa(a <= T, b <= T), 3)))
    st = pd.DataFrame(rows)
    all_a = (acc.fillna(np.inf).values <= T).all(axis=1)
    all_b = (r5.fillna(np.inf).values <= T).all(axis=1)
    st.to_csv(os.path.join(out, 'transit_check_stats.csv'), index=False)

    print("\n=== model transit vs R5 (T = 15 min) ===")
    print(st.to_string(index=False))
    print(f"\nAll 11 services within 15 min by transit: model {100 * all_a.mean():.1f} %, "
          f"R5 {100 * all_b.mean():.1f} %, agreement {100 * (all_a == all_b).mean():.1f} % "
          f"(kappa {kappa(all_a, all_b):.2f})")

    # --- supplementary figure ---------------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    d = long.dropna()
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    ax.scatter(d.r5_min, d.access_min, s=2, color='#E69F00', alpha=0.25, lw=0, rasterized=True)
    ax.plot([0, 30], [0, 30], color='#4D4D4D', lw=0.8)
    ax.axvline(T, color='#9E9E9E', lw=0.6, ls='--'); ax.axhline(T, color='#9E9E9E', lw=0.6, ls='--')
    ax.set_xlim(0, 30); ax.set_ylim(0, 30); ax.set_aspect('equal')
    ax.set_xlabel(f'R5 (timetable, median {o.start} + {o.window_min} min), min')
    ax.set_ylabel('This study (half-headway wait), min')
    r = st[st.service == 'all'].iloc[0]
    ax.text(0.03, 0.97, f"Spearman ρ = {r.spearman_rho:.2f}\nmedian diff. = {r.median_diff_min:+.1f} min\n"
                        f"agreement ≤ 15 min = {r.agree_le15_pct:.0f} %",
            transform=ax.transAxes, va='top', fontsize=7, bbox=dict(fc='white', ec='none', alpha=0.85))
    ax.grid(color='#E0E0E0', lw=0.4); ax.set_axisbelow(True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'transit_check.{ext}'), dpi=300, bbox_inches='tight')
    print(f"\nSaved in {out}  ({time.time() - t0:.0f} s)")


# ============================================================================
#  tier: every node that fails on foot
# ============================================================================

def run_r5(o, org, out):
    sys.argv = [sys.argv[0], '--max-memory', o.max_memory]          # read by r5py at import
    import geopandas as gpd
    import r5py

    poi = pd.read_pickle(os.path.join(o.cache, 'poi.pkl')).join(pd.read_pickle(os.path.join(o.cache, 'poi_xy.pkl')), on='id')
    poi['k'] = np.arange(len(poi))
    dest = gpd.GeoDataFrame({'id': poi['k'].values},
                            geometry=gpd.points_from_xy(poi.lon.astype(float), poi.lat.astype(float)), crs=4326)
    gdir = os.path.join(out, 'gtfs_r5')
    os.makedirs(gdir, exist_ok=True)
    zips = []
    for folder, prefix in feeds(o.city):
        src = os.path.join(o.gtfs, folder)
        if folder in o.skip or not os.path.isdir(src):
            print(f"  {folder}: skipped")
            continue
        dst = os.path.join(gdir, folder + '.zip')
        if not os.path.exists(dst):
            zip_feed(src, prefix, dst)
        zips.append(dst)
    print("Building the R5 network (first time: several minutes) ...")
    try:
        tn = r5py.TransportNetwork(o.osm, zips, allow_errors=True)
    except TypeError:
        tn = r5py.TransportNetwork(o.osm, zips)
    dep = dt.datetime.strptime(f"{o.date} {o.start}", '%Y-%m-%d %H:%M')
    cdir = os.path.join(out, 'r5_chunks')
    os.makedirs(cdir, exist_ok=True)
    ids = org['id'].astype(int).values
    nch = (len(ids) + o.chunk - 1) // o.chunk
    for c in range(nch):
        f = os.path.join(cdir, f'chunk_{c:04d}.csv.gz')
        if os.path.exists(f):
            continue
        sub = org.iloc[c * o.chunk:(c + 1) * o.chunk]
        origins = gpd.GeoDataFrame({'id': sub['id'].astype(int).values},
                                   geometry=gpd.points_from_xy(sub.lon.astype(float), sub.lat.astype(float)), crs=4326)
        t1 = time.time()
        kw = dict(origins=origins, destinations=dest, departure=dep,
                  departure_time_window=dt.timedelta(minutes=o.window_min),
                  transport_modes=[r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK],
                  speed_walking=o.speed_walking, max_time=dt.timedelta(minutes=o.max_min),
                  max_time_walking=dt.timedelta(minutes=o.max_min))
        ttm = pd.DataFrame(r5py.TravelTimeMatrix(tn, **kw)) if hasattr(r5py, 'TravelTimeMatrix') \
            else r5py.TravelTimeMatrixComputer(tn, **kw).compute_travel_times()
        ttm = ttm.rename(columns={'from_id': 'o', 'to_id': 'k'}).dropna(subset=['travel_time'])
        ttm['service'] = poi['type'].values[ttm['k'].astype(int).values]
        r = ttm.groupby(['o', 'service'])['travel_time'].min().unstack().reindex(index=origins['id'].values,
                                                                                  columns=SERVICES)
        r.index.name = 'sw_id'
        r.to_csv(f)
        print(f"  chunk {c + 1}/{nch}: {len(sub)} origins, {time.time() - t1:.0f} s")


def read_chunks(out):
    fs = sorted(glob.glob(os.path.join(out, 'r5_chunks', 'chunk_*.csv.gz')))
    if not fs:
        raise SystemExit(f"No R5 chunks in {os.path.join(out, 'r5_chunks')}")
    r = pd.concat([pd.read_csv(f).set_index('sw_id') for f in fs])
    return r[~r.index.duplicated()].reindex(columns=SERVICES)



def tier(o):
    t0 = time.time()
    Ts = [int(x) for x in o.Ts.split(',')]
    out = o.out
    os.makedirs(out, exist_ok=True)

    lab = pd.read_csv(os.path.join(o.results, f'labels_{o.scenario}.csv.gz')).set_index('sw_id')
    mm = pd.read_csv(os.path.join(o.results, f'minutes_{o.scenario}.csv.gz')).set_index('sw_id').reindex(lab.index)
    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl')).set_index('id')
    t_min = min(Ts)
    lt = lab[f'label_T{t_min}']
    sel = (lab['population'] > 0) & (lt != NAMES[0])
    if o.scope == 'fail_walk_bike':
        sel &= lt != NAMES[1]
    ids = lab.index[sel]
    print(f"Nodes {len(lab)}; selected ({o.scope} at T = {t_min}): {len(ids)} nodes, "
          f"{lab.loc[ids, 'population'].sum():.0f} residents "
          f"({100 * lab.loc[ids, 'population'].sum() / lab.population.sum():.1f} %)")

    if not o.analyse_only:
        if not (o.gtfs and o.osm):
            raise SystemExit("--gtfs and --osm are needed (or --analyse_only)")
        org = sw.loc[ids, ['lat', 'lon']].reset_index(drop=True)
        org.insert(0, 'id', ids.values)
        run_r5(o, org, out)
    r5 = read_chunks(out)
    ids = ids[ids.isin(r5.index)]
    print(f"R5 minutes available for {len(ids)} selected nodes")

    M = {m: mm.loc[ids, [f'{m}_{s}' for s in SERVICES]].to_numpy(float) for m in ('walk', 'bike', 'transit', 'car')}
    R = r5.loc[ids, SERVICES].to_numpy(float)
    Mr = dict(M, transit=R)
    # R5 (TRANSIT + WALK) also returns walk-only trips on ALL streets (no sidewalk rule, flat).
    # A trip counts as a real vehicle trip only if it beats walking on the road network
    # (scenario 'apparent' = road walking, flat) by more than --veh_margin minutes.
    ap_path = os.path.join(o.results, 'minutes_apparent.csv.gz')
    if os.path.exists(ap_path):
        Aw = pd.read_csv(ap_path, usecols=['sw_id'] + [f'walk_{s}' for s in SERVICES]).set_index('sw_id') \
            .reindex(ids)[[f'walk_{s}' for s in SERVICES]].to_numpy(float)
        walk_only = np.isfinite(R) & np.isfinite(Aw) & (R >= Aw - o.veh_margin)
        Rv = np.where(np.isfinite(R) & ~walk_only, R, np.nan)
        Mv = dict(M, transit=np.fmin(M['transit'], Rv))          # best of the model and the R5 vehicle trip
        n_r = np.isfinite(R).sum()
        print(f"R5 pairs that are walk-only (R5 >= road walking - {o.veh_margin} min): "
              f"{100 * walk_only.sum() / n_r:.1f} %  -> 'R5 vehicle trips' variant")
        pd.DataFrame([dict(pairs_reached=int(n_r), walk_only_pairs=int(walk_only.sum()),
                           walk_only_pct=round(100 * walk_only.sum() / n_r, 2), veh_margin_min=o.veh_margin)]) \
            .to_csv(os.path.join(out, 'tier_walk_only_share.csv'), index=False)
    else:
        print("minutes_apparent.csv.gz not found: 'R5 vehicle trips' variant skipped")
        Mv = None
    w = lab.loc[ids, 'population'].to_numpy()
    long = pd.DataFrame({'sw_id': np.repeat(ids, len(SERVICES)), 'service': np.tile(SERVICES, len(ids)),
                         'r5_min': R.ravel(), 'access_min': M['transit'].ravel()})
    long.to_csv(os.path.join(out, 'tier_r5_minutes.csv.gz'), index=False)

    W_all, N_all = lab.population.sum(), len(lab)
    shares, trans, strata = [], [], []
    newlab = pd.DataFrame(index=lab.index)
    for var, order in ORDER.items():
        for T in Ts:
            before = label(M, T, order)
            after = label(Mr, T, order)
            after_v = label(Mv, T, order) if Mv is not None else after
            # labels of the whole city: unselected nodes keep their label from labels_<scenario>
            if var == 'with cycling':
                base = lab[f'label_T{T}'].copy()
            else:                                    # no cycling: rebuild from minutes for all nodes
                MA = {m: mm[[f'{m}_{s}' for s in SERVICES]].to_numpy(float) for m in order}
                base = pd.Series(label(MA, T, order), index=lab.index)
            b_city, a_city = base.copy(), base.copy()
            b_city.loc[ids], a_city.loc[ids] = before, after
            v_city = base.copy(); v_city.loc[ids] = after_v
            newlab[f'{"cyc" if var == "with cycling" else "nocyc"}_T{T}'] = a_city
            newlab[f'{"cyc" if var == "with cycling" else "nocyc"}_T{T}_vehicle'] = v_city
            for nm in NAMES:
                shares.append(dict(variant=var, T=T, label=nm,
                                   residents_pct_model=round(100 * lab.population[b_city == nm].sum() / W_all, 2),
                                   residents_pct_r5=round(100 * lab.population[a_city == nm].sum() / W_all, 2),
                                   nodes_pct_model=round(100 * (b_city == nm).sum() / N_all, 2),
                                   nodes_pct_r5=round(100 * (a_city == nm).sum() / N_all, 2),
                                   residents_pct_r5_vehicle=round(100 * lab.population[v_city == nm].sum() / W_all, 2),
                                   nodes_pct_r5_vehicle=round(100 * (v_city == nm).sum() / N_all, 2)))
            ct = pd.crosstab(pd.Series(before, name='before'), pd.Series(after, name='after'),
                             values=w, aggfunc='sum').fillna(0)
            cn = pd.crosstab(pd.Series(before, name='before'), pd.Series(after, name='after'))
            for bfr in ct.index:
                for aft in ct.columns:
                    if cn.loc[bfr, aft] > 0:
                        trans.append(dict(variant=var, T=T, before=bfr, after=aft, nodes=int(cn.loc[bfr, aft]),
                                          residents=round(ct.loc[bfr, aft], 1)))
            changed = before != after
            print(f"  {var:12s} T={T}: label changed for {changed.sum()} nodes, "
                  f"{100 * w[changed].sum() / W_all:.2f} % of all residents")

    # --- stratified agreement (main label strata at T = 15 or the middle T) -----------------
    Tm = 15 if 15 in Ts else Ts[len(Ts) // 2]
    strat_lab = lab.loc[ids, f'label_T{Tm}'].to_numpy()
    dist = lab.loc[ids, 'district'].to_numpy()
    groups = [('all', 'all', np.ones(len(ids), bool))]
    groups += [('label_T%d' % Tm, nm, strat_lab == nm) for nm in NAMES if (strat_lab == nm).any()]
    groups += [('district', str(int(d)), dist == d) for d in sorted(pd.unique(dist[~pd.isna(dist)]))]
    for kind, g, mask in groups:
        a = np.nan_to_num(M['transit'][mask], nan=np.inf).ravel()
        b = np.nan_to_num(R[mask], nan=np.inf).ravel()
        ww = np.repeat(w[mask], len(SERVICES))
        both = np.isfinite(a) & np.isfinite(b)
        diff = a[both] - b[both]
        rho = stats.spearmanr(a[both], b[both])[0] if both.sum() > 2 else np.nan
        row = dict(stratum=kind, group=g, nodes=int(mask.sum()), residents=round(w[mask].sum(), 0),
                   spearman_rho=round(rho, 3), median_diff_min=round(np.median(diff), 2) if len(diff) else np.nan,
                   share_within_5min=round(100 * (np.abs(diff) <= 5).mean(), 1) if len(diff) else np.nan)
        for T in Ts:
            row[f'agree_le{T}_pct_nodes'] = round(100 * ((a <= T) == (b <= T)).mean(), 1)
            row[f'agree_le{T}_pct_residents'] = round(100 * np.average((a <= T) == (b <= T), weights=ww), 1) \
                if ww.sum() > 0 else np.nan
            row[f'kappa_le{T}'] = round(kappa(a <= T, b <= T), 3)
            row[f'all11_model_T{T}_pct'] = round(100 * (np.nan_to_num(M['transit'][mask], nan=np.inf) <= T).all(1).mean(), 1)
            row[f'all11_r5_T{T}_pct'] = round(100 * (np.nan_to_num(R[mask], nan=np.inf) <= T).all(1).mean(), 1)
        strata.append(row)

    sh = pd.DataFrame(shares); sh.to_csv(os.path.join(out, 'tier_label_shares.csv'), index=False)
    pd.DataFrame(trans).to_csv(os.path.join(out, 'tier_transitions.csv'), index=False)
    st = pd.DataFrame(strata); st.to_csv(os.path.join(out, 'tier_agreement_strata.csv'), index=False)
    newlab.reset_index().to_csv(os.path.join(out, 'tier_labels_r5.csv.gz'), index=False)
    pd.set_option('display.width', 220)
    print("\n=== Label shares (% of residents): model transit vs R5 transit ===")
    print(sh.pivot_table(index=['variant', 'label'], columns='T',
                         values=['residents_pct_model', 'residents_pct_r5', 'residents_pct_r5_vehicle']).round(2).to_string())
    print("\n=== Agreement model vs R5 (selected nodes) ===")
    print(st[st.stratum != 'district'].iloc[:, :8 + 3].to_string(index=False))
    print(f"\nSaved in {out}  ({time.time() - t0:.0f} s)")



# ============================================================================

def main():
    ap = argparse.ArgumentParser(description='Check the model transit minutes against r5py (R5).')
    ap.add_argument('cmd', choices=['sample', 'tier'])
    config.add_city_arg(ap)
    ap.add_argument('--cache', required=True, help='Data/access_cache')
    ap.add_argument('--results', required=True, help='Results/access (minutes_main / labels_main / minutes_apparent)')
    ap.add_argument('--gtfs', default=None, help='Data/gtfs (feed folders as in config.py)')
    ap.add_argument('--osm', default=None, help='OSM extract (.osm.pbf)')
    ap.add_argument('--out', default=None, help='default <city folder>/Results/transit_check')
    ap.add_argument('--date', default=None, help='YYYY-MM-DD (default: the city day in config.py)')
    ap.add_argument('--start', default='08:00')
    ap.add_argument('--window_min', type=int, default=60)
    ap.add_argument('--skip', nargs='*', default=[], help='feed folders to leave out if R5 rejects them')
    ap.add_argument('--max_memory', default='12G', help='Java memory for R5 (default 12G)')
    # sample
    ap.add_argument('--n', type=int, default=500, help='sample: number of origins (default 500)')
    ap.add_argument('--seed', type=int, default=42, help='sample: random seed')
    # tier
    ap.add_argument('--scenario', default='main', help='tier: minutes_/labels_<scenario> (default main)')
    ap.add_argument('--scope', choices=['fail_walk', 'fail_walk_bike'], default='fail_walk')
    ap.add_argument('--Ts', default='10,15,20')
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--max_min', type=int, default=30)
    ap.add_argument('--speed_walking', type=float, default=5.04, help='km/h (5.04 = 1.4 m/s)')
    ap.add_argument('--veh_margin', type=float, default=1.0,
                    help='R5 trip = vehicle trip only if faster than road walking by more than this (min)')
    ap.add_argument('--analyse_only', action='store_true', help='tier: use saved chunks, do not run R5')
    o = ap.parse_args()
    if o.date is None:
        o.date = dt.datetime.strptime(config.get(o.city)['date'], '%Y%m%d').strftime('%Y-%m-%d')
    config.check_date(o.date.replace('-', ''))
    o.out = o.out or os.path.join(os.path.dirname(os.path.abspath(o.results)), 'transit_check')
    if o.cmd == 'sample':
        if not (o.gtfs and o.osm):
            raise SystemExit('sample needs --gtfs and --osm')
        return sample(o)
    return tier(o)


if __name__ == '__main__':
    main()
