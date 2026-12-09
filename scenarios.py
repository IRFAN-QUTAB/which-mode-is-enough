"""
scenarios.py  -  step 9: further scenarios and analyses on the access model
==========================================================================

Uses the SAME model as access_model.py (imported: network, speeds, state-expanded graph,
multi-source Dijkstra, label rule) on the same cache.  Nothing is written to Neo4j.

Sub-commands
------------
  shapley    all 2^5 = 32 combinations of the five realistic constraints (sidewalk, lts, wait,
             carc, slope).  Shapley value of every constraint (Shorrocks 2013) for the
             walking-sufficient, sustainable (walk + bike + transit) and car-dependent shares and
             for the residents with a worse label than in the "apparent" model.  Add-alone /
             drop-alone are kept as bounds (they are 2 of the 32 combinations).
  elderly    residents 65+ with several flat walking speeds (default 0.75, 0.9, 0.95, 1.1,
             1.2 m/s), cycling at 10 / 12 / 15 km/h or not at all, car parking 5 or 0 min.
             Barcelona with --age, --pop and -b: also 65-79 / 80+ (5-year age file) and an
             age-specific case (65-79 at --v6579, 80+ at --v80).
  roundtrip  time from the service BACK home (every link mirrored, slope in the return
             direction, one-way rules respected, parking at home); labels from max(out, back)
             and mean(out, back).
  network    walking-network sensitivity: main (sidewalks + OSM pedestrian ways),
             sidewalk_only (no pedestrian ways) and no sidewalk rule (all walkable road edges),
             for all residents and 65+; share of the sidewalk penalty explained by the
             pedestrian ways.
  variants   no new routing - reads the minutes / labels written by access_model.py run:
             no cycling (walk -> transit -> car), transit before bike, 9 services without the
             stops, continuous bundle time per mode (+ figure), leave one service out, and the
             least car-intensive mode per service for residents who are not walking-sufficient.

Outputs (--out, default <city folder>/Results/scenarios)
  shapley    shapley_subsets.csv, shapley_values.csv
  elderly    elderly_speeds.csv
  roundtrip  roundtrip_summary.csv, minutes_return_main.csv.gz, minutes_return_elderly.csv.gz
  network    network_sensitivity.csv
  variants   labels_variants.csv, bundle_time.csv, leave_one_out.csv, mixed_mode.csv,
             fig_bundle_time.png / .pdf

Examples
  python scenarios.py shapley   --city barcelona --cache ".../Data/access_cache"
  python scenarios.py elderly   --city barcelona --cache ".../Data/access_cache" ^
         --age ".../Data/population/2026_pad_mdbas_edat-q.csv" ^
         --pop ".../Data/population/2026_pad_mdbas_sexe.csv" -b ".../0301100100_UNITATS_ADM_POLIGONS.json"
  python scenarios.py roundtrip --city barcelona --cache ".../Data/access_cache"
  python scenarios.py network   --city barcelona --cache ".../Data/access_cache"
  python scenarios.py variants  --city barcelona --results ".../Results/access"
"""

import argparse
import itertools
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import access_model as A
import config

CONS = A.CONSTRAINTS                                # ['sidewalk', 'lts', 'wait', 'carc', 'slope']


# ============================================================================
#  helpers
# ============================================================================

def run_modes(N, P, cache, modes=A.MODES):
    """minutes per mode for parameter set P (re-uses identical mode runs)."""
    M = {}
    for mode in modes:
        key = (mode, tuple(sorted(A.mode_params(mode, P).items())))
        if key not in cache:
            Pm = dict(P)
            if not P['carc']:
                Pm.update(cong=0.0, park=0.0)
            cache[key] = A.mode_minutes(mode, N, Pm)
        M[mode] = cache[key]
    return M


def labs(M, T, order=('walk', 'bike', 'transit', 'car')):
    """label index 0..4 (walk, bike, transit, car, underserved) using only the modes in order."""
    lab = np.full(M['walk'].shape[0], 4)
    for m in reversed(order):
        lab[(M[m] <= T).sum(axis=1) == len(A.SERVICES)] = A.MODES.index(m)
    return lab


def pct(lab, w):
    return {A.LABELS[i]: 100 * w[lab == i].sum() / w.sum() for i in range(5)}



def default_out(o):
    if o.out:
        return o.out
    if getattr(o, 'cache', None):                    # <city>/Data/access_cache -> <city>/Results/scenarios
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(o.cache))), 'Results', 'scenarios')
    return os.path.join(os.path.dirname(os.path.abspath(o.results)), 'scenarios')   # <city>/Results/access


# ============================================================================
#  Shapley decomposition of the realism penalty
# ============================================================================

def shapley(o):
    out = default_out(o); os.makedirs(out, exist_ok=True)
    N = A.Net(o.cache, o.tag)
    pop = N.sw['pop'].fillna(0).astype(float).values
    base = dict(A.BASE, cong=o.cong, park=o.park)
    cache, rows, L = {}, [], {}
    for k in range(len(CONS) + 1):
        for S in itertools.combinations(CONS, k):
            P = dict(base, **{c: (c in S) for c in CONS})
            name = '+'.join(S) if S else 'apparent'
            print(f"\nSubset {name}")
            M = run_modes(N, P, cache)
            for T in (10, 15, 20):
                lab = labs(M, T)
                L[(frozenset(S), T)] = lab
                r = dict(subset=name, n_constraints=k, threshold=T, **{c: int(c in S) for c in CONS})
                r.update(pct(lab, pop))
                r['sustainable'] = 100 * pop[lab <= 2].sum() / pop.sum()
                rows.append(r)
    sub = pd.DataFrame(rows)
    # residents worse than apparent (same threshold)
    worse = []
    for _, r in sub.iterrows():
        S = frozenset(c for c in CONS if r[c] == 1)
        worse.append(pop[L[(S, r.threshold)] > L[(frozenset(), r.threshold)]].sum())
    sub['residents_worse_vs_apparent'] = np.round(worse, 0)
    sub.to_csv(os.path.join(out, 'shapley_subsets.csv'), index=False)

    metrics = ['walking-sufficient', 'sustainable', 'car-dependent', 'residents_worse_vs_apparent']
    n = len(CONS)
    vals = []
    for T in (10, 15, 20):
        st = sub[sub.threshold == T]
        v = {frozenset(c for c in CONS if r[c] == 1): r for _, r in st.iterrows()}
        full, empty = v[frozenset(CONS)], v[frozenset()]
        for m in metrics:
            for c in CONS:
                phi = 0.0
                others = [x for x in CONS if x != c]
                for k in range(n):
                    wgt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                    for S in itertools.combinations(others, k):
                        S = frozenset(S)
                        phi += wgt * (v[S | {c}][m] - v[S][m])
                add = v[frozenset([c])][m] - empty[m]
                drop = full[m] - v[frozenset(CONS) - {c}][m]
                vals.append(dict(threshold=T, metric=m, constraint=c, shapley=round(phi, 3),
                                 added_alone=round(add, 3), removed_alone=round(drop, 3),
                                 total_change=round(full[m] - empty[m], 3)))
    sv = pd.DataFrame(vals)
    sv.to_csv(os.path.join(out, 'shapley_values.csv'), index=False)
    chk = sv.groupby(['threshold', 'metric']).agg(sum_shapley=('shapley', 'sum'), total=('total_change', 'first'))
    print("\n=== Shapley values, T = 15 min (sum over constraints = total change apparent -> main) ===")
    print(sv[sv.threshold == 15].to_string(index=False))
    print("\nCheck (efficiency: sum of Shapley = total change):")
    print(chk.round(3).to_string())
    print(f"\nSaved in {out}")


# ============================================================================
#  older adults: speeds, cycling speed, parking, 65-79 / 80+
# ============================================================================

def age_weights(N, age_path, pop_path, boundary):
    """pop 65-79 and 80+ per node = node pop65 x (section share of 65-79 / 80+ in 65+)."""
    import geopandas as gpd
    pp = pd.read_csv(pop_path)
    pop = pp.groupby('Seccio_Censal')['Valor'].sum() if 'Seccio_Censal' in pp else None
    a = pd.read_csv(age_path, dtype={'Valor': str})
    a['v'] = pd.to_numeric(a['Valor'], errors='coerce')
    a['sup'] = a['v'].isna()
    known = a.groupby('Seccio_Censal')['v'].sum()
    n_sup = a.groupby('Seccio_Censal')['sup'].sum()
    resid = (pop.reindex(known.index) - known).clip(lower=0) if pop is not None else 0 * known
    fill = (resid / n_sup.where(n_sup > 0)).fillna(0)                 # same rule as population.py
    a['v'] = a['v'].fillna(a['Seccio_Censal'].map(fill))
    g80 = a[a['EDAT_Q'] >= 16].groupby('Seccio_Censal')['v'].sum()      # EDAT_Q 16 = 80-84
    g65 = a[a['EDAT_Q'] >= 13].groupby('Seccio_Censal')['v'].sum()      # EDAT_Q 13 = 65-69
    share80 = (g80 / g65.where(g65 > 0)).fillna(0)
    adm = gpd.read_file(boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    sc = adm[adm['TIPUS_UA'] == 'SEC_CENS'].to_crs(25831).copy()
    sc['sec'] = sc['DISTRICTE'].astype(int) * 1000 + sc['SEC_CENS'].astype(int)
    g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(N.sw.lon.astype(float), N.sw.lat.astype(float)),
                         crs=4326).to_crs(25831)
    j = gpd.sjoin(g, sc[['sec', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')].sort_index()
    s80 = j['sec'].map(share80).fillna(0).values
    p65 = N.sw['pop65'].fillna(0).astype(float).values
    p80 = p65 * s80
    print(f"  65+ {p65.sum():,.0f}: 65-79 {p65.sum() - p80.sum():,.0f}, 80+ {p80.sum():,.0f} "
          f"({100 * p80.sum() / p65.sum():.1f} % of 65+)")
    return p65 - p80, p80


def elderly(o):
    out = default_out(o); os.makedirs(out, exist_ok=True)
    N = A.Net(o.cache, o.tag)
    p65 = N.sw['pop65'].fillna(0).astype(float).values
    groups = {'65+': p65}
    if o.age and o.pop and o.boundary:
        p6579, p80 = age_weights(N, o.age, o.pop, o.boundary)
        groups.update({'65-79': p6579, '80+': p80})
    speeds = [float(x) for x in o.speeds.split(',')]
    for v in (o.v6579, o.v80):
        if v not in speeds:
            speeds.append(v)
    base = dict(A.BASE, cong=o.cong, park=o.park)
    cache, rows, per_speed = {}, [], {}
    for v in sorted(speeds):
        for vb in (10.0, 12.0, 15.0):
            for park in (o.park, 0.0):
                P = dict(base, v_walk=v, v_bike=vb, park=park, elderly=True)
                print(f"\nwalk {v} m/s, bike {vb} km/h, parking {park / 60:.0f} min")
                M = run_modes(N, P, cache)
                per_speed[(v, vb, park)] = M
                for T in (10, 15, 20):
                    for cyc in ('with cycling', 'no cycling'):
                        if cyc == 'with cycling':
                            lab = labs(M, T)
                        else:
                            if vb != 15.0:
                                continue                      # no-cycling result does not depend on vb
                            lab = labs(M, T, order=('walk', 'transit', 'car'))
                        for gname, w in groups.items():
                            r = dict(group=gname, walk_ms=v, bike_kmh=vb if cyc == 'with cycling' else None,
                                     parking_min=park / 60, cycling=cyc, threshold=T)
                            r.update({k: round(x, 2) for k, x in pct(lab, w).items()})
                            rows.append(r)
    # age-specific combination: 65-79 at v6579, 80+ at v80 (no cycling and with cycling at 12 km/h)
    if '80+' in groups:
        for park in (o.park, 0.0):
            for cyc, vb, order in (('no cycling', 15.0, ('walk', 'transit', 'car')),
                                   ('with cycling', 12.0, ('walk', 'bike', 'transit', 'car'))):
                for T in (10, 15, 20):
                    la = labs(per_speed[(o.v6579, vb, park)], T, order)
                    lb = labs(per_speed[(o.v80, vb, park)], T, order)
                    w = np.r_[groups['65-79'], groups['80+']]
                    r = dict(group=f'65+ age-specific (65-79 {o.v6579} m/s, 80+ {o.v80} m/s)', walk_ms=None,
                             bike_kmh=vb if cyc == 'with cycling' else None, parking_min=park / 60,
                             cycling=cyc, threshold=T)
                    r.update({k: round(x, 2) for k, x in pct(np.r_[la, lb], w).items()})
                    rows.append(r)
    el = pd.DataFrame(rows)
    el.to_csv(os.path.join(out, 'elderly_speeds.csv'), index=False)
    sel = el[(el.threshold == 15) & (el.parking_min == o.park / 60) & (el.group == '65+')]
    print("\n=== 65+, T = 15 min, parking as main ===")
    print(sel.to_string(index=False))
    print(f"\nSaved in {out}")


# ============================================================================
#  round trip (service -> home)
# ============================================================================

class GF(A.G):
    def forward_csr(self):
        s = np.concatenate(self.src); d = np.concatenate(self.dst); w = np.concatenate(self.w)
        o = np.lexsort((w, d, s))
        s, d, w = s[o], d[o], w[o]
        first = np.r_[True, (s[1:] != s[:-1]) | (d[1:] != d[:-1])]
        return csr_matrix((w[first], (s[first], d[first])), shape=(self.n, self.n))


def walk_core(g, N, P, sw_off, rj_off):
    """walking layer of access_model.add_walk_layer WITHOUT the egress to the services."""
    v = P['v_walk']
    if P['sidewalk']:
        s = A.slope(N.zs[N.wb] - N.zs[N.wa], N.wl, P['slope'])
        g.add(sw_off + N.wa, sw_off + N.wb, N.wl / A.walk_speed(s, v))
        m = A.fill_edges(N, P) if P['fill'] else np.zeros(len(N.ru), bool)
    else:
        m = N.r_walk
    u, w_, L = N.ru[m], N.rv[m], N.rl[m]
    s = A.slope(N.zr[w_] - N.zr[u], L, P['slope'])
    g.add(rj_off + u, rj_off + w_, L / A.walk_speed(s, v))
    g.add(rj_off + w_, rj_off + u, L / A.walk_speed(-s, v))
    t = N.idist / v
    g.add(sw_off + N.ia, rj_off + N.ib, t); g.add(rj_off + N.ib, sw_off + N.ia, t)
    t = N.sj_d / v
    g.add(sw_off + N.sj_s, rj_off + N.sj_j, t); g.add(rj_off + N.sj_j, sw_off + N.sj_s, t)


def ingress(g, N, P, sw_off, rj_off, poi_off):
    """from the service door into a walking layer (mirror of the egress links)."""
    v = P['v_walk']
    if P['sidewalk']:
        g.add(poi_off + N.nw_p, sw_off + A.nan_to_neg(N.nw_n), N.nw_d / v)
        k = N.pj_nowalk
        g.add(poi_off + N.pj_p[k], rj_off + N.pj_j[k], N.pj_d[k] / v)
    else:
        g.add(poi_off + N.pj_p, rj_off + N.pj_j, N.pj_d / v)


def build_return(mode, N, P):
    """service -> home.  H = walking layer at home (destination), S = walking layer at the
    service before the vehicle.  Forward graph; Dijkstra from the services."""
    g = GF()
    H_sw, H_rj = g.block(N.Ns), g.block(N.Nr)
    POI = g.block(N.Np)
    walk_core(g, N, P, H_sw, H_rj)
    ingress(g, N, P, H_sw, H_rj, POI)                       # walking only
    v = P['v_walk']
    if mode == 'bike':
        B = g.block(N.Nr)
        S_sw, S_rj = g.block(N.Ns), g.block(N.Nr)
        walk_core(g, N, P, S_sw, S_rj)
        ingress(g, N, P, S_sw, S_rj, POI)
        m = N.r_bike & ((N.r_lts <= 2) if P['lts'] else True)
        u, w_, L = N.ru[m], N.rv[m], N.rl[m]
        s = A.slope(N.zr[w_] - N.zr[u], L, P['slope'])
        g.add(B + u, B + w_, L / A.bike_speed(s, P['v_bike'], v))
        j = np.where(N.j_bike)[0]
        g.add(S_rj + j, B + j, 30.0)                          # unlock at the service
        g.add(B + j, H_rj + j, 30.0)                          # lock at home
        g.add(POI + N.nb_p, B + A.nan_to_neg(N.nb_n), N.nb_d / v + 30.0)
    elif mode == 'car':
        C = g.block(N.Nr)
        S_sw, S_rj = g.block(N.Ns), g.block(N.Nr)
        walk_core(g, N, P, S_sw, S_rj)
        ingress(g, N, P, S_sw, S_rj, POI)
        m = N.r_drv & np.isfinite(N.r_tcar)
        g.add(C + N.ru[m], C + N.rv[m], N.r_tcar[m] * (1 + P['cong']))
        j = np.where(N.j_car)[0]
        g.add(S_rj + j, C + j, 0.0)                           # car parked at the service
        g.add(C + j, H_rj + j, P['park'])                     # park at home
        g.add(POI + N.nc_p, C + A.nan_to_neg(N.nc_n), N.nc_d / v)
    elif mode == 'transit':
        TS, RS = g.block(N.Nt), g.block(N.Nq)
        t = N.ac_d / v
        g.add(H_sw + A.nan_to_neg(N.ac_s), TS + A.nan_to_neg(N.ac_t), t)
        g.add(TS + A.nan_to_neg(N.ac_t), H_sw + A.nan_to_neg(N.ac_s), t)
        t = N.fa_d / v
        g.add(H_rj + N.fa_j, TS + N.fa_t, t); g.add(TS + N.fa_t, H_rj + N.fa_j, t)
        g.add(TS + A.nan_to_neg(N.bo_t), RS + A.nan_to_neg(N.bo_q), N.bo_w if P['wait'] else 0.0)
        g.add(RS + A.nan_to_neg(N.ri_a), RS + A.nan_to_neg(N.ri_b), N.ri_t)
        g.add(RS + A.nan_to_neg(N.al_q), TS + A.nan_to_neg(N.al_t), 0.0)
    return g.forward_csr(), H_sw, POI


def return_minutes(mode, N, P):
    t0 = time.time()
    F, H_sw, POI = build_return(mode, N, P)
    out = np.full((N.Ns, len(A.SERVICES)), np.nan)
    for k, sname in enumerate(A.SERVICES):
        sel = N.poi['type'].values == sname
        if not P['buffer']:
            sel &= N.poi['src'].values != 'osm'
        src = POI + np.where(sel)[0]
        if len(src) == 0:
            continue
        d = dijkstra(F, directed=True, indices=src, min_only=True, limit=A.LIMIT_S)
        m = d[H_sw:H_sw + N.Ns] / 60.0
        m[~np.isfinite(m)] = np.nan
        out[:, k] = m
    print(f"    {mode:7s} return done ({F.shape[0]:,} nodes, {time.time() - t0:.0f} s)")
    return out


def roundtrip(o):
    out = default_out(o); os.makedirs(out, exist_ok=True)
    N = A.Net(o.cache, o.tag)
    pop = N.sw['pop'].fillna(0).astype(float).values
    p65 = N.sw['pop65'].fillna(0).astype(float).values
    base = dict(A.BASE, cong=o.cong, park=o.park)
    rows = []
    for name, P, w in (('main', base, pop), ('elderly', dict(base, v_walk=0.75, elderly=True), p65)):
        print(f"\nScenario {name}: outbound")
        Mo = run_modes(N, P, {}, A.MODES if not o.modes else o.modes.split(','))
        print(f"Scenario {name}: return")
        Mb = {}
        for mode in Mo:
            Pm = dict(P)
            if not P['carc']:
                Pm.update(cong=0.0, park=0.0)
            Mb[mode] = return_minutes(mode, N, Pm)
        cols = {'sw_id': N.sw['id'].values}
        for m in Mb:
            for k, s in enumerate(A.SERVICES):
                cols[f'{m}_{s}'] = np.round(Mb[m][:, k], 2)
        pd.DataFrame(cols).to_csv(os.path.join(out, f'minutes_return_{name}.csv.gz'), index=False)
        inf = lambda x: np.where(np.isnan(x), np.inf, x)
        for m in Mo:
            a, b = inf(Mo[m]), inf(Mb[m])
            ok = np.isfinite(a) & np.isfinite(b)
            d = b[ok] - a[ok]
            print(f"  {m:7s} back - out: median {np.median(d):+.2f} min, mean {d.mean():+.2f}, "
                  f"|diff| > 2 min for {100 * (np.abs(d) > 2).mean():.1f} % of node-service pairs")
        if len(Mo) < 4:
            continue
        for kind, f in (('outbound', lambda a, b: a), ('return', lambda a, b: b),
                        ('max(out, back)', np.fmax), ('mean(out, back)', lambda a, b: (a + b) / 2)):
            MM = {m: f(inf(Mo[m]), inf(Mb[m])) for m in Mo}
            for T in (10, 15, 20):
                for order in (('walk', 'bike', 'transit', 'car'), ('walk', 'transit', 'car')):
                    r = dict(scenario=name, definition=kind, threshold=T,
                             cycling='with cycling' if 'bike' in order else 'no cycling')
                    r.update({k: round(x, 2) for k, x in pct(labs(MM, T, order), w).items()})
                    rows.append(r)
    if rows:
        rt = pd.DataFrame(rows)
        rt.to_csv(os.path.join(out, 'roundtrip_summary.csv'), index=False)
        print("\n=== Round trip, T = 15 min ===")
        print(rt[rt.threshold == 15].to_string(index=False))
    print(f"\nSaved in {out}")



# ============================================================================
#  walking-network sensitivity
# ============================================================================

def network(o):
    out = default_out(o); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    N = A.Net(o.cache, o.tag)
    pop = N.sw['pop'].fillna(0).astype(float).values
    p65 = N.sw['pop65'].fillna(0).astype(float).values
    base = dict(A.BASE, cong=o.cong, park=o.park)
    old = dict(base, v_walk=0.75, elderly=True)
    runs = (('all residents', 'main (sidewalks + pedestrian ways)', base, pop),
            ('all residents', 'sidewalk_only', dict(base, network='sidewalk_only'), pop),
            ('all residents', 'no sidewalk rule', dict(base, sidewalk=False), pop),
            ('65+ (0.75 m/s)', 'main (sidewalks + pedestrian ways)', old, p65),
            ('65+ (0.75 m/s)', 'sidewalk_only', dict(old, network='sidewalk_only'), p65),
            ('65+ (0.75 m/s)', 'no sidewalk rule', dict(old, sidewalk=False), p65))
    cache, rows = {}, []
    for grp, name, P, w in runs:
        print(f"\n{grp}: {name}")
        M = run_modes(N, P, cache)
        for T in (10, 15, 20):
            for cyc, order in (('with cycling', ('walk', 'bike', 'transit', 'car')),
                               ('no cycling', ('walk', 'transit', 'car'))):
                r = dict(group=grp, network=name, threshold=T, cycling=cyc)
                r.update({k: round(x, 2) for k, x in pct(labs(M, T, order), w).items()})
                rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'network_sensitivity.csv'), index=False)
    print("\n=== Walking-sufficient share by walking network ===")
    for grp in ('all residents', '65+ (0.75 m/s)'):
        for T in (10, 15, 20):
            g = res[(res.group == grp) & (res.threshold == T) & (res.cycling == 'with cycling')].set_index('network')
            a, b, c = (g.loc[k, 'walking-sufficient'] for k in
                       ('sidewalk_only', 'main (sidewalks + pedestrian ways)', 'no sidewalk rule'))
            share = 100 * (b - a) / (c - a) if c > a else float('nan')
            print(f"  {grp:15s} T={T}: sidewalk_only {a:5.1f} -> main {b:5.1f} -> no rule {c:5.1f}  "
                  f"(pedestrian ways = {share:.0f} % of the sidewalk penalty)")
    print(f"\nSaved in {out}  ({time.time() - t0:.0f} s)")


# ============================================================================
#  variants without new routing (reads Results/access)
# ============================================================================

SERVICES = A.SERVICES
MODES = A.MODES
STOPS = ['metro_tram_stop', 'bus_stop']
NAME = {'walk': 'walking-sufficient', 'bike': 'cycling-dependent', 'transit': 'transit-dependent',
        'car': 'car-dependent'}
COL = {'walk': '#009E73', 'bike': '#56B4E9', 'transit': '#E69F00', 'car': '#D55E00'}
THRESHOLDS = (10, 15, 20)


def minutes(path, services):
    """dict mode -> array (nodes x services); NaN (not reached in 30 min) -> inf."""
    m = pd.read_csv(path)
    out = {md: m[[f'{md}_{s}' for s in services]].to_numpy(float) for md in MODES}
    for md in out:
        out[md] = np.where(np.isnan(out[md]), np.inf, out[md])
    return m['sw_id'].values, out


def label_shares(M, order, T, w):
    """Label = first mode in `order` that reaches all services within T; returns % of w."""
    lab = np.full(len(w), 'underserved', dtype=object)
    done = np.zeros(len(w), bool)
    for md in order:
        ok = (M[md] <= T).all(axis=1) & ~done
        lab[ok] = NAME[md]
        done |= ok
    tot = w.sum()
    names = [NAME[m] for m in order] + ['underserved']
    return {n: 100 * w[lab == n].sum() / tot for n in names}


def wq(x, w, q):
    """weighted quantile (x may contain inf)."""
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q)]


def variants(o):
    out = default_out(o)
    os.makedirs(out, exist_ok=True)
    o.city = config.get(o.city)['name']

    lab = pd.read_csv(os.path.join(o.results, 'labels_main.csv.gz'))
    ids, M = minutes(os.path.join(o.results, 'minutes_main.csv.gz'), SERVICES)
    ide, ME = minutes(os.path.join(o.results, 'minutes_elderly.csv.gz'), SERVICES)
    if not (np.array_equal(ids, lab['sw_id'].values) and np.array_equal(ide, ids)):
        raise SystemExit("sw_id order differs between minutes and labels files")
    pop = lab['population'].fillna(0).to_numpy(float)
    p65 = lab['pop65'].fillna(0).to_numpy(float)
    _, M9 = minutes(os.path.join(o.results, 'minutes_main.csv.gz'), [s for s in SERVICES if s not in STOPS])
    _, ME9 = minutes(os.path.join(o.results, 'minutes_elderly.csv.gz'), [s for s in SERVICES if s not in STOPS])
    print(f"{o.city}: {len(ids)} nodes, {pop.sum():,.0f} residents, {p65.sum():,.0f} aged 65+")

    # ------------------------------------------------------------------ mode-order variants + 9 services
    variants = [
        ('all residents', 'main order (walk, bike, transit, car)', M, ['walk', 'bike', 'transit', 'car'], pop),
        ('all residents', 'no cycling (walk, transit, car)', M, ['walk', 'transit', 'car'], pop),
        ('all residents', 'transit before bike (walk, transit, bike, car)', M, ['walk', 'transit', 'bike', 'car'], pop),
        ('all residents', '9 services, no stops – main order', M9, ['walk', 'bike', 'transit', 'car'], pop),
        ('all residents', '9 services, no stops – no cycling', M9, ['walk', 'transit', 'car'], pop),
        ('65+ (0.75 m/s)', 'main order (walk, bike, transit, car)', ME, ['walk', 'bike', 'transit', 'car'], p65),
        ('65+ (0.75 m/s)', 'no cycling (walk, transit, car)', ME, ['walk', 'transit', 'car'], p65),
        ('65+ (0.75 m/s)', 'transit before bike (walk, transit, bike, car)', ME, ['walk', 'transit', 'bike', 'car'], p65),
        ('65+ (0.75 m/s)', '9 services, no stops – no cycling', ME9, ['walk', 'transit', 'car'], p65),
    ]
    rows = []
    for grp, var, MM, order, w in variants:
        for T in THRESHOLDS:
            s = label_shares(MM, order, T, w)
            r = dict(group=grp, variant=var, threshold=T)
            for n in ['walking-sufficient', 'cycling-dependent', 'transit-dependent', 'car-dependent', 'underserved']:
                r[n] = round(s.get(n, np.nan), 2)
            r['non_car_option'] = round(sum(s.get(NAME[m], 0) for m in ('walk', 'bike', 'transit') if m in order), 2)
            rows.append(r)
    lv = pd.DataFrame(rows)
    lv.to_csv(os.path.join(out, 'labels_variants.csv'), index=False)
    print("\n=== Label shares, T = 15 min (% of the group) ===")
    print(lv[lv.threshold == 15].drop(columns='threshold').to_string(index=False))

    # ------------------------------------------------------------------ bundle time
    rows = []
    B, BE = {m: M[m].max(axis=1) for m in MODES}, {m: ME[m].max(axis=1) for m in MODES}
    for grp, BB, w in [('all residents', B, pop), ('65+ (0.75 m/s)', BE, p65)]:
        for m in MODES:
            x = BB[m]
            r = dict(group=grp, mode=m)
            for q in (0.10, 0.25, 0.50, 0.75, 0.90):
                v = wq(x, w, q)
                r[f'p{int(q * 100)}_min'] = round(v, 1) if np.isfinite(v) else '>30'
            for T in (10, 15, 20, 30):
                r[f'share_le{T}'] = round(100 * w[x <= T].sum() / w.sum(), 2)
            rows.append(r)
    bt = pd.DataFrame(rows)
    bt.to_csv(os.path.join(out, 'bundle_time.csv'), index=False)
    print("\n=== Bundle time (time to reach ALL 11 services), population-weighted ===")
    print(bt.to_string(index=False))
    # consistency: walking-sufficient at 15 from bundle time = label file
    ws_bt = 100 * pop[B['walk'] <= 15].sum() / pop.sum()
    ws_lab = 100 * pop[lab['label_T15'].values == 'walking-sufficient'].sum() / pop.sum()
    print(f"check: walking-sufficient at 15 min from bundle time {ws_bt:.2f} % = labels file {ws_lab:.2f} %")

    # ------------------------------------------------------------------ leave one service out
    rows = []
    for k, s in enumerate(['none'] + SERVICES):
        keep = [j for j in range(len(SERVICES)) if SERVICES[j] != s]
        w_all = (M['walk'][:, keep] <= 15).all(axis=1)
        w_65 = (ME['walk'][:, keep] <= 15).all(axis=1)
        rows.append(dict(service_left_out=s,
                         walking_sufficient_all=round(100 * pop[w_all].sum() / pop.sum(), 2),
                         walking_sufficient_65=round(100 * p65[w_65].sum() / p65.sum(), 2),
                         single_service_walk_le15_all=(round(100 * pop[M['walk'][:, SERVICES.index(s)] <= 15].sum()
                                                             / pop.sum(), 2) if s != 'none' else np.nan)))
    lo = pd.DataFrame(rows)
    lo.to_csv(os.path.join(out, 'leave_one_out.csv'), index=False)
    print("\n=== Walking-sufficient at 15 min with one service left out ===")
    print(lo.to_string(index=False))

    # ------------------------------------------------------------------ mixed modes
    nw = ~(M['walk'] <= 15).all(axis=1)
    rows = []
    for k, s in enumerate(SERVICES):
        best = np.full(len(pop), 'none', dtype=object)
        for m in reversed(MODES):
            best[M[m][:, k] <= 15] = m
        w = pop[nw]
        r = dict(service=s)
        for m in MODES + ['none']:
            r[f'{m}_%'] = round(100 * w[best[nw] == m].sum() / w.sum(), 2)
        rows.append(r)
    mixed_all = np.ones(len(pop), bool)
    for k in range(len(SERVICES)):
        mixed_all &= np.minimum.reduce([M[m][:, k] for m in ('walk', 'bike', 'transit')]) <= 15
    mx = pd.DataFrame(rows)
    mx.to_csv(os.path.join(out, 'mixed_mode.csv'), index=False)
    print(f"\n=== Residents NOT walking-sufficient ({100 * pop[nw].sum() / pop.sum():.1f} %): "
          "least car-intensive mode per service (15 min) ===")
    print(mx.to_string(index=False))
    print(f"Mixed walk/bike/transit (any mode per service) reaches all 11 for "
          f"{100 * pop[mixed_all].sum() / pop.sum():.2f} % of all residents")

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    xs = np.linspace(0, 30, 301)
    for ax, (title, BB, w) in zip(axes, [('(a) All residents (walking 1.4 m/s)', B, pop),
                                        ('(b) Residents 65+ (walking 0.75 m/s)', BE, p65)]):
        for m in MODES:
            y = [100 * w[BB[m] <= t].sum() / w.sum() for t in xs]
            ax.plot(xs, y, color=COL[m], lw=1.4, label={'walk': 'Walk', 'bike': 'Bike (LTS ≤ 2)',
                                                        'transit': 'Public transport', 'car': 'Car'}[m])
        for t in THRESHOLDS:
            ax.axvline(t, color='#BBBBBB', lw=0.6, ls='--' if t == 15 else ':')
        ax.set_title(title, loc='left')
        ax.set_xlabel('Bundle time: minutes to reach all 11 services')
        ax.set_xlim(0, 30); ax.set_ylim(0, 100)
        ax.grid(color='#E6E6E6', lw=0.4); ax.set_axisbelow(True)
    axes[0].set_ylabel('% of residents')
    axes[0].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'fig_bundle_time.{ext}'), dpi=300, bbox_inches='tight')
    print(f"\nSaved in {out}")



# ============================================================================

def main():
    ap = argparse.ArgumentParser(description='Shapley, older adults, round trip, walking network, variants.')
    ap.add_argument('cmd', choices=['shapley', 'elderly', 'roundtrip', 'network', 'variants'])
    config.add_city_arg(ap)
    ap.add_argument('--cache', default=None, help='Data/access_cache (all but variants)')
    ap.add_argument('--results', default=None, help='variants: Results/access of access_model.py run')
    ap.add_argument('--out', default=None, help='default <city folder>/Results/scenarios')
    ap.add_argument('--tag', default='0809', help='transit window (default 0809)')
    ap.add_argument('--cong', type=float, default=None, help='car congestion (default: config.py, morning)')
    ap.add_argument('--park', type=float, default=300.0)
    ap.add_argument('--speeds', default='0.75,0.9,0.95,1.1,1.2', help='elderly: 65+ flat walking speeds (m/s)')
    ap.add_argument('--v6579', type=float, default=1.2, help='elderly, age-specific case: 65-79 (m/s)')
    ap.add_argument('--v80', type=float, default=0.95, help='elderly, age-specific case: 80+ (m/s)')
    ap.add_argument('--age', default=None, help='Barcelona: 2026_pad_mdbas_edat-q.csv (for 65-79 / 80+)')
    ap.add_argument('--pop', default=None, help='Barcelona: 2026_pad_mdbas_sexe.csv')
    ap.add_argument('--boundary', '-b', default=None, help='Barcelona: 0301100100_UNITATS_ADM_POLIGONS.json')
    ap.add_argument('--modes', default=None, help='(testing) roundtrip only for these modes, e.g. walk')
    o = ap.parse_args()
    if o.cmd == 'variants':
        if not o.results:
            raise SystemExit('variants needs --results (Results/access)')
        return variants(o)
    if not o.cache:
        raise SystemExit(f'{o.cmd} needs --cache')
    if o.cong is None:
        o.cong = config.get(o.city)['cong_morning']
    {'shapley': shapley, 'elderly': elderly, 'roundtrip': roundtrip, 'network': network}[o.cmd](o)


if __name__ == '__main__':
    main()
