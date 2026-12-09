"""
sidewalk_audit.py  -  step 12: Street View audit of the sidewalk rule
=====================================================================

Is the sidewalk penalty real (no usable sidewalk / crossing) or an artefact of missing sidewalk
data?  The audit is drawn on the walking network "sidewalk layer only" (scenario sidewalk_only of
access_model.py run --scenarios all): this audit showed that 78 % of the barriers are pedestrian
squares, shared-surface streets, footbridges, crossings and stairs that exist but are missing in
the sidewalk layer, which is why the main model adds the OSM pedestrian ways (see access_model.py).
--base main audits the penalty that remains in the main model.

Sub-commands
------------
  sample     populated nodes whose label at T changes because of the sidewalk rule
             (walking-sufficient without the rule = scenario drop_sidewalk, not walking-sufficient
             in --base).  Two strata, sampled separately (stratified random sample, --seed):
               severe    with the rule at least one service is not reached on foot in 30 min
               moderate  all services reached in 30 min, but the detour pushes the slowest over T
             --n_severe / --n_moderate nodes per stratum, at least --min_dist m apart and at most
             --max_per_barri per neighbourhood.  Writes the audit sheet with Google Maps /
             Street View / OpenStreetMap links and the stratum sizes (nodes, residents).
  barriers   for every node of the sheet, WHERE to look: the node is routed to its slowest
             "worst" service on the no-rule walking network; along that path the --base walking
             time is compared with the no-rule time, and the edge where this excess jumps most
             (or where the --base network ends) is the barrier.  Its coordinates, OSM highway type,
             length of OSM pedestrian ways and links are added to the sheet.
  summarise  the filled sheet -> share real / artefact / unclear with 95 % Wilson intervals,
             per stratum and weighted by the residents of the strata.

What to fill in (empty columns of the sheet, one row per node), looking at the barrier place:
  audit_sidewalk   yes / partial / no    - is there a usable sidewalk on the walked route?
  audit_crossing   yes / no              - can the barrier street be crossed there?
  audit_verdict    real / artefact / unclear
                   real      no usable sidewalk / no crossing (road without sidewalk, ring-road
                             slip, stairs only, fenced park road) -> the detour is real
                   artefact  a usable sidewalk or crossing exists that the sidewalk data do not
                             contain (missing crossing, missing pedestrian street) -> data gap
                   unclear   imagery does not allow a decision
  audit_comment    free text

Outputs (--out, default <city folder>/Results/sidewalk_audit)
  sample     audit_sheet.csv, audit_points.geojson, audit_strata.csv
  barriers   audit_sheet_barriers.csv (next to the sheet)
  summarise  audit_summary.csv

Examples
  python sidewalk_audit.py sample    --city barcelona --results ".../Results/access" --cache ".../Data/access_cache"
  python sidewalk_audit.py barriers  --city barcelona --cache ".../Data/access_cache" ^
         --sheet ".../Results/sidewalk_audit/audit_sheet.csv"
  python sidewalk_audit.py summarise --city barcelona --sheet ".../Results/sidewalk_audit/audit_sheet_barriers.csv"
"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

import access_model as A
import config
from scenarios import GF, walk_core

SERVICES = A.SERVICES
DISTRICTS = {
    'barcelona': {1: 'Ciutat Vella', 2: 'Eixample', 3: 'Sants-Montjuic', 4: 'Les Corts', 5: 'Sarria-Sant Gervasi',
                  6: 'Gracia', 7: 'Horta-Guinardo', 8: 'Nou Barris', 9: 'Sant Andreu', 10: 'Sant Marti'},
    'paris': {a: f'Paris {a}{"er" if a == 1 else "e"}' for a in range(1, 21)},
}
ORIGIN = {'barcelona': (41.4, 2.17), 'paris': (48.86, 2.35)}   # local metric frame for --min_dist
PED = re.compile(r'footway|pedestrian|living_street|path|steps|corridor|track|bridleway')   # OSM ways for walking


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def summarise(path, out):
    a = pd.read_csv(path, sep=None, engine='python', dtype=str, encoding='utf-8-sig')   # Excel may save with ';'
    a['v'] = a['audit_verdict'].astype(str).str.strip().str.lower().replace({'artifact': 'artefact'})
    a = a[a.v.isin(['real', 'artefact', 'unclear'])]
    sf = os.path.join(os.path.dirname(os.path.abspath(path)), 'audit_strata.csv')
    wts = pd.read_csv(sf).set_index('stratum')['residents'] if os.path.exists(sf) else None
    rows = []
    for grp, d in [('all audited (unweighted)', a)] + [(g, d) for g, d in a.groupby('stratum')]:
        n = len(d)
        for k in ('real', 'artefact', 'unclear'):
            c = int((d.v == k).sum())
            lo, hi = wilson(c, n)
            rows.append(dict(group=grp, verdict=k, nodes=c, pct=round(100 * c / n, 1) if n else np.nan,
                             ci95_low=round(lo, 1), ci95_high=round(hi, 1), n_audited=n))
    if wts is not None:                       # population-weighted over strata
        for k in ('real', 'artefact', 'unclear'):
            p = sum(wts[g] * (d.v == k).mean() for g, d in a.groupby('stratum')) / wts.sum()
            rows.append(dict(group='city (strata weighted by residents)', verdict=k, nodes=np.nan,
                             pct=round(100 * p, 1), ci95_low=np.nan, ci95_high=np.nan, n_audited=len(a)))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, 'audit_summary.csv'), index=False)
    print(s.to_string(index=False))
    print(f"\nAudited {len(a)} rows; saved audit_summary.csv in {out}")


# ============================================================================
#  sample
# ============================================================================

def sample(o, out):
    T = o.T
    lm = pd.read_csv(os.path.join(o.results, f'labels_{o.base}.csv.gz')).set_index('sw_id')
    ld = pd.read_csv(os.path.join(o.results, 'labels_drop_sidewalk.csv.gz')).set_index('sw_id').reindex(lm.index)
    cols = [f'walk_{s}' for s in SERVICES]
    mm = pd.read_csv(os.path.join(o.results, f'minutes_{o.base}.csv.gz'), usecols=['sw_id'] + cols).set_index('sw_id').reindex(lm.index)
    md = pd.read_csv(os.path.join(o.results, 'minutes_drop_sidewalk.csv.gz'), usecols=['sw_id'] + cols).set_index('sw_id').reindex(lm.index)
    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl')).set_index('id').reindex(lm.index)

    lab = f'label_T{T}'
    ch = (lm.population > 0) & (ld[lab] == 'walking-sufficient') & (lm[lab] != 'walking-sufficient')
    bm = mm.fillna(np.inf).max(axis=1)
    bd = md.fillna(np.inf).max(axis=1)
    gap = (bm - bd).where(np.isfinite(bm), 99.0)
    over = (mm.fillna(np.inf).to_numpy() > T)
    worst = pd.Series([', '.join(np.array(SERVICES)[r]) for r in over], index=lm.index)
    print(f"Nodes whose label at T = {T} changes because of the sidewalk constraint: {int(ch.sum())} "
          f"({lm.population[ch].sum():.0f} residents, {100 * lm.population[ch].sum() / lm.population.sum():.2f} %)")

    cand = lm.index[ch]
    stratum = pd.Series(np.where(np.isfinite(bm.loc[cand]), 'moderate', 'severe'), index=cand)
    xy = sw.loc[cand, ['lat', 'lon']].astype(float)
    lat0, lon0 = ORIGIN[o.city]
    X = (xy.lon - lon0) * 111320 * np.cos(np.radians(lat0))
    Y = (xy.lat - lat0) * 110540
    strata = pd.DataFrame({'nodes': stratum.value_counts(),
                           'residents': lm.population[cand].groupby(stratum).sum().round(1)})
    strata['residents_pct_of_city'] = (100 * strata.residents / lm.population.sum()).round(2)
    strata.index.name = 'stratum'
    strata.to_csv(os.path.join(out, 'audit_strata.csv'))
    print(strata.to_string())

    picked, per_barri, reason = [], {}, {}
    rng = np.random.default_rng(o.seed)
    for st_name, n in (('severe', o.n_severe), ('moderate', o.n_moderate)):
        k = 0
        for i in rng.permutation(stratum.index[stratum == st_name].to_numpy()):
            if k >= n:
                break
            b = lm.at[i, 'barri']
            if per_barri.get(b, 0) >= o.max_per_barri:
                continue
            if picked and np.min(np.hypot(X.loc[picked].to_numpy() - X[i], Y.loc[picked].to_numpy() - Y[i])) < o.min_dist:
                continue
            picked.append(i); per_barri[b] = per_barri.get(b, 0) + 1; reason[i] = st_name; k += 1

    s = pd.DataFrame(index=pd.Index(picked, name='sw_id'))
    s['stratum'] = [reason[i] for i in picked]
    s['lat'] = sw.loc[picked, 'lat'].astype(float).round(6).values
    s['lon'] = sw.loc[picked, 'lon'].astype(float).round(6).values
    s['district'] = [DISTRICTS[o.city].get(int(d), d) if pd.notna(d) else '' for d in lm.loc[picked, 'district']]
    s['barri'] = lm.loc[picked, 'barri'].astype('Int64').values
    s['residents_on_node'] = lm.loc[picked, 'population'].round(1).values
    s['label_main'] = lm.loc[picked, lab].values          # label in --base
    s['label_no_sidewalk_rule'] = ld.loc[picked, lab].values
    s['worst_services_on_foot'] = worst.loc[picked].values
    s['walk_bundle_min_main'] = bm.loc[picked].replace(np.inf, np.nan).round(1).values
    s['walk_bundle_min_no_rule'] = bd.loc[picked].round(1).values
    s['gap_min'] = gap.loc[picked].round(1).values          # 99 = not all services reachable on foot in 30 min
    s['google_maps'] = [f'https://www.google.com/maps/search/?api=1&query={a},{b}' for a, b in zip(s.lat, s.lon)]
    s['street_view'] = [f'https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={a},{b}' for a, b in zip(s.lat, s.lon)]
    s['openstreetmap'] = [f'https://www.openstreetmap.org/?mlat={a}&mlon={b}#map=19/{a}/{b}' for a, b in zip(s.lat, s.lon)]
    for c in ('audit_sidewalk', 'audit_crossing', 'audit_verdict', 'audit_comment'):
        s[c] = ''
    s = s.reset_index()
    s.insert(0, 'no', np.arange(1, len(s) + 1))
    s.to_csv(os.path.join(out, 'audit_sheet.csv'), index=False, encoding='utf-8-sig')

    fc = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [r.lon, r.lat]},
         'properties': {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                        for k, v in r.items() if k not in ('lat', 'lon')}} for _, r in s.iterrows()]}
    with open(os.path.join(out, 'audit_points.geojson'), 'w', encoding='utf-8') as f:
        json.dump(fc, f)
    pd.set_option('display.width', 200)
    print(s[['no', 'sw_id', 'stratum', 'district', 'label_main', 'gap_min', 'worst_services_on_foot']].to_string(index=False))
    print(f"\n{len(s)} nodes; saved audit_sheet.csv and audit_points.geojson in {out}")


# ============================================================================
#  barriers
# ============================================================================

def barriers(o):
    sh = pd.read_csv(o.sheet, encoding='utf-8-sig')
    N = A.Net(o.cache, o.tag)
    rj = pd.read_pickle(os.path.join(o.cache, 'rj.pkl')).reset_index(drop=True)
    r = pd.read_pickle(os.path.join(o.cache, 'route.pkl'))
    keys = set(rj['id'])
    r = r[r['u'].isin(keys) & r['v'].isin(keys)].reset_index(drop=True)      # same filter as Net
    hw = r['hw'].fillna('').astype(str).values

    def walk_graph(P):
        g = GF()
        S, R, POI = g.block(N.Ns), g.block(N.Nr), g.block(N.Np)
        walk_core(g, N, P, S, R)
        v = P['v_walk']
        if P['sidewalk']:                              # egress exactly as access_model.add_walk_layer
            g.add(S + A.nan_to_neg(N.nw_n), POI + N.nw_p, N.nw_d / v)
            k = N.pj_nowalk
            g.add(R + N.pj_j[k], POI + N.pj_p[k], N.pj_d[k] / v)
        else:
            g.add(R + N.pj_j, POI + N.pj_p, N.pj_d / v)
        return g.forward_csr(), S, R, POI

    Fd, S, R, POI = walk_graph(dict(A.BASE, sidewalk=False))      # drop_sidewalk walker
    Fm, _, _, _ = walk_graph(dict(A.BASE, network='sidewalk_only' if o.base == 'sidewalk_only' else 'pedways'))
    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl')).reset_index(drop=True)
    swi = {v: i for i, v in enumerate(sw['id'].tolist())}
    lat = np.r_[sw.lat.astype(float).values, rj.lat.astype(float).values]
    lon = np.r_[sw.lon.astype(float).values, rj.lon.astype(float).values]
    eidx = {}
    for k, (a_, b_) in enumerate(zip(N.ru, N.rv)):
        if N.r_walk[k]:
            eidx.setdefault((a_, b_), k); eidx.setdefault((b_, a_), k)
    ptype = N.poi['type'].values
    services = A.SERVICES

    rows = []
    for _, row in sh.iterrows():
        o_ = S + swi[int(row.sw_id)]
        dd, pred = dijkstra(Fd, indices=o_, return_predecessors=True, limit=A.LIMIT_S)
        dm = dijkstra(Fm, indices=o_, limit=2 * A.LIMIT_S)
        worst = [x.strip() for x in str(row.worst_services_on_foot).split(',') if x.strip() in services]
        best = None
        for svc in worst:
            cand = np.where(ptype == svc)[0]
            j = cand[np.argmin(dd[POI + cand])] if len(cand) else None
            if j is not None and np.isfinite(dd[POI + j]) and (best is None or dd[POI + j] > best[1]):
                best = (svc, dd[POI + j], j)           # the slowest of the worst services
        out = dict(no=row.no)
        if best is None:
            out.update(barrier_found='no route'); rows.append(out); continue
        svc, tsec, j = best
        path, v = [], POI + j
        while v != o_ and v >= 0:
            path.append(v); v = pred[v]
        path = np.array([o_] + path[::-1][:-1])       # graph nodes from origin to the last street node
        # excess(x) = main time to x - no-rule time to x, on the path points that the main
        # walker can reach (street junctions without sidewalk data are not in its network);
        # the barrier is the stretch between two such points where the excess jumps most
        okp = np.where(np.isfinite(dm[path]))[0]
        exc = dm[path[okp]] - dd[path[okp]]
        jump = np.diff(exc)
        cut = not np.isfinite(dm[POI + j])            # main walker never reaches this facility
        if cut or len(jump) == 0:
            # the main network ends: barrier = first step beyond the last point it reaches
            k = okp[-1]
            nxt = min(k + 1, len(path) - 1)
            while nxt < len(path) - 1 and lat[path[nxt]] == lat[path[k]] and lon[path[nxt]] == lon[path[k]]:
                nxt += 1
            sub = path[k:nxt + 1]
            jump = np.array([np.inf]); i = 0
        else:
            i = int(np.argmax(jump))
            sub = path[okp[i]:okp[i + 1] + 1]           # path nodes of the barrier stretch
        mid = sub[len(sub) // 2] if len(sub) > 2 else sub[0]
        la, lo = (lat[sub[0]] + lat[sub[-1]]) / 2, (lon[sub[0]] + lon[sub[-1]]) / 2
        es = [eidx[(x - R, y - R)] for x, y in zip(sub[:-1], sub[1:])
              if R <= x < R + N.Nr and R <= y < R + N.Nr and (x - R, y - R) in eidx]
        L = float(sum(N.rl[e] for e in es))
        kinds = sorted(set(hw[e] for e in es))
        kind = ', '.join(kinds) if kinds else 'link'
        seg = f"{kind} ({L:.0f} m street)"
        ped_m = float(sum(N.rl[e] for e in es if PED.search(hw[e])))
        # the stretch around the jump: edges of the path with positive jump (> 30 s)
        big = np.where(jump > 30)[0]
        del mid
        out.update(barrier_found='yes', service_routed=svc, minutes_no_rule=round(tsec / 60, 1),
                   minutes_main=round(dm[POI + j] / 60, 1) if np.isfinite(dm[POI + j]) else np.nan,
                   barrier_type='network ends (main walker cannot pass)' if cut else 'detour',
                   barrier_jump_min=round(float(jump[i]) / 60, 1) if np.isfinite(jump[i]) else np.nan,
                   barrier_stretch=seg, barrier_highway=kind, barrier_street_m=round(L, 0),
                   barrier_pedestrian_way_m=round(ped_m, 0),
                   barrier_from_lat=round(float(lat[sub[0]]), 6), barrier_from_lon=round(float(lon[sub[0]]), 6),
                   barrier_to_lat=round(float(lat[sub[-1]]), 6), barrier_to_lon=round(float(lon[sub[-1]]), 6),
                   n_edges_with_jump_over_30s=int(len(big)),
                   barrier_lat=round(float(la), 6), barrier_lon=round(float(lo), 6),
                   barrier_street_view=f'https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={la:.6f},{lo:.6f}',
                   barrier_google_maps=f'https://www.google.com/maps/search/?api=1&query={la:.6f},{lo:.6f}',
                   barrier_osm=f'https://www.openstreetmap.org/?mlat={la:.6f}&mlon={lo:.6f}#map=19/{la:.6f}/{lo:.6f}')
        rows.append(out)
        print(f"  {row.no:>3}: {svc:18s} no-rule {tsec / 60:5.1f} min, {'CUT ' if cut else ''}jump {jump[i] / 60:5.1f} min at {seg}  {la:.6f},{lo:.6f}")
    b = pd.DataFrame(rows)
    res = sh.merge(b, on='no', how='left')
    first = [c for c in res.columns if not c.startswith('audit_')] + [c for c in res.columns if c.startswith('audit_')]
    p = os.path.join(os.path.dirname(os.path.abspath(o.sheet)), 'audit_sheet_barriers.csv')
    res[first].to_csv(p, index=False, encoding='utf-8-sig')
    print(f"\nSaved {p}")



# ============================================================================

def main():
    ap = argparse.ArgumentParser(description='Street View audit of the sidewalk rule.')
    ap.add_argument('cmd', choices=['sample', 'barriers', 'summarise'])
    config.add_city_arg(ap)
    ap.add_argument('--results', default=None, help='sample: Results/access (run --scenarios all)')
    ap.add_argument('--cache', default=None, help='sample / barriers: Data/access_cache')
    ap.add_argument('--sheet', default=None, help='barriers / summarise: the audit sheet (csv)')
    ap.add_argument('--out', default=None, help='default <city folder>/Results/sidewalk_audit')
    ap.add_argument('--base', default='sidewalk_only', choices=['sidewalk_only', 'main'],
                    help='scenario whose sidewalk penalty is audited (default sidewalk_only)')
    ap.add_argument('--tag', default='0809')
    ap.add_argument('--T', type=int, default=15)
    ap.add_argument('--n_severe', type=int, default=25)
    ap.add_argument('--n_moderate', type=int, default=25)
    ap.add_argument('--min_dist', type=float, default=250.0, help='metres between audited nodes')
    ap.add_argument('--max_per_barri', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    o = ap.parse_args()
    if o.cmd == 'sample':
        if not (o.results and o.cache):
            raise SystemExit('sample needs --results and --cache')
        out = o.out or os.path.join(os.path.dirname(os.path.abspath(o.results)), 'sidewalk_audit')
        os.makedirs(out, exist_ok=True)
        return sample(o, out)
    if not o.sheet:
        raise SystemExit(f'{o.cmd} needs --sheet')
    if o.cmd == 'barriers':
        if not o.cache:
            raise SystemExit('barriers needs --cache')
        return barriers(o)
    out = o.out or os.path.dirname(os.path.abspath(o.sheet))
    os.makedirs(out, exist_ok=True)
    summarise(o.sheet, out)


if __name__ == '__main__':
    main()
