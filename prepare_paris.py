"""
prepare_paris.py  -  step 0 (Paris only): put the Paris data in the format of the scripts
=========================================================================================

All scripts read an administrative-units file with TIPUS_UA = TERME / DISTRICTE / BARRI /
SEC_CENS (EPSG:25831), census-section population files and the sidewalk network in EPSG:25831,
as the Barcelona open data come.  This script writes the Paris data in exactly that format, so
the same scripts run on Paris (same model, same code).  EPSG:25831 (UTM 31N) is valid for Paris
(2.2-2.5 E).

Sub-commands
------------
  inputs   administrative units, population and sidewalk network

Mapping Barcelona -> Paris
  TERME      municipality            -> Paris (union of the 20 arrondissements' IRIS)
  DISTRICTE  10 districts            -> 20 arrondissements (code 01-20)
  BARRI      73 barris               -> 80 quartiers administratifs (code 01-80)
  SEC_CENS   1,068 census sections   -> IRIS (INSEE), numbered 001.. inside each arrondissement
                                        section code = arrondissement * 1000 + number
Population: INSEE census 2022 at IRIS level (P22_POP, P22_POP65P), rounded to whole persons
(INSEE publishes weighted, non-integer counts; rounding changes each IRIS by < 0.5 person and
keeps the age file exactly consistent with the total, as graph_population.py requires).

IRIS without any sidewalk node (woods, cemeteries, very small IRIS) cannot carry population
on the sidewalk graph (graph_population.py stops if a section has no node).  Such IRIS are merged
into the neighbouring IRIS of the same arrondissement with the longest shared border; their
population moves with them.  Every merge is listed in iris_sections.csv and printed.

           Inputs   --iris       IGN CONTOURS-IRIS (GeoPackage/Shapefile/GeoJSON, edition 2025)
                    --pop        INSEE base-ic-evol-struct-pop-2022 (CSV or the downloaded .zip)
                    --sidewalk   Rhoads et al. sidewalk network for Paris (data/paris, EPSG:2154)
                    --quartiers  (optional) Paris open data "quartier_paris" (GeoJSON/SHP); if not
                                 given, the quartier number is read from the IRIS code (digits 6-7)
           Outputs (--out, e.g. <Paris folder>/Data/prepared)
                    PARIS_UNITATS_ADM.geojson   administrative units (EPSG:25831)
                    paris_pop_sexe.csv          population per section (SEXE = 0)
                    paris_pop_edat-q.csv        population per section and age group
                                                (EDAT_Q 0 = under 65, 13 = 65+)
                    iris_sections.csv           IRIS -> section code, names, population, merges
                    sidewalk_25831/             sidewalk network in EPSG:25831

  gtfs     cut the Ile-de-France Mobilites GTFS to the study area

The IDFM GTFS covers the whole region (all buses of Île-de-France).  Reading it whole in
graph_transit.py would need a lot of memory, so this script keeps only the trips that stop at
least once inside the study area (Paris + --buffer_m, plus --margin_m).  Kept trips are kept
WHOLE (all their stops, also outside the area), so every segment inside the study area is
exactly the same as in the full feed: the transit model is unchanged.

Also printed: the calendar range of the feed and the number of trips running on --date, to
check the analysis day (a normal Thursday outside school holidays; zone C Toussaint 2026 is
17 Oct - 2 Nov, Christmas 19 Dec - 4 Jan, 11 Nov is a public holiday).

           Input    --src   IDFM-gtfs.zip (or its unzipped folder)
           Output   <gtfs>/IDFM_area/ (the feed folder named in config.py)

Examples
  python prepare_paris.py inputs --iris ".../Paris/Data/iris/CONTOURS-IRIS.gpkg" ^
     --pop ".../Paris/Data/population/base-ic-evol-struct-pop-2022_csv.zip" ^
     --sidewalk ".../Data/sidewalk/data/paris" --quartiers ".../Paris/Data/admin/quartier_paris.geojson" ^
     --out ".../Paris/Data/prepared"
  python prepare_paris.py gtfs --src ".../Paris/Data/gtfs/IDFM-gtfs.zip" --gtfs ".../Paris/Data/gtfs" ^
     -b ".../Paris/Data/prepared/PARIS_UNITATS_ADM.geojson"
"""

import argparse
import datetime as dt
import io
import os
import shutil
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

import config

PARIS_COMS = [f'751{a:02d}' for a in range(1, 21)]


ARR_NAME = {1: '1er'} | {a: f'{a}e' for a in range(2, 21)}


def read_table(path):
    """INSEE CSV (';' or ',' separated), plain or inside a .zip; all columns as text."""
    if path.lower().endswith('.zip'):
        z = zipfile.ZipFile(path)
        names = [n for n in z.namelist() if n.lower().endswith('.csv')]
        if not names:
            raise SystemExit(f"No CSV inside {path}: {z.namelist()}")
        raw = z.read(max(names, key=lambda n: z.getinfo(n).file_size))
    else:
        raw = open(path, 'rb').read()
    head = raw[:4000].decode('utf-8', errors='replace').splitlines()[0]
    sep = ';' if head.count(';') > head.count(',') else ','
    for enc in ('utf-8-sig', 'latin-1'):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=sep, dtype=str, encoding=enc, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Cannot read {path}")


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False).str.strip(), errors='coerce')


def find_col(df, candidates, what):
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    raise SystemExit(f"Column for {what} not found. Tried {candidates}; columns are: {list(df.columns)}")


def read_iris(path):
    g = gpd.read_file(path)
    if g.crs is None:
        raise SystemExit(f"{path} has no CRS")
    code = find_col(g, ['code_iris', 'CODE_IRIS', 'iris_code', 'DCOMIRIS', 'CODEIRIS'], 'IRIS code')
    name = None
    for c in ['nom_iris', 'NOM_IRIS', 'libiris', 'LIBIRIS']:
        if c.lower() in {x.lower() for x in g.columns}:
            name = find_col(g, [c], 'IRIS name')
            break
    g = gpd.GeoDataFrame({'iris': g[code].astype(str).str.strip(),
                          'iris_name': (g[name] if name else g[code]).astype(str)},
                         geometry=g.geometry.values, crs=g.crs)      # (the IGN file also has a 4-digit 'iris' column)
    g = g[g['iris'].str[:5].isin(PARIS_COMS)].to_crs(25831)
    g['geometry'] = g.geometry.buffer(0)
    g = g.dissolve(by='iris', aggfunc='first').reset_index()          # one row per IRIS
    return g[['iris', 'iris_name', 'geometry']]


def read_sidewalk_nodes(folder):
    """Sidewalk nodes that have at least one edge (same rule as walk_layer.py), EPSG:2154."""
    t = os.path.join(folder, 'text')
    md = pd.read_csv(os.path.join(t, 'node_metadata.txt'), sep=';', header=None, dtype=str)
    md['sw_id'] = np.arange(1, len(md) + 1)
    el = pd.read_csv(os.path.join(t, 'edgelist_length.txt'), sep=r'\s+', header=None, names=['a', 'b', 'len'])
    el = el[el.a != el.b]
    used = np.unique(np.r_[el.a.values, el.b.values])
    return md, used


def convert_sidewalk(src, dst):
    """node_metadata x;y from EPSG:2154 to EPSG:25831; other columns and files unchanged."""
    md, _ = read_sidewalk_nodes(src)
    x = md[0].astype(float).values
    y = md[1].astype(float).values
    p = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=2154).to_crs(25831)
    out = md.drop(columns='sw_id').copy()
    out[0] = [repr(float(v)) for v in p.x.values]
    out[1] = [repr(float(v)) for v in p.y.values]
    os.makedirs(os.path.join(dst, 'text'), exist_ok=True)
    out.to_csv(os.path.join(dst, 'text', 'node_metadata.txt'), sep=';', header=False, index=False)
    for f in ['edgelist_length.txt', 'edgelist_width.txt']:
        s = os.path.join(src, 'text', f)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(dst, 'text', f))
    shp = os.path.join(src, 'shp', 'edges', 'edges.shp')
    if os.path.exists(shp):
        e = gpd.read_file(shp).to_crs(25831)
        os.makedirs(os.path.join(dst, 'shp', 'edges'), exist_ok=True)
        e.to_file(os.path.join(dst, 'shp', 'edges', 'edges.shp'))
    # check: a round trip of the first node
    back = gpd.GeoSeries(gpd.points_from_xy(p.x.values[:1], p.y.values[:1]), crs=25831).to_crs(2154)
    err = float(np.hypot(back.x.values[0] - x[0], back.y.values[0] - y[0]))
    print(f"  sidewalk nodes converted: {len(out)} (round-trip error {err:.4f} m) -> {dst}")
    return p


def merge_iris_without_nodes(ir, node_pts):
    """Merge IRIS that contain no sidewalk node into the neighbour (same arrondissement) with the
    longest shared border.  Returns the IRIS table with column 'target' (IRIS that carries it)."""
    ir = ir.copy()
    pts = gpd.GeoDataFrame(geometry=node_pts, crs=25831)
    inner = ir[['iris', 'geometry']].copy()
    inner['geometry'] = inner.geometry.buffer(-0.05)    # a node must be clearly inside (not on the border)
    j = gpd.sjoin(pts, inner, how='inner', predicate='within')
    has = set(j['iris'])
    ir['target'] = ir['iris']
    lonely = [i for i in ir['iris'] if i not in has]
    geo = ir.set_index('iris').geometry
    for i in lonely:
        arr = i[:5]
        cand = ir[(ir.iris.str[:5] == arr) & (ir.iris.isin(has))]
        same_q = cand[cand.iris.str[5:7] == i[5:7]]           # prefer an IRIS of the same quartier
        if not same_q.empty:
            cand = same_q
        if cand.empty:
            raise SystemExit(f"IRIS {i} has no sidewalk node and no neighbour with nodes in {arr}")
        g = geo[i]
        shared = cand.geometry.boundary.intersection(g.boundary).length.values
        if shared.max() <= 0:                       # not touching: take the nearest
            k = int(np.argmin(cand.geometry.distance(g).values))
        else:
            k = int(np.argmax(shared))
        ir.loc[ir.iris == i, 'target'] = cand.iris.iloc[k]
    return ir, lonely



def inputs(o):
    out = o.out
    os.makedirs(out, exist_ok=True)

    # --- 1. sidewalk network ---------------------------------------------------------------
    print("1. Sidewalk network -> EPSG:25831")
    md, used = read_sidewalk_nodes(o.sidewalk)
    pts_all = convert_sidewalk(o.sidewalk, os.path.join(out, 'sidewalk_25831'))
    node_pts = pts_all[np.isin(md['sw_id'].values, used)]
    print(f"  nodes with edges (imported by graph_sidewalks.py): {len(node_pts)}")

    # --- 2. IRIS + population ----------------------------------------------------------------
    print("2. IRIS and population")
    ir = read_iris(o.iris)
    print(f"  Paris IRIS polygons: {len(ir)}")
    p = read_table(o.pop)
    c_iris = find_col(p, ['IRIS'], 'IRIS code')
    c_pop = [c for c in p.columns if c.upper().startswith('P') and c.upper().endswith('_POP') and len(c) <= 7]
    c_65 = [c for c in p.columns if c.upper().endswith('_POP65P')]
    if len(c_pop) != 1 or len(c_65) != 1:
        raise SystemExit(f"Population columns not found (Pxx_POP, Pxx_POP65P): {c_pop}, {c_65}")
    c_pop, c_65 = c_pop[0], c_65[0]
    year = '20' + c_pop[1:3]
    p = p[p[c_iris].str[:5].isin(PARIS_COMS)].copy()
    p['pop'] = num(p[c_pop])
    p['p65'] = num(p[c_65])
    print(f"  INSEE {year}: {len(p)} Paris IRIS, {p['pop'].sum():.0f} residents, "
          f"65+ {p['p65'].sum():.0f} ({100 * p['p65'].sum() / p['pop'].sum():.1f} %)")
    miss_poly = sorted(set(p[c_iris]) - set(ir.iris))
    miss_pop = sorted(set(ir.iris) - set(p[c_iris]))
    if miss_poly:
        raise SystemExit(f"{len(miss_poly)} IRIS in the population file have no polygon (IRIS edition "
                         f"mismatch?): {miss_poly[:10]}")
    if miss_pop:
        print(f"  NOTE: {len(miss_pop)} IRIS polygons not in the population file -> population 0: {miss_pop[:10]}")
    ir = ir.merge(p[[c_iris, 'pop', 'p65']].rename(columns={c_iris: 'iris'}), on='iris', how='left')
    ir[['pop', 'p65']] = ir[['pop', 'p65']].fillna(0.0)

    # --- 3. merge IRIS without sidewalk nodes ----------------------------------------------------
    ir, lonely = merge_iris_without_nodes(ir, node_pts.values)
    if lonely:
        print(f"  IRIS without a sidewalk node merged into a neighbour: {len(lonely)}")
        for i in lonely:
            r = ir[ir.iris == i].iloc[0]
            print(f"    {i} {r.iris_name[:40]:40s} pop {r['pop']:8.1f} -> {r.target}")
    sec = ir.groupby('target').agg(pop=('pop', 'sum'), p65=('p65', 'sum')).reset_index()
    geom = ir.dissolve(by='target').geometry
    sec['geometry'] = sec['target'].map(geom)
    sec = gpd.GeoDataFrame(sec, geometry='geometry', crs=25831)
    sec['arr'] = sec['target'].str[3:5].astype(int)
    sec = sec.sort_values('target').reset_index(drop=True)
    sec['num'] = sec.groupby('arr').cumcount() + 1
    sec['sec'] = sec['arr'] * 1000 + sec['num']
    sec['name'] = sec['target'].map(ir.set_index('iris')['iris_name'])

    # whole persons, 65+ never above the total
    sec['pop_i'] = np.round(sec['pop']).astype(int)
    sec['p65_i'] = np.minimum(np.round(sec['p65']).astype(int), sec['pop_i'])
    print(f"  sections: {len(sec)}; residents {sec.pop_i.sum()} (INSEE {sec['pop'].sum():.1f}); "
          f"65+ {sec.p65_i.sum()} (INSEE {sec['p65'].sum():.1f})")

    # --- 4. quartiers ---------------------------------------------------------------------------------
    if o.quartiers:
        q = gpd.read_file(o.quartiers)
        q = (q.set_crs(4326) if q.crs is None else q).to_crs(25831)
        qc = find_col(q, ['c_qu', 'C_QU', 'c_quinsee', 'C_QUINSEE'], 'quartier code')
        qn = find_col(q, ['l_qu', 'L_QU', 'nom', 'name'], 'quartier name')
        q['qcode'] = num(q[qc]).astype(int)
        if q['qcode'].min() < 1 or q['qcode'].max() > 80:
            raise SystemExit(f"Quartier codes in '{qc}' are not 1-80; use the column c_qu of quartier_paris.")
        inter = gpd.overlay(sec[['sec', 'geometry']], q[['qcode', qn, 'geometry']], how='intersection',
                            keep_geom_type=True)
        inter['a'] = inter.area
        best = inter.sort_values('a').drop_duplicates('sec', keep='last').set_index('sec')
        sec['barri'] = sec['sec'].map(best['qcode'])
        qname = q.drop_duplicates('qcode').set_index('qcode')[qn]
        if sec['barri'].isna().any():
            raise SystemExit(f"{int(sec['barri'].isna().sum())} sections outside every quartier polygon")
        sec['barri'] = sec['barri'].astype(int)
        qpoly = q.dissolve(by='qcode').reset_index()
        qpoly['name'] = qpoly['qcode'].map(qname)
        source_q = 'quartier file'
    else:
        sec['barri'] = sec['target'].str[5:7].astype(int)
        qpoly = sec.dissolve(by='barri').reset_index()[['barri', 'geometry']].rename(columns={'barri': 'qcode'})
        qpoly['name'] = 'Quartier ' + qpoly['qcode'].astype(str).str.zfill(2)
        source_q = 'IRIS code digits 6-7'
    chk = sec.groupby('barri')['arr'].nunique()
    per_arr = sec.groupby('arr')['barri'].nunique()
    print(f"  quartiers ({source_q}): {sec['barri'].nunique()} "
          f"(expected 80); per arrondissement {per_arr.min()}-{per_arr.max()} (expected 4)")
    if (chk > 1).any() or sec['barri'].nunique() != 80 or (per_arr != 4).any():
        print("  WARNING: quartier assignment is not the expected 80 x 4 structure - check the input.")

    # --- 5. administrative units file (Barcelona format) ----------------------------------------------
    city = sec.geometry.union_all() if hasattr(sec.geometry, 'union_all') else sec.geometry.unary_union
    arr_poly = sec.dissolve(by='arr').reset_index()
    rows = [dict(TIPUS_UA='TERME', TERME='75056', DISTRICTE='-', BARRI='-', SEC_CENS='-',
                 CODI_UA='75056', NOM='Paris', IRIS='-', geometry=city)]
    for r in arr_poly.itertuples():
        rows.append(dict(TIPUS_UA='DISTRICTE', TERME='75056', DISTRICTE=f'{r.arr:02d}', BARRI='-', SEC_CENS='-',
                         CODI_UA=f'{r.arr:02d}', NOM=ARR_NAME[r.arr], IRIS='-', geometry=r.geometry))
    q_arr = sec.groupby('barri')['arr'].agg(lambda s: s.mode().iat[0])
    for r in qpoly.itertuples():
        if r.qcode in q_arr.index:
            rows.append(dict(TIPUS_UA='BARRI', TERME='75056', DISTRICTE=f'{int(q_arr[r.qcode]):02d}',
                             BARRI=f'{int(r.qcode):02d}', SEC_CENS='-', CODI_UA=f'{int(r.qcode):02d}',
                             NOM=str(r.name), IRIS='-', geometry=r.geometry))
    for r in sec.itertuples():
        rows.append(dict(TIPUS_UA='SEC_CENS', TERME='75056', DISTRICTE=f'{r.arr:02d}', BARRI=f'{r.barri:02d}',
                         SEC_CENS=f'{r.num:03d}', CODI_UA='', NOM='', IRIS=r.target, geometry=r.geometry))
    adm = gpd.GeoDataFrame(rows, geometry='geometry', crs=25831)
    f_adm = os.path.join(out, 'PARIS_UNITATS_ADM.geojson')
    if os.path.exists(f_adm):
        os.replace(f_adm, f_adm + '.old')
    adm.to_file(f_adm, driver='GeoJSON')
    print(f"  {f_adm}: TERME 1, DISTRICTE {len(arr_poly)}, BARRI {int((adm.TIPUS_UA == 'BARRI').sum())}, "
          f"SEC_CENS {len(sec)}; city area {city.area / 1e6:.1f} km2")

    # --- 6. population files (Barcelona format) -----------------------------------------------------------
    qn_map = qpoly.set_index('qcode')['name']
    base = pd.DataFrame({'Data_Referencia': f'{year}-01-01', 'Codi_Districte': sec['arr'],
                         'Nom_Districte': sec['arr'].map(ARR_NAME), 'Codi_Barri': sec['barri'],
                         'Nom_Barri': sec['barri'].map(qn_map), 'AEB': 0, 'Seccio_Censal': sec['sec']})
    sx = base.assign(Valor=sec['pop_i'], SEXE=0)
    sx.to_csv(os.path.join(out, 'paris_pop_sexe.csv'), index=False)
    ag = pd.concat([base.assign(Valor=sec['pop_i'] - sec['p65_i'], EDAT_Q=0),
                    base.assign(Valor=sec['p65_i'], EDAT_Q=13)]).sort_values(['Seccio_Censal', 'EDAT_Q'])
    ag.to_csv(os.path.join(out, 'paris_pop_edat-q.csv'), index=False)

    # --- 7. IRIS -> section table ------------------------------------------------------------------------
    t = ir[['iris', 'iris_name', 'target', 'pop', 'p65']].merge(
        sec[['target', 'sec', 'arr', 'barri']], on='target', how='left')
    t['merged_into'] = np.where(t['iris'] != t['target'], t['target'], '')
    t.drop(columns='target').to_csv(os.path.join(out, 'iris_sections.csv'), index=False)

    # --- checks -------------------------------------------------------------------------------------------
    a2 = pd.read_csv(os.path.join(out, 'paris_pop_edat-q.csv'))
    s2 = pd.read_csv(os.path.join(out, 'paris_pop_sexe.csv'))
    ok = (a2.groupby('Seccio_Censal').Valor.sum().sort_index().values ==
          s2.groupby('Seccio_Censal').Valor.sum().sort_index().values).all()
    print(f"  population files written; age file total = population file total in every section: {ok}")
    print(f"\nDone. Outputs in {out}")


# ============================================================================
#  gtfs
# ============================================================================

KEEP = ['agency.txt', 'routes.txt', 'trips.txt', 'stop_times.txt', 'stops.txt', 'calendar.txt',
        'calendar_dates.txt', 'transfers.txt', 'frequencies.txt', 'feed_info.txt']


class Src:
    """Read files from a GTFS zip or folder."""
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path) if path.lower().endswith('.zip') else None
        self.path = path
        names = self.zip.namelist() if self.zip else os.listdir(path)
        self.names = {os.path.basename(n): n for n in names if n.endswith('.txt')}

    def has(self, name):
        return name in self.names

    def open(self, name):
        return self.zip.open(self.names[name]) if self.zip else open(os.path.join(self.path, name), 'rb')

    def read(self, name, **kw):
        with self.open(name) as f:
            d = pd.read_csv(f, dtype=str, keep_default_na=False, **kw)
        d.columns = [c.strip().lstrip('﻿') for c in d.columns]
        return d



def gtfs(o):
    config.check_date(o.date)
    out = os.path.join(o.gtfs, 'IDFM_area')
    os.makedirs(out, exist_ok=True)
    src = Src(o.src)
    missing = [n for n in ['routes.txt', 'trips.txt', 'stop_times.txt', 'stops.txt'] if not src.has(n)]
    if missing:
        raise SystemExit(f"Not a complete GTFS: missing {missing}")

    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    city = adm[adm['TIPUS_UA'] == 'TERME'].to_crs(25831).geometry.iloc[0]
    zone = city.buffer(o.buffer_m + o.margin_m)

    # --- stops inside the zone (+ their parent stations) --------------------------------------
    stops = src.read('stops.txt')
    lat = pd.to_numeric(stops.stop_lat, errors='coerce')
    lon = pd.to_numeric(stops.stop_lon, errors='coerce')
    ok = lat.notna() & lon.notna()
    pts = gpd.GeoSeries(gpd.points_from_xy(lon[ok], lat[ok]), crs=4326).to_crs(25831)
    inside = set(stops.loc[ok, 'stop_id'][pts.within(zone).values])
    print(f"stops: {len(stops)} in the feed, {len(inside)} inside the study area + {o.margin_m:.0f} m")

    # --- pass 1: trips with at least one stop inside ----------------------------------------------
    trips_in = set()
    for ch in pd.read_csv(src.open('stop_times.txt'), dtype=str, usecols=lambda c: c.strip().lstrip('﻿') in
                          ('trip_id', 'stop_id'), chunksize=2_000_000, keep_default_na=False):
        ch.columns = [c.strip().lstrip('﻿') for c in ch.columns]
        trips_in |= set(ch.loc[ch.stop_id.isin(inside), 'trip_id'])
    trips = src.read('trips.txt')
    trips = trips[trips.trip_id.isin(trips_in)]
    print(f"trips stopping in the area: {len(trips)}")

    # --- pass 2: their stop_times ---------------------------------------------------------------------
    used_stops = set()
    f_st = os.path.join(out, 'stop_times.txt')
    first = True
    n_rows = 0
    with src.open('stop_times.txt') as f:
        for ch in pd.read_csv(f, dtype=str, chunksize=2_000_000, keep_default_na=False):
            ch.columns = [c.strip().lstrip('﻿') for c in ch.columns]
            ch = ch[ch.trip_id.isin(trips_in)]
            used_stops |= set(ch.stop_id)
            ch.to_csv(f_st, mode='w' if first else 'a', header=first, index=False)
            first = False
            n_rows += len(ch)
    print(f"stop_times kept: {n_rows}")

    # --- other tables ---------------------------------------------------------------------------------
    trips.drop(columns=['shape_id'], errors='ignore').to_csv(os.path.join(out, 'trips.txt'), index=False)   # shapes.txt not copied
    routes = src.read('routes.txt')
    routes = routes[routes.route_id.isin(set(trips.route_id))]
    routes.to_csv(os.path.join(out, 'routes.txt'), index=False)
    if src.has('agency.txt'):
        ag = src.read('agency.txt')
        if 'agency_id' in routes.columns and 'agency_id' in ag.columns:
            ag = ag[ag.agency_id.isin(set(routes.agency_id))]
        ag.to_csv(os.path.join(out, 'agency.txt'), index=False)
    else:
        print("WARNING: no agency.txt in the feed (needed by R5 for the r5py check only)")
    keep_st = set(used_stops)
    if 'parent_station' in stops.columns:
        keep_st |= set(stops.loc[stops.stop_id.isin(used_stops), 'parent_station']) - {''}
    stops[stops.stop_id.isin(keep_st)].to_csv(os.path.join(out, 'stops.txt'), index=False)
    svc = set(trips.service_id)
    for name in ['calendar.txt', 'calendar_dates.txt']:
        if src.has(name):
            d = src.read(name)
            d[d.service_id.isin(svc)].to_csv(os.path.join(out, name), index=False)
    if src.has('frequencies.txt'):
        d = src.read('frequencies.txt')
        d[d.trip_id.isin(trips_in)].to_csv(os.path.join(out, 'frequencies.txt'), index=False)
    if src.has('transfers.txt'):
        d = src.read('transfers.txt')
        if {'from_stop_id', 'to_stop_id'} <= set(d.columns):
            d = d[d.from_stop_id.isin(keep_st) & d.to_stop_id.isin(keep_st)]
            for c in ['from_trip_id', 'to_trip_id']:
                if c in d.columns:
                    d = d[(d[c] == '') | d[c].isin(trips_in)]
            d.to_csv(os.path.join(out, 'transfers.txt'), index=False)
    if src.has('feed_info.txt'):
        src.read('feed_info.txt').to_csv(os.path.join(out, 'feed_info.txt'), index=False)

    # --- check the analysis day --------------------------------------------------------------------------
    import graph_transit
    sv = graph_transit.active_services(out, o.date)
    n_day = int(trips.service_id.isin(sv).sum())
    rng = []
    if src.has('calendar.txt'):
        c = src.read('calendar.txt')
        if len(c):
            rng += [c.start_date.min(), c.end_date.max()]
    if src.has('calendar_dates.txt'):
        c = src.read('calendar_dates.txt')
        if len(c):
            rng += [c.date.min(), c.date.max()]
    print(f"\nFeed calendar range: {min(rng) if rng else '?'} - {max(rng) if rng else '?'}")
    print(f"Trips in the area running on {o.date} "
          f"({dt.datetime.strptime(o.date, '%Y%m%d'):%A %d %B %Y}): {n_day}")
    if n_day == 0:
        raise SystemExit("No trip runs on --date: choose a day inside the feed calendar.")
    print(f"Written: {out}")



# ============================================================================

def main():
    ap = argparse.ArgumentParser(description='Paris data in the format of the scripts.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('inputs', help='administrative units, population, sidewalk network')
    i.add_argument('--iris', required=True, help='IGN CONTOURS-IRIS (gpkg/shp/geojson)')
    i.add_argument('--pop', required=True, help='INSEE base-ic-evol-struct-pop-2022 (csv or zip)')
    i.add_argument('--sidewalk', required=True, help='sidewalk network of Rhoads et al., data/paris')
    i.add_argument('--quartiers', default=None, help='(optional) quartier_paris geojson/shp')
    i.add_argument('--out', required=True, help='output folder, e.g. <Paris folder>/Data/prepared')
    g = sub.add_parser('gtfs', help='cut the IDFM GTFS to the study area')
    g.add_argument('--src', required=True, help='IDFM-gtfs.zip (or unzipped folder)')
    g.add_argument('--gtfs', required=True, help='Data/gtfs (IDFM_area is written here)')
    g.add_argument('--boundary', '-b', required=True, help='PARIS_UNITATS_ADM.geojson')
    g.add_argument('--buffer_m', type=float, default=4000)
    g.add_argument('--margin_m', type=float, default=1000, help='extra margin around the study area')
    g.add_argument('--date', default=config.get('paris')['date'], help='analysis day YYYYMMDD (a Thursday)')
    o = ap.parse_args()
    return inputs(o) if o.cmd == 'inputs' else gtfs(o)


if __name__ == '__main__':
    main()
