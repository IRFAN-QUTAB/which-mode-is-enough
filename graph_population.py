"""
graph_population.py  -  step 4: residents on the sidewalk nodes (dwelling-weighted)
==================================================================================

Puts the population of every census section on the sidewalk nodes inside it.  Only properties
are added to the existing (:SidewalkNode) nodes (batched): population, pop65 (residents aged 65+),
section (= district * 1000 + section), barri (neighbourhood), district.

Weighting (--buildings, default and recommended): dasymetric, by dwellings.
  Every building with at least one dwelling is assigned to the nearest sidewalk node of its own
  census section (building centre); a node's weight is the number of dwellings assigned to it.
  The section's residents (and residents 65+) are split over its nodes in proportion to these
  weights, so nodes in parks, woods, the port or on roads without housing get no residents and
  the section totals are kept exactly.  A section without any dwelling in the building data
  falls back to an even split over its nodes (reported).
    barcelona  Catastro INSPIRE Buildings, municipality 08900 (A.ES.SDGC.BU.08900.zip):
               bu-ext2d:numberOfDwellings of each building (all uses, so mixed-use buildings count)
    paris      IGN BD TOPO 3.5, departement 75 (GeoPackage, layer batiment): nombre_de_logements
Without --buildings: the even split over the nodes of the section used by Rhoads,
Sole-Ribalta & Borge-Holthoefer (2023) (sensitivity).

Inputs (same format for both cities):
  --pop   residents per section (Seccio_Censal, Valor; summed over sex)
            barcelona  2026_pad_mdbas_sexe.csv (Open Data BCN, 1 Jan 2026)
            paris      Data/prepared/paris_pop_sexe.csv   (prepare_paris.py inputs, INSEE 2022)
  --age   residents per section and 5-year age group EDAT_Q (13 = 65-69 ... 20 = 100+);
          suppressed cells '..' are filled with the section residual
            barcelona  2026_pad_mdbas_edat-q.csv;  paris  Data/prepared/paris_pop_edat-q.csv
  -b      section polygons (TIPUS_UA = SEC_CENS, EPSG:25831)
  --buildings  barcelona: the Catastro zip (or the building .gml); paris: the BD TOPO .gpkg
Checks: every section matches the population file and contains at least one sidewalk node;
the total written to Neo4j equals the file total.  --replace overwrites a population that is
already in Neo4j.  The node weights are also saved next to --buildings (node_weights_<city>.csv).

Example:
  python graph_population.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
     --pop ".../2026_pad_mdbas_sexe.csv" --age ".../2026_pad_mdbas_edat-q.csv" ^
     -b ".../0301100100_UNITATS_ADM_POLIGONS.json" --buildings ".../Data/buildings/A.ES.SDGC.BU.08900.zip" --replace
"""

import argparse
import os
import time
import xml.etree.ElementTree as ET
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from scipy.spatial import cKDTree

import config

BATCH = 5000
AGE65_FROM = 13          # EDAT_Q 13 = 65-69 years

Q_SET = """UNWIND $rows AS r
MATCH (w:SidewalkNode {sw_id: r.sw})
SET w.population = r.pop, w.pop65 = r.p65, w.section = r.sec, w.barri = r.barri, w.district = r.dist"""

Q_REMOVE = "MATCH (w:SidewalkNode) REMOVE w.population, w.pop65, w.section, w.barri, w.district"


def load_age65(path, pop):
    """Residents aged 65+ per section; suppressed '..' cells are filled with the
    section residual (total from the population file minus published cells)."""
    a = pd.read_csv(path, dtype={'Valor': str})
    a['v'] = pd.to_numeric(a['Valor'], errors='coerce')          # '..' -> NaN
    a['sup'] = a['v'].isna()
    known = a.groupby('Seccio_Censal')['v'].sum()
    n_sup = a.groupby('Seccio_Censal')['sup'].sum()
    resid = pop.reindex(known.index) - known
    bad = resid[(resid < 0) | ((n_sup == 0) & (resid != 0))]
    if len(bad):
        print(f"  WARNING: {len(bad)} sections where age file and population file disagree "
              f"(e.g. {bad.head(3).to_dict()})")
    fill = (resid.clip(lower=0) / n_sup.where(n_sup > 0)).fillna(0)
    a['v'] = a['v'].fillna(a['Seccio_Censal'].map(fill))
    print(f"Age file: {a['sup'].sum()} suppressed cells ('..'), "
          f"{resid.clip(lower=0).sum():.0f} residents filled in; total {a['v'].sum():.0f}")
    p65 = a[a['EDAT_Q'] >= AGE65_FROM].groupby('Seccio_Censal')['v'].sum()
    return p65.reindex(pop.index).fillna(0)


# ============================================================================
#  BUILDINGS WITH DWELLINGS
# ============================================================================

BU = '{http://inspire.jrc.ec.europa.eu/schemas/bu-ext2d/2.0}'
GML = '{http://www.opengis.net/gml/3.2}'


def read_catastro(path):
    """Catastro INSPIRE Buildings (zip or .gml): building centre (envelope midpoint, EPSG:25831)
    and numberOfDwellings, streamed (the file is several hundred MB)."""
    if path.lower().endswith('.zip'):
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.lower().endswith('.building.gml'))
        src = z.open(name)
    else:
        src = open(path, 'rb')
    rows, n_all = [], 0
    for _, el in ET.iterparse(src, events=('end',)):
        if el.tag != BU + 'Building':
            continue
        n_all += 1
        d = el.find(BU + 'numberOfDwellings')
        lo, hi = el.find(f'.//{GML}lowerCorner'), el.find(f'.//{GML}upperCorner')
        try:
            n = int(d.text) if d is not None and d.text else 0
        except ValueError:
            n = 0
        if n > 0 and lo is not None and hi is not None:
            x0, y0 = map(float, lo.text.split())
            x1, y1 = map(float, hi.text.split())
            rows.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), n))
        el.clear()
    src.close()
    b = pd.DataFrame(rows, columns=['x', 'y', 'dwellings'])
    print(f"  Catastro: {n_all} buildings, {len(b)} with dwellings, {int(b.dwellings.sum())} dwellings")
    return b


def read_bdtopo(path):
    """IGN BD TOPO GeoPackage, layer batiment: building centre (EPSG:25831) and nombre_de_logements."""
    g = gpd.read_file(path, layer='batiment', columns=['nombre_de_logements'],
                      where='nombre_de_logements > 0')
    g = g[g.geometry.notna()]
    pts = g.geometry.representative_point().to_crs(25831)
    b = pd.DataFrame({'x': pts.x.values, 'y': pts.y.values,
                      'dwellings': g['nombre_de_logements'].astype(float).values})
    print(f"  BD TOPO: {len(b)} buildings with dwellings, {int(b.dwellings.sum())} dwellings")
    return b


def read_buildings(path):
    p = path.lower()
    if p.endswith('.gpkg'):
        return read_bdtopo(path)
    if p.endswith('.zip') or p.endswith('.gml'):
        return read_catastro(path)
    raise SystemExit(f"--buildings: unknown format {path} (Catastro .zip/.gml or BD TOPO .gpkg)")


def dwelling_weights(j, sc, b):
    """Weight of every sidewalk node = dwellings of the buildings whose nearest node (same
    section) it is.  j: nodes with x, y, sec; sc: section polygons; b: buildings x, y, dwellings."""
    bg = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b.x, b.y), crs=25831)
    bs = gpd.sjoin(bg, sc[['sec', 'geometry']], how='inner', predicate='within')
    bs = bs[~bs.index.duplicated(keep='first')]
    out = int(len(bg) - len(bs))
    print(f"  buildings outside every census section (not used): {out}")
    w = pd.Series(0.0, index=j.index)
    dist = []
    for sec, nodes in j[j['sec'].notna()].groupby('sec'):
        bb = bs[bs['sec'] == sec]
        if bb.empty:
            continue
        tree = cKDTree(nodes[['x', 'y']].to_numpy())
        d, k = tree.query(bb[['x', 'y']].to_numpy())
        w.loc[nodes.index] += np.bincount(k, weights=bb['dwellings'].to_numpy(), minlength=len(nodes))
        dist.append(d)
    d = np.concatenate(dist) if dist else np.array([np.nan])
    print(f"  building -> nearest sidewalk node of its section: median {np.median(d):.0f} m, "
          f"95th percentile {np.percentile(d, 95):.0f} m")
    return w


class App:
    def __init__(self, uri, user, pwd):
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd), notifications_min_severity="OFF")

    def close(self):
        self.driver.close()

    def run(self, q, **p):
        with self.driver.session() as s:
            return [r.data() for r in s.run(q, **p)]

    def write(self, q, rows, label):
        t0 = time.time()
        for i in range(0, len(rows), BATCH):
            with self.driver.session() as s:
                s.execute_write(lambda tx: tx.run(q, rows=rows[i:i + BATCH]).consume())
        print(f"  {label}: {len(rows)} nodes updated in {(len(rows) + BATCH - 1) // BATCH} batches "
              f"({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description='Census-section population on the sidewalk nodes.')
    config.add_city_arg(ap)
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--pop', required=True, help='residents per section (2026_pad_mdbas_sexe.csv)')
    ap.add_argument('--boundary', '-b', required=True, help='section polygons (0301100100_UNITATS_ADM_POLIGONS.json)')
    ap.add_argument('--age', required=True, help='residents per section and age group (2026_pad_mdbas_edat-q.csv)')
    ap.add_argument('--buildings', default=None,
                    help='Catastro zip (barcelona) or BD TOPO gpkg (paris); without it: even split')
    ap.add_argument('--replace', action='store_true', help='overwrite a population already in Neo4j')
    o = ap.parse_args()
    t_start = time.time()

    # --- population per section ------------------------------------------------------
    p = pd.read_csv(o.pop)
    pop = p.groupby('Seccio_Censal')['Valor'].sum()
    print(f"Population file: date {', '.join(map(str, p['Data_Referencia'].unique()))}, "
          f"{len(pop)} sections, {int(pop.sum())} residents")
    p65 = load_age65(o.age, pop)
    print(f"Residents aged 65+: {p65.sum():.0f} ({100 * p65.sum() / pop.sum():.1f} %)")

    # --- section polygons ------------------------------------------------------------------
    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    sc = adm[adm['TIPUS_UA'] == 'SEC_CENS'].to_crs(25831).copy()
    sc['sec'] = sc['DISTRICTE'].astype(int) * 1000 + sc['SEC_CENS'].astype(int)
    sc['barri'] = sc['BARRI'].astype(int)
    sc['dist'] = sc['DISTRICTE'].astype(int)
    miss_poly = sorted(set(pop.index) - set(sc['sec']))
    miss_pop = sorted(set(sc['sec']) - set(pop.index))
    if miss_poly or miss_pop:
        raise SystemExit(f"Section codes do not match: in file but no polygon {miss_poly[:10]}, "
                         f"polygon but not in file {miss_pop[:10]}")

    # --- buildings (read before Neo4j: slow for Barcelona) -----------------------------------
    b = None
    if o.buildings:
        print(f"Reading buildings: {o.buildings}")
        b = read_buildings(o.buildings)

    # --- sidewalk nodes -----------------------------------------------------------------------
    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    done = app.run("MATCH (w:SidewalkNode) WHERE w.population IS NOT NULL RETURN count(w) AS c")[0]['c']
    if done > 0:
        if not o.replace:
            app.close()
            raise SystemExit(f"{done} SidewalkNodes already have a population. Run again with --replace "
                             "(or remove it: MATCH (w:SidewalkNode) REMOVE w.population, w.pop65, "
                             "w.section, w.barri, w.district)")
        print(f"Removing the population of {done} SidewalkNodes (--replace) ...")
        app.run(Q_REMOVE)
    sw = pd.DataFrame(app.run("MATCH (w:SidewalkNode) RETURN w.sw_id AS sw, w.lat AS lat, w.lon AS lon"))
    if sw.empty:
        app.close()
        raise SystemExit("No SidewalkNode found - run graph_sidewalks.py first.")
    g = gpd.GeoDataFrame(sw, geometry=gpd.points_from_xy(sw.lon, sw.lat), crs=4326).to_crs(25831)
    g['x'], g['y'] = g.geometry.x, g.geometry.y
    j = gpd.sjoin(g, sc[['sec', 'barri', 'dist', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')]          # a point on a shared border: keep one section
    cnt = j.groupby('sec').size()
    empty = sorted(set(sc['sec']) - set(cnt.index))
    if empty:
        app.close()
        raise SystemExit(f"{len(empty)} sections contain no sidewalk node: {empty[:10]}")

    # --- weights and split ----------------------------------------------------------------------
    if b is not None:
        w = dwelling_weights(j, sc, b)
        wsum = w.groupby(j['sec']).sum()
        even = wsum[wsum <= 0].index
        w[j['sec'].isin(even)] = 1.0                     # no dwelling data: even split
        wsum = w.groupby(j['sec']).sum()
        print(f"  sections without dwellings in the building data (even split): {len(even)} "
              f"({pop.reindex(even).sum():.0f} residents)")
        share = w / j['sec'].map(wsum)
        zero = (w == 0) & j['sec'].notna()
        print(f"  sidewalk nodes inside a section without residents (no dwelling nearby): {int(zero.sum())} "
              f"of {int(j['sec'].notna().sum())}")
        method = 'dwellings'
    else:
        share = 1.0 / j['sec'].map(cnt)
        method = 'even split'
    share = share.fillna(0.0)
    j['pop'] = j['sec'].map(pop).fillna(0.0) * share
    j['p65'] = j['sec'].map(p65).fillna(0.0) * share

    inside = j['sec'].notna()
    print(f"Weighting: {method}")
    print(f"Sidewalk nodes: {len(j)}  (inside a section {int(inside.sum())}, "
          f"just outside the municipality {int((~inside).sum())} -> population 0)")
    print(f"Nodes per section: min {cnt.min()}, median {cnt.median():.0f}, max {cnt.max()}")
    print(f"Residents per populated node: median {j.loc[j['pop'] > 0, 'pop'].median():.1f}, "
          f"max {j['pop'].max():.1f}")
    print(f"Residents assigned: {j['pop'].sum():.1f}")
    if o.buildings:
        f = os.path.join(os.path.dirname(os.path.abspath(o.buildings)), f'node_weights_{o.city}.csv')
        pd.DataFrame({'sw_id': j['sw'].astype(int), 'section': j['sec'], 'weight': share.round(6),
                      'population': j['pop'].round(3), 'pop65': j['p65'].round(3)}).to_csv(f, index=False)
        print(f"Node weights saved: {f}")

    # --- write ----------------------------------------------------------------------------------
    print("\nWriting to Neo4j ...")
    rows = []
    for r in j.itertuples():
        if pd.notna(r.sec):
            rows.append(dict(sw=int(r.sw), pop=float(r.pop), p65=float(r.p65), sec=int(r.sec),
                             barri=int(r.barri), dist=int(r.dist)))
        else:
            rows.append(dict(sw=int(r.sw), pop=0.0, p65=0.0, sec=None, barri=None, dist=None))
    app.write(Q_SET, rows, 'SidewalkNode population')

    # --- final check ------------------------------------------------------------------------------
    r = app.run("""MATCH (w:SidewalkNode)
                   RETURN count(w) AS nodes, count(w.population) AS with_pop,
                          sum(w.population) AS total, sum(w.pop65) AS total65,
                          sum(CASE WHEN w.population > 0 THEN 1 ELSE 0 END) AS populated,
                          sum(CASE WHEN w.pop65 > w.population + 1e-9 THEN 1 ELSE 0 END) AS bad65,
                          count(DISTINCT w.section) AS sections,
                          count(DISTINCT w.barri) AS barris, count(DISTINCT w.district) AS districts""")[0]
    app.close()
    print("\n=== Population in Neo4j ===")
    print(f"  SidewalkNodes with population : {r['with_pop']} / {r['nodes']} ({r['populated']} with residents > 0)")
    print(f"  total residents               : {r['total']:.1f}  (file: {int(pop.sum())})")
    print(f"  residents aged 65+            : {r['total65']:.1f}  (file: {p65.sum():.1f}); "
          f"nodes with pop65 > population: {r['bad65']}")
    print(f"  sections / barris / districts : {r['sections']} / {r['barris']} / {r['districts']}")
    if abs(r['total'] - pop.sum()) > 1 or abs(r['total65'] - p65.sum()) > 1 or r['bad65']:
        print("  WARNING: totals in Neo4j differ from the files!")
    print(f"Execution time: {time.time() - t_start:.1f} s")


if __name__ == '__main__':
    main()
