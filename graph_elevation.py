"""
graph_elevation.py  -  step 5: terrain height on every graph node
=================================================================

Adds `elev` (metres above sea level) to every SidewalkNode and RoadJunction, so that the access
model can compute edge slopes (slope-dependent walking: Tobler; cycling: Parkin & Rotheram 2010).
Nothing else is changed.  Heights are downloaded automatically (no manual download):

  barcelona  ICGC terrain model MET 5 x 5 m, official WCS service
             https://geoserveis.icgc.cat/icc_mdt/wcs/service (coverage icc:met, EPSG:25831),
             in 875 m tiles (175 x 175 px, the service limit); height = the 5 m cell of the node
  paris      IGN RGE ALTI through the Geoplateforme altimetry service
             https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json
             (resource ign_rge_alti_wld; max 5,000 points per request, 5 requests per second)
Everything downloaded is kept in --out (tiles / elev_points.csv), so a re-run only asks for the
missing parts; failed requests are retried every 10 s.  Nodes without data (sea) get no elev.

Example:
  python graph_elevation.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> --out ".../Data/elevation"
"""

import argparse
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from neo4j import GraphDatabase

import config

# ============================================================================
#  BARCELONA: ICGC WCS TILES
# ============================================================================

WCS = "https://geoserveis.icgc.cat/icc_mdt/wcs/service"


FORMATS = ['AAIGrid', 'ArcGrid', 'image/x-aaigrid', 'text/plain']


RES = 5.0


TILE_PX = 175


BATCH = 10000


def parse_ascii_grid(raw):
    """ESRI ASCII grid -> (array, xll_corner, yll_corner, cellsize, nodata)."""
    if raw[:2] == b'PK':                                   # zipped answer
        z = zipfile.ZipFile(io.BytesIO(raw))
        name = [n for n in z.namelist() if n.lower().endswith(('.asc', '.txt', '.grd'))][0]
        raw = z.read(name)
    txt = raw.decode('latin-1')
    lines = txt.splitlines()
    head, i = {}, 0
    while i < len(lines) and lines[i].strip() and lines[i].split()[0].lower() in (
            'ncols', 'nrows', 'xllcorner', 'yllcorner', 'xllcenter', 'yllcenter',
            'cellsize', 'nodata_value', 'dx', 'dy'):
        k, v = lines[i].split()[:2]
        head[k.lower()] = float(v)
        i += 1
    if 'ncols' not in head:
        raise ValueError('not an ASCII grid: ' + txt[:200].replace('\n', ' '))
    nc, nr = int(head['ncols']), int(head['nrows'])
    cs = head.get('cellsize', head.get('dx'))
    xll = head['xllcorner'] if 'xllcorner' in head else head['xllcenter'] - cs / 2
    yll = head['yllcorner'] if 'yllcorner' in head else head['yllcenter'] - cs / 2
    arr = np.array(' '.join(lines[i:]).split(), dtype=float)[:nr * nc].reshape(nr, nc)
    return arr, xll, yll, cs, head.get('nodata_value', -9999.0)


class TileFetcher:
    def __init__(self, out):
        self.out = out
        self.fmt = None                     # the FORMAT the server accepts (found on first tile)
        os.makedirs(out, exist_ok=True)

    def path(self, ix, iy):
        return os.path.join(self.out, f'met5_{ix}_{iy}.asc')

    def get(self, ix, iy, x0, y0):
        p = self.path(ix, iy)
        if os.path.exists(p) and os.path.getsize(p) > 100:
            return p
        x1, y1 = x0 + TILE_PX * RES, y0 + TILE_PX * RES
        attempt = 0
        while True:
            attempt += 1
            for f in ([self.fmt] if self.fmt else FORMATS):
                params = dict(SERVICE='WCS', VERSION='1.0.0', REQUEST='GetCoverage', COVERAGE='icc:met',
                              CRS='EPSG:25831', RESPONSE_CRS='EPSG:25831',
                              BBOX=f'{x0},{y0},{x1},{y1}', WIDTH=TILE_PX, HEIGHT=TILE_PX, FORMAT=f)
                try:
                    r = requests.get(WCS, params=params, timeout=60)
                    r.raise_for_status()
                    parse_ascii_grid(r.content)            # validates the answer
                    if self.fmt is None:
                        self.fmt = f
                        print(f"  server accepts FORMAT={f}")
                    with open(p, 'wb') as fh:
                        fh.write(r.content)
                    return p
                except Exception as e:
                    last = f"{type(e).__name__}: {str(e)[:150]}"
            if self.fmt is None and attempt >= 3:
                raise SystemExit("The ICGC WCS did not return an ASCII grid with any of the formats "
                                 f"{FORMATS}. Last answer: {last}")
            print(f"  tile {ix},{iy} try {attempt} failed ({last}); retry in 10 s")
            time.sleep(10)



# ============================================================================
#  PARIS: IGN ALTIMETRY SERVICE
# ============================================================================

API = "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json"


RESOURCE = "ign_rge_alti_wld"


CHUNK = 5000


NODATA = -99999


MODE = {'post': True}


def _get(lon, lat, session):
    z = []
    for i in range(0, len(lon), 200):                       # GET: 200 points per URL
        p = dict(lon='|'.join(f'{v:.7f}' for v in lon[i:i + 200]), lat='|'.join(f'{v:.7f}' for v in lat[i:i + 200]),
                 resource=RESOURCE, delimiter='|', indent='false', measures='false', zonly='true')
        g = session.get(API, params=p, timeout=120)
        g.raise_for_status()
        z += g.json()['elevations']
        time.sleep(0.25)                                    # max 5 requests per second
    return z


def ask(lon, lat, session):
    """Heights for up to 5,000 points: one POST (documented: same parameters as GET, JSON body);
    if the service refuses the POST, all further requests use GET with 200 points each."""
    attempt = 0
    while True:
        attempt += 1
        try:
            z = None
            if MODE['post']:
                body = dict(lon='|'.join(f'{v:.7f}' for v in lon), lat='|'.join(f'{v:.7f}' for v in lat),
                            resource=RESOURCE, delimiter='|', indent='false', measures='false', zonly='true')
                try:
                    r = session.post(API, json=body, timeout=120)
                    if r.status_code == 200:
                        z = r.json()['elevations']
                        if len(z) != len(lon):
                            z = None
                except Exception:
                    z = None
                if z is None:
                    MODE['post'] = False
                    print("  POST not accepted - using GET (200 points per request)")
            if z is None:
                z = _get(lon, lat, session)
            if len(z) != len(lon):
                raise ValueError(f"{len(z)} heights for {len(lon)} points")
            z = [v['z'] if isinstance(v, dict) else v for v in z]
            return np.array(z, dtype=float)
        except Exception as e:
            print(f"  request failed (try {attempt}: {type(e).__name__}: {str(e)[:120]}); retry in 10 s")
            time.sleep(10)



# ============================================================================
#  NEO4J
# ============================================================================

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


Q_SW = "UNWIND $rows AS r MATCH (n:SidewalkNode {sw_id: r.id}) SET n.elev = r.z"


Q_RJ = "UNWIND $rows AS r MATCH (n:RoadJunction {osmnode_id: r.id}) SET n.elev = r.z"



def heights_icgc(nodes, o, t_start):
    g = gpd.GeoSeries(gpd.points_from_xy(nodes.lon.astype(float), nodes.lat.astype(float)), crs=4326).to_crs(25831)
    nodes['x'], nodes['y'] = g.x.values, g.y.values
    size = TILE_PX * RES
    x0 = np.floor(nodes.x.min() / size) * size
    y0 = np.floor(nodes.y.min() / size) * size
    nodes['ix'] = ((nodes.x - x0) // size).astype(int)
    nodes['iy'] = ((nodes.y - y0) // size).astype(int)
    tiles = nodes[['ix', 'iy']].drop_duplicates().values.tolist()
    print(f"Downloading {len(tiles)} tiles of {size:.0f} m x {size:.0f} m from ICGC (saved tiles are reused) ...")
    f = TileFetcher(o.out)
    f.get(tiles[0][0], tiles[0][1], x0 + tiles[0][0] * size, y0 + tiles[0][1] * size)   # finds the format
    done = 1
    with ThreadPoolExecutor(max_workers=o.workers) as ex:
        futs = [ex.submit(f.get, ix, iy, x0 + ix * size, y0 + iy * size) for ix, iy in tiles[1:]]
        for fu in as_completed(futs):
            fu.result()
            done += 1
            if done % 50 == 0 or done == len(tiles):
                print(f"  {done}/{len(tiles)} tiles ({time.time() - t_start:.0f} s)")
    print("Sampling heights ...")
    z = np.full(len(nodes), np.nan)
    for (ix, iy), idx in nodes.groupby(['ix', 'iy']).groups.items():
        arr, xll, yll, cs, nod = parse_ascii_grid(open(f.path(ix, iy), 'rb').read())
        nr, nc = arr.shape
        sub = nodes.loc[idx]
        c = np.floor((sub.x.values - xll) / cs).astype(int)
        r = nr - 1 - np.floor((sub.y.values - yll) / cs).astype(int)
        ok = (c >= 0) & (c < nc) & (r >= 0) & (r < nr)
        v = np.full(len(sub), np.nan)
        v[ok] = arr[r[ok], c[ok]]
        v[(v == nod) | (v < -100)] = np.nan
        z[nodes.index.get_indexer(idx)] = v
    return z


def heights_ign(nodes, o, t_start):
    os.makedirs(o.out, exist_ok=True)
    cache = os.path.join(o.out, 'elev_points.csv')
    nodes['key'] = nodes['kind'] + ':' + nodes['id'].astype(str)
    done = pd.read_csv(cache, dtype={'key': str}) if os.path.exists(cache) else pd.DataFrame(columns=['key', 'z'])
    todo = nodes[~nodes['key'].isin(set(done['key']))]
    print(f"  heights already saved: {len(done)}; to request: {len(todo)} ({(len(todo) + CHUNK - 1) // CHUNK} requests)")
    s = requests.Session()
    s.headers.update({'User-Agent': 'UrbanNetworkAnalysis/1.0'})
    for i in range(0, len(todo), CHUNK):
        part = todo.iloc[i:i + CHUNK]
        zz = ask(part.lon.astype(float).values, part.lat.astype(float).values, s)
        pd.DataFrame({'key': part['key'].values, 'z': zz}).to_csv(
            cache, mode='a', header=not os.path.exists(cache), index=False)
        time.sleep(0.25)
        print(f"  {min(i + CHUNK, len(todo))}/{len(todo)} points ({time.time() - t_start:.0f} s)")
    zz = pd.read_csv(cache, dtype={'key': str}).drop_duplicates('key', keep='last').set_index('key')['z']
    z = nodes['key'].map(zz).astype(float).values
    z[(z <= NODATA + 1) | (z < -100)] = np.nan
    return z


def main():
    ap = argparse.ArgumentParser(description='Terrain height on graph nodes (ICGC for Barcelona, IGN for Paris).')
    config.add_city_arg(ap)
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--out', required=True, help='folder for the downloaded heights (Data/elevation)')
    ap.add_argument('--workers', type=int, default=4, help='parallel tile downloads, Barcelona (default 4)')
    o = ap.parse_args()
    t_start = time.time()

    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    print("Reading node coordinates from Neo4j ...")
    sw = pd.DataFrame(app.run("MATCH (n:SidewalkNode) RETURN n.sw_id AS id, n.lat AS lat, n.lon AS lon"))
    rj = pd.DataFrame(app.run("MATCH (n:RoadJunction) WHERE n.lat IS NOT NULL "
                              "RETURN n.osmnode_id AS id, n.lat AS lat, n.lon AS lon"))
    sw['kind'], rj['kind'] = 'sw', 'rj'
    nodes = pd.concat([sw, rj], ignore_index=True)
    print(f"  SidewalkNode {len(sw)}, RoadJunction {len(rj)}")
    nodes['z'] = heights_ign(nodes, o, t_start) if o.city == 'paris' else heights_icgc(nodes, o, t_start)
    for k, lab in [('sw', 'SidewalkNode'), ('rj', 'RoadJunction')]:
        s = nodes[nodes.kind == k].z
        print(f"  {lab}: height for {s.notna().sum()} / {len(s)}; "
              f"min {s.min():.1f} m, median {s.median():.1f} m, max {s.max():.1f} m")

    print("\nWriting to Neo4j ...")
    has = nodes[nodes.z.notna()]
    app.write(Q_SW, [dict(id=int(r.id), z=round(float(r.z), 2)) for r in has[has.kind == 'sw'].itertuples()],
              'SidewalkNode elev')
    rj_ids = rj['id'].tolist()                      # keep the exact id type stored in Neo4j
    pos = {i: k for k, i in enumerate(nodes.index[nodes.kind == 'rj'])}
    app.write(Q_RJ, [dict(id=rj_ids[pos[i]], z=round(float(r.z), 2))
                     for i, r in zip(has.index, has.itertuples()) if r.kind == 'rj'], 'RoadJunction elev')
    r = app.run("""CALL { MATCH (n:SidewalkNode) RETURN count(n) AS sw, count(n.elev) AS sw_e }
                   CALL { MATCH (n:RoadJunction) RETURN count(n) AS rj, count(n.elev) AS rj_e }
                   RETURN sw, sw_e, rj, rj_e""")[0]
    app.close()
    print("\n=== Elevation in Neo4j ===")
    print(f"  SidewalkNode with elev : {r['sw_e']} / {r['sw']}")
    print(f"  RoadJunction with elev : {r['rj_e']} / {r['rj']}")
    print(f"Execution time: {time.time() - t_start:.1f} s")


if __name__ == '__main__':
    main()
