"""
graph_lts_check.py  -  step 2: check the LTS / speeds of the road layer against city data (READ-ONLY)
===================================================================================================

Reads the road / bike / car layer from Neo4j (graph_roads.py) and compares it with official city
datasets.  Nothing is written to Neo4j.  Only edges inside the municipality are checked (the city
data cover the municipality only); two-way streets are counted once.

  1. Network shares: LTS 1-4 of the bike network, speed mix of the car network, share of speeds
     taken from an OSM tag.
  2. Bike lanes (--bike_lanes): where the city lists a bike lane, does the graph show cycle
     infrastructure (bicycle class 1-2) and low stress (LTS <= 2)?
       barcelona  Open Data BCN "carril-bici" (2026 Q3)
       paris      Ville de Paris "Lineaires d'amenagement cyclable" (maintained from OSM by the
                  city, so the agreement mainly checks our tag reading; if the file holds several
                  export dates, only the latest is used)
  3. 30 km/h streets (--carrers30, Barcelona only): Open Data BCN "carrers-30-bcn" (2023 Q4) -
     where the city says 30 km/h, does the graph use <= 30?  Paris has no such layer (30 km/h is
     general since 2021).

Matching rule: an OSM edge lies on a city feature if >= 50 % of its length is within the buffer
(bike lanes 12 m, Carrers 30 8 m).  Results in km.

Outputs (--out): lts_check_summary.txt, lts_check_edges.gpkg

Example:
  python graph_lts_check.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
     -b ".../0301100100_UNITATS_ADM_POLIGONS.json" --bike_lanes ".../2026_3T_CARRIL_BICI.shp" ^
     --carrers30 ".../2023_4T_Carrers_30.shp" --out ".../Data/checks"
"""

import argparse
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from neo4j import GraphDatabase

import config

BIKE_BUFFER_M = 12


C30_BUFFER_M = 8


MIN_SHARE = 0.5


QUERY = """
MATCH (a:RoadJunction)-[r:ROUTE]->(b:RoadJunction)
WHERE r.bike_allowed = true OR r.driveable = true
RETURN a.osmnode_id AS u, b.osmnode_id AS v,
       a.lon AS x1, a.lat AS y1, b.lon AS x2, b.lat AS y2,
       toString(r.osmway_id) AS way, toString(r.highway) AS highway,
       r.speed AS speed, r.maxspeed_source AS speed_src,
       r.lts AS lts, r.bicycle_class AS bclass,
       r.driveable AS drv, r.bike_allowed AS bike, r.contraflow AS contraflow
"""


def log(lines, text=""):
    print(text)
    lines.append(text)


def load_edges(uri, user, pwd):
    t0 = time.time()
    driver = GraphDatabase.driver(uri, auth=(user, pwd), notifications_min_severity="OFF")
    with driver.session() as s:
        rows = [r.data() for r in s.run(QUERY)]
    driver.close()
    df = pd.DataFrame(rows)
    print(f"Read {len(df)} directed edges from Neo4j ({time.time() - t0:.0f} s)")

    # count two-way streets once (same pair of junctions + same OSM way)
    a = df[['u', 'v']].astype(str)
    df['pair'] = np.where(a.u < a.v, a.u + '_' + a.v, a.v + '_' + a.u)
    df = df.sort_values('contraflow').drop_duplicates(['pair', 'way'], keep='first')

    coords = np.stack([df[['x1', 'y1']].to_numpy(float),
                       df[['x2', 'y2']].to_numpy(float)], axis=1)
    geom = shapely.linestrings(coords)
    gdf = gpd.GeoDataFrame(df.drop(columns=['x1', 'y1', 'x2', 'y2', 'pair']),
                           geometry=geom, crs=4326).to_crs(25831)
    gdf['len_m'] = gdf.length
    return gdf


def share_within(lines, area):
    """Share of each line's length that lies inside polygon `area`
    (fast path: fully inside -> 1, fully outside -> 0, only the rest is cut)."""
    shapely.prepare(area)
    geoms = lines.values
    share = np.zeros(len(geoms))
    inside = shapely.contains(area, geoms)
    touch = shapely.intersects(area, geoms) & ~inside
    share[inside] = 1.0
    if touch.any():
        g = geoms[touch]
        tot = shapely.length(g)
        share[touch] = np.where(tot > 0, shapely.length(shapely.intersection(g, area)) / tot, 0.0)
    return share


def km(series_len):
    return series_len.sum() / 1000.0


def pct(part, whole):
    return 100.0 * part / whole if whole > 0 else float('nan')



def latest_export(bl):
    for c in bl.columns:
        if c == 'geometry' or 'date' not in c.lower():
            continue
        d = pd.to_datetime(bl[c], errors='coerce', utc=True)
        if d.notna().mean() > 0.9 and d.nunique() > 1 and d.dt.normalize().nunique() <= 60:
            last = d.dt.normalize().max()
            keep = d.dt.normalize() == last
            print(f"  bike lanes: column '{c}' has {d.dt.normalize().nunique()} export dates; "
                  f"using {last.date()} ({int(keep.sum())} of {len(bl)} features)")
            return bl[keep.values]
    print("  bike lanes: no export-date column with several dates found - all features used")
    return bl



def main():
    ap = argparse.ArgumentParser(description='Validate LTS / speeds against city data (read-only).')
    config.add_city_arg(ap)
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--boundary', '-b', required=True, help='administrative units (TERME), EPSG:25831')
    ap.add_argument('--bike_lanes', required=True, help='city bike-lane layer (shp / geojson / gpkg)')
    ap.add_argument('--carrers30', default=None, help='Barcelona: 2023_4T_Carrers_30.shp')
    ap.add_argument('--out', required=True, help='output folder')
    o = ap.parse_args()
    city_name = config.get(o.city)['name']
    os.makedirs(o.out, exist_ok=True)
    out = []

    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    city = adm[adm['TIPUS_UA'] == 'TERME'].to_crs(25831).geometry
    city = city.union_all() if hasattr(city, 'union_all') else city.unary_union

    e = load_edges(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    e['in_city'] = share_within(e.geometry, city) >= MIN_SHARE
    e = e[e['in_city']].copy()
    bike = e[e['bike'] == True]
    car = e[e['drv'] == True]

    log(out, "=" * 70)
    log(out, f"LTS / SPEED CHECK - {city_name} municipality only")
    log(out, "=" * 70)
    log(out, f"Bike-allowed network : {km(bike.len_m):8.1f} km")
    for k in [1, 2, 3, 4]:
        log(out, f"   LTS {k}            : {pct(km(bike[bike.lts == k].len_m), km(bike.len_m)):5.1f} %")
    log(out, f"   low stress (1-2)   : {pct(km(bike[bike.lts <= 2].len_m), km(bike.len_m)):5.1f} %")
    log(out, f"Car network          : {km(car.len_m):8.1f} km")
    for sp in sorted(car.speed.dropna().unique()):
        log(out, f"   {int(sp):3d} km/h          : {pct(km(car[car.speed == sp].len_m), km(car.len_m)):5.1f} %")
    log(out, f"   maxspeed from tag  : {pct(km(car[car.speed_src == 'tag'].len_m), km(car.len_m)):5.1f} %")

    # --- bike lanes ------------------------------------------------------------------------------
    bl = gpd.read_file(o.bike_lanes)
    if o.city == 'paris':
        bl = latest_export(bl.set_crs(4326) if bl.crs is None else bl)
        bl = bl[bl.geometry.notna() & bl.geom_type.isin(['LineString', 'MultiLineString'])]
    elif bl.crs is None:
        bl = bl.set_crs(25831)
    bl = bl.to_crs(25831)
    bl_buf = bl.buffer(BIKE_BUFFER_M)
    bl_buf = bl_buf.union_all() if hasattr(bl_buf, 'union_all') else bl_buf.unary_union
    e['on_bike_lane'] = share_within(e.geometry, bl_buf) >= MIN_SHARE
    bike = e[e['bike'] == True]
    on = bike[bike.on_bike_lane]
    log(out)
    log(out, "-" * 70)
    log(out, f"BIKE LANES (city layer): {len(bl)} features, {bl.length.sum() / 1000:.1f} km")
    log(out, "-" * 70)
    log(out, f"OSM bike edges lying on a city bike lane : {km(on.len_m):7.1f} km")
    for c, name in [(1, 'class 1 (separated track)'), (2, 'class 2 (painted lane)'), (3, 'class 3 (mixed traffic)')]:
        log(out, f"   {name:28s}: {pct(km(on[on.bclass == c].len_m), km(on.len_m)):5.1f} %")
    log(out, f"   low stress (LTS 1-2)        : {pct(km(on[on.lts <= 2].len_m), km(on.len_m)):5.1f} %")
    infra = bike[bike.bclass.isin([1, 2])]
    log(out, f"OSM cycle infrastructure (class 1-2) in the city: {km(infra.len_m):.1f} km, "
             f"of which on a city bike lane: {pct(km(infra[infra.on_bike_lane].len_m), km(infra.len_m)):.1f} %")
    if o.city == 'paris':
        log(out, "  -> The Paris layer is derived from OSM: agreement checks our tag reading, not OSM itself.")
    else:
        log(out, "  -> A low class-1/2 share on city lanes means OSM misses lanes, so LTS")
        log(out, "     there is driven by speed/lanes only.")

    # --- 30 km/h streets (Barcelona) ---------------------------------------------------------------
    cols = ['u', 'v', 'way', 'highway', 'speed', 'speed_src', 'lts', 'bclass', 'drv', 'bike',
            'contraflow', 'len_m', 'on_bike_lane']
    if o.carrers30:
        c30 = gpd.read_file(o.carrers30)
        c30 = (c30.set_crs(25831) if c30.crs is None else c30).to_crs(25831)
        c30_buf = c30.buffer(C30_BUFFER_M)
        c30_buf = c30_buf.union_all() if hasattr(c30_buf, 'union_all') else c30_buf.unary_union
        e['on_c30'] = share_within(e.geometry, c30_buf) >= MIN_SHARE
        car = e[e['drv'] == True]
        on30 = car[car.on_c30]
        off30 = car[~car.on_c30]
        log(out)
        log(out, "-" * 70)
        log(out, f"30 km/h STREETS (city layer): {len(c30)} features, {c30.length.sum() / 1000:.1f} km")
        log(out, "-" * 70)
        log(out, f"Car edges lying on a 30 km/h street     : {km(on30.len_m):7.1f} km")
        log(out, f"   our speed <= 30 km/h                 : {pct(km(on30[on30.speed <= 30].len_m), km(on30.len_m)):5.1f} %")
        log(out, f"   our speed  > 30 km/h (disagreement)  : {pct(km(on30[on30.speed > 30].len_m), km(on30.len_m)):5.1f} %")
        for src in ['tag', 'default']:
            sub = on30[on30.speed_src == src]
            log(out, f"      of which speed from {src:7s}       : {km(sub[sub.speed > 30].len_m):7.1f} km")
        log(out, f"Car edges NOT on a 30 km/h street       : {km(off30.len_m):7.1f} km")
        log(out, f"   our speed <= 30 km/h                 : {pct(km(off30[off30.speed <= 30].len_m), km(off30.len_m)):5.1f} %")
        log(out, "  -> Since RD 970/2020 every one-lane-per-direction street is 30 km/h,")
        log(out, "     so 30 km/h outside the city layer is not necessarily an error.")
        dis = e[(e.drv == True) & (e.bike == True) & e.on_c30 & (e.speed > 30)]
        log(out)
        log(out, f"Bike-and-car edges on a 30 km/h street but > 30 km/h in the graph: {km(dis.len_m):.1f} km "
                 f"(their LTS may be too HIGH)")
        cols.append('on_c30')

    with open(os.path.join(o.out, 'lts_check_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(out))
    e[cols + ['geometry']].to_file(os.path.join(o.out, 'lts_check_edges.gpkg'), layer='edges', driver='GPKG')
    print(f"\nSaved: {os.path.join(o.out, 'lts_check_summary.txt')}")


if __name__ == '__main__':
    main()
