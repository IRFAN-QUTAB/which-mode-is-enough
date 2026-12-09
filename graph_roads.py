"""
graph_roads.py  -  step 1: road / bike / car layer in Neo4j (OpenStreetMap)
===========================================================================

Downloads the OpenStreetMap street network of the study area (municipality + buffer) with OSMnx,
classifies every edge and imports it into an EMPTY Neo4j database (one database per city):

  (:RoadJunction {osmnode_id, lat, lon, location})-[:ROUTE {...}]->(:RoadJunction)
  ROUTE properties: length, highway, driveable, bike_allowed, speed (km/h), maxspeed_source
  ('tag' / 'default'), lanes, lanes_dir, bicycle_class (1 separated, 2 painted lane, 3 mixed),
  lts (level of traffic stress 1-4, Viero & Szell 2025), on_bus_route, contraflow,
  t_car = length / speed limit, t_bike = length / 15 km/h.

Speed limits when OSM has no maxspeed tag (--city):
  barcelona  Spain, RD 970/2020: urban streets 50 km/h with >= 2 lanes per direction, else 30;
             ES:urban / ES:zone30 / ES:living_street / ES:rural / ES:trunk / ES:motorway codes.
  paris      France: 30 km/h on urban streets inside Paris (general 30 km/h since 30 Aug 2021;
             the 50 km/h axes and the peripherique are tagged in OSM), 50 km/h in built-up areas
             of the buffer (Code de la route R413-3); FR:urban / FR:zone30 / ... codes.
Cyclists may ride against one-way traffic where OSM says so (a reverse bike-only edge is added).
Bus routes (needed for the LTS) come from Overpass in 8 x 8 tiles; finished tiles are saved in
--bus_cache, so a stopped run does not ask them again.

Neo4j 5.x with APOC (apoc.import.file.enabled=true).  The large edge updates run in batches of
10,000 relationships.  --finish runs only the last steps on an already imported graph (e.g. after
a Java-heap error).

Example:
  python graph_roads.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
     -f city.graphml -b ".../Data/population/BCN_UNITATS_ADM/0301100100_UNITATS_ADM_POLIGONS.json" ^
     --buffer_m 4000
"""

import argparse
import datetime
import json
import os
import re
import time

import geopandas as gpd
import osmnx as ox
import requests
import shapely
from neo4j import GraphDatabase

import config


# ============================================================================
#  SPEED LIMITS
# ============================================================================

# --- Spain (RD 970/2020) --------------------------------------------------------------------
SPEED_DEFAULTS_FIXED = {
    'motorway': 120, 'motorway_link': 60,      # ES:motorway
    'trunk': 90, 'trunk_link': 50,             # ES:trunk
    'living_street': 20,                       # ES:living_street
    'pedestrian': 20,                          # single platform (calzada = acera)
    'service': 20,                             # driveways / courtyards: single platform
    'track': 30,                               # unpaved roads (OSM wiki, Spain)
    'cycleway': 20, 'path': 20, 'footway': 10,  # only used for LTS of bike edges
}


URBAN_LANE_RULE = {
    'primary', 'primary_link', 'secondary', 'secondary_link',
    'tertiary', 'tertiary_link', 'unclassified', 'residential',
}


SPEED_STRINGS_ES = {
    'es:urban': None,          # 50, 30 or 20 depending on layout (OSM wiki)
    'es:zone30': 30, 'es:zone:30': 30,
    'es:living_street': 20,
    'es:rural': 90,
    'es:trunk': 90,
    'es:motorway': 120,
    'walk': 10,
    'none': 120,
}


# --- France ---------------------------------------------------------------------------------
SPEED_DEFAULTS_FIXED_FR = {'motorway': 110, 'motorway_link': 50, 'trunk': 70, 'trunk_link': 50,
                           'living_street': 20, 'pedestrian': 20, 'service': 20, 'track': 30,
                           'cycleway': 20, 'path': 20, 'footway': 10}
SPEED_STRINGS_FR = {'fr:urban': None, 'fr:zone30': 30, 'fr:zone:30': 30, 'fr:zone20': 20, 'fr:zone:20': 20,
                    'fr:living_street': 20, 'fr:rural': 80, 'fr:motorway': 130, 'walk': 10, 'none': 130}

# --- both -----------------------------------------------------------------------------------
LANE_DEFAULTS = {
    'motorway': 4, 'trunk': 4, 'primary': 2, 'secondary': 2,
    'tertiary': 2, 'unclassified': 2, 'residential': 2,
    'living_street': 1, 'service': 1, 'pedestrian': 1,
    'cycleway': 1, 'path': 1, 'footway': 1, 'track': 1,
}


MINOR_STREETS = {'residential', 'unclassified', 'living_street', 'service',
                 'pedestrian', 'track'}


BIKE_FORBIDDEN_HIGHWAYS = {'motorway', 'motorway_link', 'steps'}


NON_CAR_HIGHWAYS = {'cycleway', 'footway', 'path', 'pedestrian', 'steps',
                    'bridleway', 'corridor'}


BAD_SURFACES = {'grass', 'sand', 'dirt', 'mud', 'ground', 'earth', 'clay'}


DRIVEABLE_SURFACES = {
    'asphalt', 'paved', 'concrete', 'concrete:plates', 'concrete:lanes',
    'paving_stones', 'sett', 'cobblestone', 'compacted',
}


def _first(value):
    """OSM tags sometimes arrive as a list; return the first usable value."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _is_oneway(data):
    """OSMnx stores oneway as bool (or list of bools on merged edges)."""
    vals = _as_list(data.get('oneway'))
    for v in vals:
        if v is True or str(v).lower() in ('true', 'yes', '1', '-1'):
            return True
    return False


def parse_lanes(value, highway, oneway=False):
    """Return the TOTAL lane count, imputing from road type if missing."""
    hw = _first(highway)
    nums = []
    for v in _as_list(value):
        nums += [int(n) for n in re.findall(r'\d+', str(v))]
    if nums:
        return max(nums)
    if oneway and hw in MINOR_STREETS:
        return 1
    return LANE_DEFAULTS.get(hw, 2)


def lanes_per_direction(data, highway, lanes_total, oneway):
    """Lanes in the busiest direction (uses lanes:forward/backward if tagged)."""
    lf = re.findall(r'\d+', str(_first(data.get('lanes:forward')) or ''))
    lb = re.findall(r'\d+', str(_first(data.get('lanes:backward')) or ''))
    if lf or lb:
        return max([int(x) for x in lf + lb])
    if oneway:
        return lanes_total
    return max(1, lanes_total // 2)



def default_speed(highway, lanes_dir, rules, in_city):
    """Limit used when OSM has no maxspeed tag.
    ES: urban streets 50 km/h with >= 2 lanes per direction, else 30 (RD 970/2020).
    FR: urban streets 30 km/h inside the municipality (Paris), 50 km/h outside."""
    hw = _first(highway)
    if rules == 'FR':
        if hw in URBAN_LANE_RULE:
            return 30 if in_city else 50
        return SPEED_DEFAULTS_FIXED_FR.get(hw, 30 if in_city else 50)
    if hw in URBAN_LANE_RULE:
        return 50 if lanes_dir >= 2 else 30
    return SPEED_DEFAULTS_FIXED.get(hw, 30)


def parse_speed(value, highway, lanes_dir, rules='ES', in_city=False):
    """
    Return (speed_kmh, source).  source = 'tag' or 'default'.
    If several values are tagged (merged ways), the highest is used
    (conservative for LTS).
    """
    strings = SPEED_STRINGS_FR if rules == 'FR' else SPEED_STRINGS_ES
    tagged = []
    for v in _as_list(value):
        if v is None:
            continue
        s = str(v).strip().lower()
        if s in strings:
            sp = strings[s]
            tagged.append(sp if sp is not None else default_speed(highway, lanes_dir, rules, in_city))
            continue
        nums = re.findall(r'\d+', s)
        if nums:
            sp = max(int(n) for n in nums)
            if 'mph' in s:
                sp = int(round(sp * 1.60934))
            tagged.append(sp)
    if tagged:
        return max(tagged), 'tag'
    return default_speed(highway, lanes_dir, rules, in_city), 'default'


# ============================================================================
#  BICYCLE CLASS + LTS  (Viero & Szell 2025, Table 1)
# ============================================================================

def get_bicycle_class(data):
    """
    Class 1 = protected/separated track  -> always LTS 1
    Class 2 = painted lane (no physical separation)
    Class 3 = mixed traffic, no infrastructure
    """
    highway = _first(data.get('highway'))
    bicycle = _first(data.get('bicycle'))
    segregated = _first(data.get('segregated'))
    cw_values = {
        _first(data.get('cycleway')),
        _first(data.get('cycleway:left')),
        _first(data.get('cycleway:right')),
        _first(data.get('cycleway:both')),
    }
    cw_values.discard(None)

    if highway == 'cycleway':
        return 1
    if highway == 'path' and bicycle == 'designated':
        return 1
    if highway in ('path', 'footway') and segregated == 'yes':
        return 1
    if any(v in {'track', 'opposite_track'} for v in cw_values):
        return 1
    if any(v in {'lane', 'shared_lane', 'opposite_lane', 'share_busway', 'shared'} for v in cw_values):
        return 2
    return 3


def get_lts(bicycle_class, speed, lanes, highway, on_bus_route):
    """Cascade from low stress to high, per Vierø & Szell 2025, Table 1."""
    hw = _first(highway)

    if bicycle_class == 1:
        return 1

    if bicycle_class == 2:
        if speed <= 50 and lanes <= 2:
            return 1
        if (speed <= 50 and lanes <= 4) or (speed < 50 and on_bus_route):
            return 2
        if (speed <= 60 and lanes <= 4) or (speed < 70 and on_bus_route):
            return 3
        return 4

    # bicycle_class == 3 (mixed traffic)
    if hw in ('trunk', 'trunk_link'):
        return 4
    if hw in ('primary', 'primary_link'):
        if speed > 50 or lanes > 2:
            return 4
        return 3
    if hw in ('secondary', 'secondary_link'):
        if speed > 50 or lanes > 3:
            return 4
        return 3
    if hw in ('tertiary', 'tertiary_link'):
        if speed > 50 or lanes > 3:
            return 3
        if on_bus_route:
            return 3
        return 2
    if (speed <= 30 and lanes <= 2) or (speed <= 20 and lanes <= 3):
        return 1
    if speed <= 50 and lanes <= 3:
        if on_bus_route:
            return 3
        return 2
    if speed <= 50 and lanes <= 4:
        return 3
    return 4


def is_driveable(data):
    highway = _first(data.get('highway'))
    access = _first(data.get('access'))
    motor = _first(data.get('motor_vehicle'))

    if highway in NON_CAR_HIGHWAYS:
        return False
    if access in {'no', 'private'}:
        return False
    if motor in {'no', 'private'}:
        return False
    if highway == 'service':
        return True
    if highway == 'track':
        tracktype = _first(data.get('tracktype'))
        surface = _first(data.get('surface'))
        if tracktype in {'grade1', 'grade2'}:
            return True
        if surface in DRIVEABLE_SURFACES:
            return True
        return False
    return True


def is_bike_allowed(data):
    highway = _first(data.get('highway'))
    access = _first(data.get('access'))
    bicycle = _first(data.get('bicycle'))
    surface = _first(data.get('surface'))

    if bicycle in {'no', 'dismount', 'private', 'use_sidepath'}:
        return False
    if access in {'no', 'private'} and bicycle not in {'yes', 'designated', 'permissive'}:
        return False
    if highway in BIKE_FORBIDDEN_HIGHWAYS and bicycle not in {'yes', 'designated'}:
        return False
    if highway in {'footway', 'pedestrian'} and bicycle not in {'yes', 'designated', 'permissive'}:
        return False
    if surface in BAD_SURFACES:
        return False
    return True


def get_route_type(driveable, bike_allowed):
    if driveable and bike_allowed:
        return 'shared'
    if driveable and not bike_allowed:
        return 'car_only'
    if not driveable and bike_allowed:
        return 'bike_only'
    return 'restricted'


def bike_contraflow_allowed(data):
    """True if cyclists may ride AGAINST the one-way direction of this way."""
    if _first(data.get('oneway:bicycle')) == 'no':
        return True
    for key in ('cycleway', 'cycleway:left', 'cycleway:right', 'cycleway:both'):
        if _first(data.get(key)) in {'opposite', 'opposite_lane', 'opposite_track',
                                    'opposite_share_busway'}:
            return True
    for key in ('cycleway:left:oneway', 'cycleway:right:oneway', 'cycleway:both:oneway'):
        if _first(data.get(key)) in {'no', '-1'}:
            return True
    return False



# ============================================================================
#  STUDY AREA
# ============================================================================

def load_study_area(boundary_file, area, buffer_m):
    """
    Administrative units (TIPUS_UA = 'TERME' municipality, 'BARRI' neighbourhoods; EPSG:25831):
    the municipality (area='city') or one neighbourhood by name, buffered in metres.
    Returns (study polygon WGS84, municipality polygon WGS84).
    """
    gdf = gpd.read_file(boundary_file)
    if gdf.crs is None or gdf.total_bounds[0] > 1000:
        gdf = gdf.set_crs(25831, allow_override=True)
    if area.lower() == 'city':
        sel = gdf[gdf['TIPUS_UA'] == 'TERME']
    else:
        sel = gdf[(gdf['TIPUS_UA'] == 'BARRI') & (gdf['NOM'].str.lower() == area.lower())]
        if sel.empty:
            names = sorted(gdf.loc[gdf['TIPUS_UA'] == 'BARRI', 'NOM'].tolist())
            raise SystemExit(f"Area '{area}' not found. Available names:\n" + "\n".join(names))
    poly = sel.geometry.union_all() if hasattr(sel.geometry, 'union_all') else sel.geometry.unary_union
    poly = poly.buffer(buffer_m)
    poly_wgs84 = gpd.GeoSeries([poly], crs=25831).to_crs(4326).iloc[0]
    city = gdf[gdf['TIPUS_UA'] == 'TERME'].geometry
    city = city.union_all() if hasattr(city, 'union_all') else city.unary_union
    city_wgs84 = gpd.GeoSeries([city], crs=25831).to_crs(4326).iloc[0]
    print(f"Study area: {area} + {buffer_m:.0f} m buffer ({poly.area / 1e6:.1f} km2)")
    return poly_wgs84, city_wgs84


# ============================================================================
#  BUS ROUTES (Overpass, tiles cached on disk)
# ============================================================================

SERVERS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.private.coffee/api/interpreter"]


def _load(path):
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            print(f"  (cache {path} unreadable - starting empty)")
    return {}


def _save(path, cache):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f)
    os.replace(tmp, path)



def fetch_bus_route_ways(south, west, north, east, n_tiles, cache_path, wait_s=10):
    """
    Set of OSM way ids that belong to any route=bus relation in the box.  The box is cut into
    n_tiles x n_tiles tiles; per tile:  rel["route"="bus"](tile); way(r)(tile); out ids;
    The union over the tiles equals one query on the whole box.  Every finished tile is saved in
    cache_path; a failed tile is retried on the three servers every wait_s seconds.
    """
    headers = {'Accept': 'application/json', 'User-Agent': 'UrbanNetworkAnalysis/1.0'}
    dlat = (north - south) / n_tiles
    dlon = (east - west) / n_tiles
    total = n_tiles * n_tiles
    cache = _load(cache_path)
    all_ids, done, first_server, t0 = set(), 0, 0, time.time()
    print(f"Bus routes from Overpass: {total} tiles, finished tiles saved in {cache_path}")
    for i in range(n_tiles):
        for j in range(n_tiles):
            s_, n_ = south + i * dlat, south + (i + 1) * dlat
            w_, e_ = west + j * dlon, west + (j + 1) * dlon
            bbox = f'{s_:.7f},{w_:.7f},{n_:.7f},{e_:.7f}'
            if bbox in cache:
                all_ids |= set(cache[bbox])
                done += 1
                continue
            query = f'[out:json][timeout:90];rel["route"="bus"]({bbox});way(r)({bbox});out ids;'
            attempt = 0
            while True:
                attempt += 1
                ids = None
                for k in range(len(SERVERS)):
                    url = SERVERS[(first_server + k) % len(SERVERS)]
                    try:
                        resp = requests.get(url, params={'data': query}, headers=headers, timeout=100)
                        resp.raise_for_status()
                        data = resp.json()
                        if 'remark' in data and 'error' in str(data['remark']).lower():
                            raise RuntimeError(str(data['remark'])[:80])        # server-side timeout
                        ids = {el['id'] for el in data.get('elements', []) if el.get('type') == 'way'}
                        first_server = (first_server + k) % len(SERVERS)
                        break
                    except Exception as e:
                        print(f"  tile {done + 1}/{total} try {attempt}: {url.split('/')[2]} failed "
                              f"({type(e).__name__})")
                if ids is not None:
                    break
                first_server = (first_server + 1) % len(SERVERS)
                time.sleep(wait_s)
            cache[bbox] = sorted(ids)
            _save(cache_path, cache)
            all_ids |= ids
            done += 1
            print(f"  bus routes: tile {done}/{total} done, {len(all_ids)} bus ways so far "
                  f"({time.time() - t0:.0f} s)")
    if not all_ids:
        raise SystemExit("No bus-route ways found in the whole study area - delete the bus cache and run again.")
    print(f"Bus route ways found: {len(all_ids)}")
    return all_ids


# ============================================================================
#  NEO4J
# ============================================================================

BATCH = 10000

Q_DISTANCE = ("MATCH (:RoadJunction)-[r:ROUTE]->() RETURN r",
              "SET r.distance = toFloat(r.length), r.status = 'active'")


Q_ATTRIBUTES = ("MATCH ()-[r:ROUTE]->() RETURN r", """
    SET r.speed         = CASE WHEN r.speed IS NOT NULL THEN toInteger(r.speed) ELSE null END,
        r.lanes         = CASE WHEN r.lanes IS NOT NULL THEN toInteger(r.lanes) ELSE null END,
        r.lanes_dir     = CASE WHEN r.lanes_dir IS NOT NULL THEN toInteger(r.lanes_dir) ELSE null END,
        r.bicycle_class = CASE WHEN r.bicycle_class IS NOT NULL AND r.bicycle_class <> 'None'
                               THEN toInteger(r.bicycle_class) ELSE null END,
        r.lts           = CASE WHEN r.lts IS NOT NULL AND r.lts <> 'None'
                               THEN toInteger(r.lts) ELSE null END,
        r.t_car         = CASE WHEN r.t_car IS NOT NULL AND r.t_car <> 'None'
                               THEN toFloat(r.t_car) ELSE null END,
        r.t_bike        = CASE WHEN r.t_bike IS NOT NULL AND r.t_bike <> 'None'
                               THEN toFloat(r.t_bike) ELSE null END,
        r.driveable     = CASE WHEN toLower(toString(r.driveable)) = 'true' THEN true ELSE false END,
        r.bike_allowed  = CASE WHEN toLower(toString(r.bike_allowed)) = 'true' THEN true ELSE false END,
        r.on_bus_route  = CASE WHEN toLower(toString(r.on_bus_route)) = 'true' THEN true ELSE false END,
        r.contraflow    = CASE WHEN toLower(toString(r.contraflow)) = 'true' THEN true ELSE false END""")


Q_OSMID = ("MATCH ()-[r:ROUTE]->() WHERE r.osmid IS NOT NULL RETURN r",
           "SET r.osmway_id = r.osmid REMOVE r.osmid")



class App:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password), notifications_min_severity="OFF")

    def close(self):
        self.driver.close()

    def run(self, q, **p):
        with self.driver.session() as session:
            return session.run(q, **p).values()

    def count_nodes(self):
        return self.run("MATCH (n) RETURN count(n) AS c")[0][0]

    def config_value(self, keys):
        for key in keys:
            try:
                vals = self.run("CALL dbms.listConfig() YIELD name, value WHERE name = $key RETURN value", key=key)
                if vals and vals[0][0]:
                    return vals[0][0]
            except Exception:
                continue
        raise RuntimeError(f"Could not read the Neo4j setting {keys}")

    def step(self, name, q):
        t = time.time()
        print(f"Neo4j step {name} ...", flush=True)
        with self.driver.session() as session:
            session.execute_write(lambda tx: tx.run(q).consume())
        print(f"  {name} done in {time.time() - t:.0f} s", flush=True)

    def import_graphml(self, file):
        t = time.time()
        print("Neo4j step import GraphML ...", flush=True)
        with self.driver.session() as session:
            session.execute_write(lambda tx: tx.run(
                "CALL apoc.import.graphml($file, {storeNodeIds: true, defaultRelationshipType: 'ROUTE'})",
                file=file).consume())
        print(f"  import GraphML done in {time.time() - t:.0f} s", flush=True)

    def set_label(self):
        self.step('set_label', "MATCH (n) WHERE n.x IS NOT NULL AND n.y IS NOT NULL SET n:RoadJunction")

    def rename_junction_id(self):
        self.step('rename_junction_id', "MATCH (n:RoadJunction) WHERE n.id IS NOT NULL "
                                        "SET n.osmnode_id = n.id REMOVE n.id")

    def set_location(self):
        self.step('set_location', """
            MATCH (n:RoadJunction)
            SET n.location = point({latitude: toFloat(n.y), longitude: toFloat(n.x)}),
                n.lat = toFloat(n.y), n.lon = toFloat(n.x),
                n.geometry = 'POINT(' + n.y + ' ' + n.x + ')'""")

    def _iterate(self, q, what):
        """Same SET clause on all ROUTE relationships, in batches of BATCH (apoc.periodic.iterate)."""
        t = time.time()
        with self.driver.session() as session:
            r = session.run("CALL apoc.periodic.iterate($outer, $inner, {batchSize: $b, parallel: false}) "
                            "YIELD batches, total, failedBatches, errorMessages "
                            "RETURN batches, total, failedBatches, errorMessages",
                            outer=q[0], inner=q[1], b=BATCH).single()
        print(f"  {what}: {r['total']} relationships in {r['batches']} batches, failed batches: "
              f"{r['failedBatches']} ({time.time() - t:.0f} s)", flush=True)
        if r['failedBatches'] or r['errorMessages']:
            raise SystemExit(f"{what} failed: {r['errorMessages']}")

    def set_distance(self):
        self._iterate(Q_DISTANCE, 'set_distance')

    def set_edge_attributes(self):
        """Type-convert bike / LTS / speed / travel-time attributes from strings."""
        self._iterate(Q_ATTRIBUTES, 'set_edge_attributes')

    def rename_route_osmid(self):
        self._iterate(Q_OSMID, 'rename_route_osmid')

    def set_index(self):
        for q in ["CREATE INDEX IF NOT EXISTS FOR (n:RoadJunction) ON (n.osmnode_id)",
                  "CREATE POINT INDEX IF NOT EXISTS FOR (n:RoadJunction) ON (n.location)",
                  "CREATE INDEX IF NOT EXISTS FOR (n:RoadJunction) ON (n.lat)"]:
            self.run(q)
        print("  Indexes created: RoadJunction(osmnode_id, location[point], lat)")

    def tag_report(self):
        """Print OSM tag completeness for driveable / bike edges (LTS quality)."""
        q = """
        MATCH ()-[r:ROUTE]->()
        WITH r.driveable AS drv, r.bike_allowed AS bike,
             r.maxspeed_source AS ms, r.lanes_source AS ls, r.lts AS lts,
             r.contraflow AS cf, toFloat(r.length) AS seglen
        RETURN
          sum(CASE WHEN drv THEN seglen ELSE 0 END)/1000                     AS car_km,
          sum(CASE WHEN drv AND ms = 'tag' THEN seglen ELSE 0 END)/1000      AS car_km_speed_tagged,
          sum(CASE WHEN drv AND ls = 'tag' THEN seglen ELSE 0 END)/1000      AS car_km_lanes_tagged,
          sum(CASE WHEN bike THEN seglen ELSE 0 END)/1000                    AS bike_km,
          sum(CASE WHEN bike AND lts <= 2 THEN seglen ELSE 0 END)/1000       AS bike_km_lts12,
          sum(CASE WHEN cf THEN 1 ELSE 0 END)                             AS contraflow_edges
        """
        with self.driver.session() as session:
            r = session.run(q).single()
        car = r['car_km'] or 0
        print("\n=== Tag completeness / layer summary ===")
        print(f"  Car network            : {car:9.1f} km")
        if car:
            print(f"    maxspeed from OSM tag : {100 * r['car_km_speed_tagged'] / car:5.1f} %")
            print(f"    lanes from OSM tag    : {100 * r['car_km_lanes_tagged'] / car:5.1f} %")
        bike = r['bike_km'] or 0
        print(f"  Bike network (all)     : {bike:9.1f} km")
        if bike:
            print(f"    low-stress (LTS 1-2)  : {100 * r['bike_km_lts12'] / bike:5.1f} %")
        print(f"  Contraflow bike edges  : {r['contraflow_edges']}")



# ============================================================================
#  MAIN
# ============================================================================

HIGHWAY_FILTER = ('["highway"~"motorway|motorway_link|trunk|trunk_link'
                  '|primary|primary_link|secondary|secondary_link'
                  '|tertiary|tertiary_link|unclassified|residential'
                  '|living_street|service|pedestrian|track'
                  '|cycleway|path|footway"]')

EXTRA_TAGS = ['cycleway', 'cycleway:left', 'cycleway:right', 'cycleway:both',
              'cycleway:left:oneway', 'cycleway:right:oneway', 'cycleway:both:oneway',
              'oneway:bicycle', 'bicycle', 'surface', 'segregated', 'foot',
              'motor_vehicle', 'psv', 'service', 'tracktype', 'lanes:forward', 'lanes:backward']


def add_options():
    p = argparse.ArgumentParser(description='Road + bike + car layer from OpenStreetMap (Neo4j).')
    config.add_city_arg(p)
    p.add_argument('--neo4jURL', '-n', required=True)
    p.add_argument('--neo4juser', '-u', required=True)
    p.add_argument('--neo4jpwd', '-p', required=True)
    p.add_argument('--nameFile', '-f', dest='file_name', default='city.graphml',
                   help='GraphML file name written to the Neo4j import folder')
    p.add_argument('--boundary', '-b', required=True, help='administrative units (TERME / BARRI), EPSG:25831')
    p.add_argument('--area', default='city', help="'city' (default) or one neighbourhood name for a test run")
    p.add_argument('--buffer_m', type=float, default=4000, help='buffer around the area in metres (default 4000)')
    p.add_argument('--bike_kmh', type=float, default=15.0, help='cycling speed (default 15, Knap et al. 2023)')
    p.add_argument('--car_factor', type=float, default=1.0, help='car speed = limit x factor (default 1.0)')
    p.add_argument('--bus_cache', default=None, help='bus-route tile cache (default <boundary folder>/bus_route_tiles_<city>.json)')
    p.add_argument('--force', action='store_true', help='allow a database that already contains nodes')
    p.add_argument('--finish', action='store_true',
                   help='graph already imported (up to set_location): run only the remaining steps')
    return p


def finish(app):
    c = app.run("MATCH (n:RoadJunction) RETURN count(n), count(n.location), count(n.osmnode_id)")[0]
    e = app.run("MATCH ()-[r:ROUTE]->() RETURN count(r)")[0][0]
    print(f"Existing graph: RoadJunction {c[0]} (location {c[1]}, osmnode_id {c[2]}), ROUTE {e}")
    if c[0] == 0 or e == 0 or c[1] != c[0] or c[2] != c[0]:
        raise SystemExit("The graph is not complete up to set_location: empty the database and run without --finish.")
    app.set_distance()
    app.set_edge_attributes()
    app.rename_route_osmid()
    app.set_index()
    app.tag_report()


def main(args=None):
    start_time = time.time()
    o = add_options().parse_args(args=args)
    city = config.get(o.city)
    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    if o.finish:
        finish(app)
        app.close()
        print(f"Execution time: {time.time() - start_time:.2f} seconds")
        return

    n_existing = app.count_nodes()
    if n_existing > 0 and not o.force:
        app.close()
        raise SystemExit(f"Database already has {n_existing} nodes. Use an empty database (one per city) "
                         f"or add --force.")
    neo4j_home = app.config_value(['server.directories.neo4j_home', 'dbms.directories.neo4j_home'])
    import_dir = app.config_value(['server.directories.import', 'dbms.directories.import'])
    path = os.path.join(import_dir if os.path.isabs(import_dir) else os.path.join(neo4j_home, import_dir),
                        o.file_name)

    # --- study area and OSM network ---------------------------------------------------------
    poly_wgs84, city_wgs84 = load_study_area(o.boundary, o.area, o.buffer_m)
    ox.settings.useful_tags_way = list(set(ox.settings.useful_tags_way + EXTRA_TAGS))
    download_time = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    print(f"Downloading OSM network (unsimplified, {download_time}) ...")
    G = ox.graph_from_polygon(poly_wgs84, simplify=False, retain_all=False, custom_filter=HIGHWAY_FILTER)
    print(f"  nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

    # --- bus-route way ids (for the LTS) ------------------------------------------------------
    ys = [d['y'] for _, d in G.nodes(data=True)]
    xs = [d['x'] for _, d in G.nodes(data=True)]
    cache = o.bus_cache or os.path.join(os.path.dirname(os.path.abspath(o.boundary)),
                                        f'bus_route_tiles_{city["key"]}.json')
    bus_way_ids = fetch_bus_route_ways(min(ys), min(xs), max(ys), max(xs), city['bus_tiles'], cache)

    # --- edges inside the municipality (French 30 km/h default) ----------------------------------
    shapely.prepare(city_wgs84)
    nx_ = {n: (d['x'], d['y']) for n, d in G.nodes(data=True)}

    bike_ms = o.bike_kmh / 3.6
    contraflow_new = []
    for u, v, k, data in G.edges(keys=True, data=True):
        highway = data.get('highway')
        oneway = _is_oneway(data)
        osmid = data.get('osmid')
        id_list = osmid if isinstance(osmid, list) else [osmid]
        on_bus = any((i is not None) and (int(i) in bus_way_ids) for i in id_list)
        in_city = bool(shapely.contains_xy(city_wgs84, (nx_[u][0] + nx_[v][0]) / 2, (nx_[u][1] + nx_[v][1]) / 2))

        lanes_src = 'tag' if data.get('lanes') is not None else 'default'
        lanes = parse_lanes(data.get('lanes'), highway, oneway)
        lanes_dir = lanes_per_direction(data, highway, lanes, oneway)
        speed, speed_src = parse_speed(data.get('maxspeed'), highway, lanes_dir, city['speed_rules'], in_city)

        drv = is_driveable(data)
        bike = is_bike_allowed(data)
        length = float(data.get('length', 0.0))

        data['driveable'] = drv
        data['bike_allowed'] = bike
        data['on_bus_route'] = on_bus
        data['speed'] = speed
        data['maxspeed_source'] = speed_src
        data['lanes'] = lanes
        data['lanes_dir'] = lanes_dir
        data['lanes_source'] = lanes_src
        data['contraflow'] = False
        data['t_car'] = round(length / (speed * o.car_factor / 3.6), 2) if drv else None
        data['t_bike'] = round(length / bike_ms, 2) if bike else None
        if bike:
            bclass = get_bicycle_class(data)
            data['bicycle_class'] = bclass
            data['lts'] = get_lts(bclass, speed, lanes, highway, on_bus)
        else:
            data['bicycle_class'] = None
            data['lts'] = None
        data['route_type'] = get_route_type(drv, bike)
        if bike and oneway and bike_contraflow_allowed(data) and not G.has_edge(v, u):
            contraflow_new.append((u, v, dict(data)))

    for u, v, d in contraflow_new:
        d.update({'driveable': False, 'contraflow': True, 't_car': None, 'route_type': 'bike_only',
                  'reversed': not bool(_first(d.get('reversed')) in (True, 'True'))})
        G.add_edge(v, u, **d)
    print(f"  contraflow bike edges added: {len(contraflow_new)}")

    ox.save_graphml(G, path)
    print(f"  GraphML written: {path}")

    # --- Neo4j ---------------------------------------------------------------------------------
    app.import_graphml(o.file_name)
    app.set_label()
    app.rename_junction_id()
    app.set_location()
    finish(app)
    app.close()
    print(f"Execution time: {time.time() - start_time:.2f} seconds")


if __name__ == '__main__':
    main()
