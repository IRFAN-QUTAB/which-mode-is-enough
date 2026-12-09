"""
graph_sidewalks.py  -  step 3: walking layer from the sidewalk network (Rhoads et al. 2023)
=========================================================================================

Imports the sidewalk network of Rhoads, Sole-Ribalta & Borge-Holthoefer (OSF
doi:10.17605/OSF.IO/94TDC, "Sidewalk networks: 10 cities") into the SAME Neo4j database as the
road layer (graph_roads.py).  The road layer is not modified; only new nodes and relationships
are added.

  (:SidewalkNode {sw_id, lat, lon, location, component, in_lcc})
      one node per sidewalk node that has at least one edge; in_lcc = largest component.
  (:SidewalkNode)-[:WALK {length, width, edge_type, t_walk}]->(:SidewalkNode)
      both directions; edge_type = sidewalk / crosswalk / pedestrian_path;
      t_walk = length / walking speed (default 1.4 m/s).
  (:SidewalkNode)-[:INTERLAYER {distance, t_walk}]-(:RoadJunction)   (both directions)
      each sidewalk node linked to its nearest junction with a car- or bike-usable edge
      (links longer than --max_link_m, default 50 m, are not created).

Source folder (-s): the city folder of the data set, coordinates in EPSG:25831
  barcelona  .../Data/sidewalk/data/barcelona
  paris      .../Data/prepared/sidewalk_25831   (made by prepare_paris.py inputs)
  text/node_metadata.txt, text/edgelist_length.txt, text/edgelist_width.txt, shp/edges/edges.shp

Example:
  python graph_sidewalks.py -n neo4j://localhost:7687 -u neo4j -p <password> -s ".../Data/sidewalk/data/barcelona"
"""

import argparse
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from neo4j import GraphDatabase

BATCH = 5000


# ============================================================================
#  READ SOURCE DATA
# ============================================================================

def read_sidewalk(folder):
    t = os.path.join(folder, 'text')
    md = pd.read_csv(os.path.join(t, 'node_metadata.txt'), sep=';', header=None,
                     usecols=[0, 1], names=['x', 'y'])
    md['sw_id'] = np.arange(1, len(md) + 1)          # row i  ->  node id i+1

    el = pd.read_csv(os.path.join(t, 'edgelist_length.txt'), sep=r'\s+', header=None,
                     names=['a', 'b', 'length'])
    el = el[el.a != el.b]                            # drop self-loops
    el['lo'] = np.minimum(el.a, el.b)
    el['hi'] = np.maximum(el.a, el.b)
    und = el.drop_duplicates(['lo', 'hi'])[['lo', 'hi', 'length']].copy()

    wf = os.path.join(t, 'edgelist_width.txt')
    if os.path.exists(wf):
        w = pd.read_csv(wf, sep=r'\s+', header=None, names=['a', 'b', 'width'])
        w['lo'] = np.minimum(w.a, w.b)
        w['hi'] = np.maximum(w.a, w.b)
        w = w.drop_duplicates(['lo', 'hi'])[['lo', 'hi', 'width']]
        und = und.merge(w, on=['lo', 'hi'], how='left')
    else:
        und['width'] = -1.0
    und['width'] = und['width'].fillna(-1.0)

    # edge type from the shapefile (only rows with exactly two node ids)
    und['edge_type'] = 'sidewalk'
    shp = os.path.join(folder, 'shp', 'edges', 'edges.shp')
    if os.path.exists(shp):
        es = gpd.read_file(shp, ignore_geometry=True)
        es = es[es['to_from'].fillna('').str.count(',') == 1].copy()
        ab = es['to_from'].str.split(',', expand=True).astype(int)
        es['lo'] = np.minimum(ab[0], ab[1])
        es['hi'] = np.maximum(ab[0], ab[1])
        es['etype'] = np.where(es['isCW'].astype(int) == 1, 'crosswalk',
                               np.where(es['ped'].astype(int) == 1, 'pedestrian_path', 'sidewalk'))
        es = es.drop_duplicates(['lo', 'hi'])[['lo', 'hi', 'etype']]
        und = und.merge(es, on=['lo', 'hi'], how='left')
        und['edge_type'] = und['etype'].fillna('sidewalk')
        und = und.drop(columns='etype')

    # keep only nodes that have edges
    used = np.unique(np.concatenate([und.lo.values, und.hi.values]))
    nodes = md[md.sw_id.isin(used)].copy()

    # connected components (union-find)
    idx = {v: i for i, v in enumerate(nodes.sw_id.values)}
    parent = np.arange(len(idx))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(und.lo.values, und.hi.values):
        ra, rb = find(idx[a]), find(idx[b])
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(idx))])
    nodes['component'] = roots
    lcc = pd.Series(roots).value_counts().idxmax()
    nodes['in_lcc'] = roots == lcc

    # coordinates EPSG:25831 -> WGS84
    g = gpd.GeoSeries(gpd.points_from_xy(nodes.x, nodes.y), crs=25831).to_crs(4326)
    nodes['lon'] = g.x.values
    nodes['lat'] = g.y.values
    return nodes, und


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
            return list(s.run(q, **p))

    def write_batches(self, q, rows, label):
        t0 = time.time()
        for i in range(0, len(rows), BATCH):
            with self.driver.session() as s:
                s.execute_write(lambda tx: tx.run(q, rows=rows[i:i + BATCH]).consume())
        print(f"  {label}: {len(rows)} written ({time.time() - t0:.0f} s)")


Q_NODES = """
UNWIND $rows AS r
CREATE (n:SidewalkNode {sw_id: r.sw_id, lat: r.lat, lon: r.lon,
                        location: point({latitude: r.lat, longitude: r.lon}),
                        component: r.component, in_lcc: r.in_lcc})
"""

Q_EDGES = """
UNWIND $rows AS r
MATCH (a:SidewalkNode {sw_id: r.a}), (b:SidewalkNode {sw_id: r.b})
CREATE (a)-[:WALK {length: r.length, width: r.width, edge_type: r.edge_type, t_walk: r.t}]->(b)
CREATE (b)-[:WALK {length: r.length, width: r.width, edge_type: r.edge_type, t_walk: r.t}]->(a)
"""

Q_JUNCTIONS = """
MATCH (j:RoadJunction)
WHERE EXISTS { (j)-[r:ROUTE]-() WHERE r.driveable = true OR r.bike_allowed = true }
RETURN j.osmnode_id AS jid, j.lat AS lat, j.lon AS lon
"""

Q_LINKS = """
UNWIND $rows AS r
MATCH (s:SidewalkNode {sw_id: r.sw_id}), (j:RoadJunction {osmnode_id: r.jid})
CREATE (s)-[:INTERLAYER {distance: r.d, t_walk: r.t}]->(j)
CREATE (j)-[:INTERLAYER {distance: r.d, t_walk: r.t}]->(s)
"""


def main():
    ap = argparse.ArgumentParser(description='Import the sidewalk network as walking layer.')
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--sidewalk', '-s', required=True, help='sidewalk data folder of the city (EPSG:25831)')
    ap.add_argument('--walk_ms', type=float, default=1.4, help='walking speed m/s (default 1.4)')
    ap.add_argument('--max_link_m', type=float, default=50.0,
                    help='max distance sidewalk node -> road junction link (default 50 m)')
    ap.add_argument('--force', action='store_true', help='run even if SidewalkNode nodes exist')
    o = ap.parse_args()
    t_start = time.time()

    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)

    # --- safety checks -----------------------------------------------------------
    n_rj = app.run("MATCH (n:RoadJunction) RETURN count(n) AS c")[0]['c']
    if n_rj == 0:
        app.close()
        raise SystemExit("No RoadJunction nodes found. Run graph_roads.py first.")
    n_sw = app.run("MATCH (n:SidewalkNode) RETURN count(n) AS c")[0]['c']
    if n_sw > 0 and not o.force:
        app.close()
        raise SystemExit(f"{n_sw} SidewalkNode nodes already exist. Delete them first "
                         f"(MATCH (n:SidewalkNode) DETACH DELETE n) or use --force.")

    # --- read sidewalk data ------------------------------------------------------
    print("Reading sidewalk network ...")
    nodes, edges = read_sidewalk(o.sidewalk)
    print(f"  nodes with edges: {len(nodes)}, undirected edges: {len(edges)}, "
          f"total length: {edges.length.sum() / 1000:.1f} km")
    print(f"  largest connected component: {nodes.in_lcc.mean() * 100:.1f} % of nodes")
    print("  edge types (km): " + ", ".join(
        f"{k} {v / 1000:.1f}" for k, v in edges.groupby('edge_type').length.sum().items()))

    # --- indexes first (fast MATCH by sw_id) -------------------------------------
    app.run("CREATE INDEX IF NOT EXISTS FOR (n:SidewalkNode) ON (n.sw_id)")
    app.run("CREATE POINT INDEX IF NOT EXISTS FOR (n:SidewalkNode) ON (n.location)")
    app.run("CALL db.awaitIndexes(300)")

    # --- write nodes and WALK edges ---------------------------------------------
    print("Writing to Neo4j ...")
    node_rows = [dict(sw_id=int(r.sw_id), lat=float(r.lat), lon=float(r.lon),
                      component=int(r.component), in_lcc=bool(r.in_lcc))
                 for r in nodes.itertuples()]
    app.write_batches(Q_NODES, node_rows, 'SidewalkNode')

    edge_rows = [dict(a=int(r.lo), b=int(r.hi), length=float(r.length), width=float(r.width),
                      edge_type=str(r.edge_type), t=round(float(r.length) / o.walk_ms, 2))
                 for r in edges.itertuples()]
    app.write_batches(Q_EDGES, edge_rows, 'WALK edges (x2 directions)')

    # --- link sidewalk nodes to nearest bike/car road junction --------------------
    print("Linking sidewalk nodes to road junctions ...")
    jx = pd.DataFrame([r.data() for r in app.run(Q_JUNCTIONS)])
    jg = gpd.GeoDataFrame(jx, geometry=gpd.points_from_xy(jx.lon, jx.lat), crs=4326).to_crs(25831)
    sg = gpd.GeoDataFrame(nodes[['sw_id']].copy(),
                          geometry=gpd.points_from_xy(nodes.x, nodes.y), crs=25831)
    near = gpd.sjoin_nearest(sg, jg[['geometry']], how='inner',
                             max_distance=o.max_link_m, distance_col='d')
    near = near.sort_values('d').drop_duplicates('sw_id')
    # junction id taken from the Neo4j result itself, so its type (string or
    # integer) is exactly what is stored in Neo4j
    jid_list = jx['jid'].tolist()
    link_rows = [dict(sw_id=int(r.sw_id), jid=jid_list[int(r.index_right)],
                      d=round(float(r.d), 2), t=round(float(r.d) / o.walk_ms, 2))
                 for r in near.itertuples()]
    app.write_batches(Q_LINKS, link_rows, 'INTERLAYER links (x2 directions)')
    no_link = len(nodes) - len(link_rows)
    print(f"  link distance: median {near.d.median():.1f} m, 95th pct {near.d.quantile(0.95):.1f} m")
    print(f"  sidewalk nodes without a road junction within {o.max_link_m:.0f} m: {no_link}")

    # --- final check ----------------------------------------------------------------
    r = app.run("""
        MATCH (n:SidewalkNode) WITH count(n) AS nodes
        MATCH ()-[w:WALK]->() WITH nodes, count(w) AS walk
        MATCH ()-[l:INTERLAYER]->() RETURN nodes, walk, count(l) AS links
    """)[0]
    print("\n=== Walking layer in Neo4j ===")
    print(f"  SidewalkNode : {r['nodes']}")
    print(f"  WALK         : {r['walk']}  (= 2 x undirected edges)")
    print(f"  INTERLAYER   : {r['links']}  (= 2 x links)")
    app.close()
    print(f"Execution time: {time.time() - t_start:.1f} s")


if __name__ == '__main__':
    main()
