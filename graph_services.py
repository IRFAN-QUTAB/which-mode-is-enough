"""
graph_services.py  -  step 7: the 11 everyday services as POIs (Rhoads et al. 2023 bundle)
==========================================================================================

Imports the service bundle of Rhoads, Sole-Ribalta & Borge-Holthoefer (2023, CEUS 100:101936,
Table S1) as (:POI) nodes and links every POI to the walking, bike and car layers.  Existing
nodes are not modified; all writes are batched.

Services and sources (--city):
  barcelona  inside the municipality: Open Data BCN (the source used by Rhoads):
               social_services (Centres de serveis socials), library (Biblioteques municipals),
               cap (CAPs), secondary_school (public "Institut ..."), elderly_day_centre
               (Centres de dia gent gran), primary_school (public "Escola ..."),
               pre_kindergarten (0-3), supermarket (Cens comercial 2024 "Autoservei /
               Supermercat", active), pharmacy
             in the buffer (no Open Data BCN there): the same types from OpenStreetMap
  paris      one definition per service for city AND buffer: INSEE BPE 2025 (library F307,
             cap D265 = general practitioner (BPE 2025 code; D201 before 2024), public colleges /
             lycees C201 C301 C302, public primary schools C108 C109, 0-3 childcare D502 D509,
             supermarket B104 B105 B201, pharmacy D307, social_services D506 centres sociaux),
             and FINESS category 207 (centre de jour pour personnes agees) for elderly day care.
             Sensitivity options: --cap_codes D108,D113 (centres de sante), --elderly_cats 207,500
             (adds EHPAD), --social file (Ville de Paris CASVP / SSP list inside Paris)
  both       metro_tram_stop and bus_stop from the transit layer already in Neo4j

Graph:
  (:POI {poi_id, poi_type, name, source, in_city, stop_key, lat, lon, location})
  (:POI)-[:NEAR_WALK {distance, t_walk}]->(:SidewalkNode)   nearest node within --walk_max_m
  (:POI)-[:NEAR_BIKE {distance, t_walk}]->(:RoadJunction)   nearest junction with a bike edge
  (:POI)-[:NEAR_CAR  {distance, t_walk}]->(:RoadJunction)   nearest junction with a car edge
                                                           (no motorway / trunk)
  The snapping distance is walked at 1.4 m/s.

Input files (-s):
  barcelona  opendatabcn_*.csv (serveis-socials, biblioteques, sanitat, educacio, centres-dia)
             and 241021_censcomercialbcn_opendata_2024_v5.csv
  paris      BPE25 (zip / csv / parquet) and the FINESS establishments file (geolocated);
             coordonnees-ssp-et-casvp.geojson only with --social file

Example:
  python graph_services.py --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> ^
     -s ".../Data/services" -b ".../0301100100_UNITATS_ADM_POLIGONS.json"
"""

import argparse
import glob
import os
import re
import time
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from neo4j import GraphDatabase

import config

BATCH = 1000


WALK_MS = 1.4


TYPES = ['social_services', 'library', 'cap', 'secondary_school', 'elderly_day_centre',
         'primary_school', 'pre_kindergarten', 'metro_tram_stop', 'supermarket',
         'pharmacy', 'bus_stop']                      # order of Rhoads Table S1



# ============================================================================
#  BARCELONA: OPEN DATA BCN (municipality) + OPENSTREETMAP (buffer)
# ============================================================================

F_SOCIAL = 'opendatabcn_serveis-socials_centres-serveis-socials.csv'


F_LIB = 'opendatabcn_cultura_biblioteques-i-museus.csv'


F_HEALTH = 'opendatabcn_llista-equipaments_sanitat-csv.csv'


F_EDU = 'opendatabcn_llista-equipaments_educacio-csv.csv'


F_ELDERLY = 'opendatabcn_serveis-socials_centres-dia-gent-gran.csv'


F_CENSUS = '241021_censcomercialbcn_opendata_2024_v5.csv'


def read_equip(folder, fname):
    """Open Data BCN equipment list (UTF-16): one row per (equipment, filter)."""
    d = pd.read_csv(os.path.join(folder, fname), encoding='utf-16', dtype=str)
    d['register_id'] = d['register_id'].str.replace('\ufeff', '', regex=False).str.strip()
    d['name'] = d['name'].fillna('').str.replace(r'\s+', ' ', regex=True).str.strip()
    return d


def pick(d, category, ptype, name_ok=None):
    x = d[d['secondary_filters_name'] == category].drop_duplicates('register_id')
    if name_ok is not None:
        x = x[x['name'].apply(name_ok)]
    return pd.DataFrame({'poi_id': 'BCN|' + ptype + '|' + x['register_id'],
                         'poi_type': ptype, 'name': x['name'],
                         'lat': x['geo_epgs_4326_lat'].astype(float),
                         'lon': x['geo_epgs_4326_lon'].astype(float),
                         'source': 'opendatabcn'})


def lib_ok(n):
    return bool(re.match(r'^Biblioteca \S', n)) and not n.startswith('Biblioteca i Arxiu')


def primary_ok(n):
    return bool(re.match(r'^(Escola|Institut Escola) ', n)) and not n.startswith('Escola Pia')


def secondary_ok(n):
    return bool(re.match(r"^(Institut|Secció d'Institut) ", n)) and not n.startswith('Institut Superior')


def load_bcn(folder):
    soc = read_equip(folder, F_SOCIAL)
    lib = read_equip(folder, F_LIB)
    san = read_equip(folder, F_HEALTH)
    edu = read_equip(folder, F_EDU)
    eld = read_equip(folder, F_ELDERLY)
    parts = [
        pick(soc, 'Centres de serveis socials', 'social_services'),
        pick(lib, 'Biblioteques municipals', 'library', lib_ok),
        pick(san, 'CAPs', 'cap'),
        pick(edu, 'Educació secundària', 'secondary_school', secondary_ok),
        pick(eld, 'Centres de dia gent gran', 'elderly_day_centre'),
        pick(edu, 'Educació primària', 'primary_school', primary_ok),
        pick(edu, 'Ensenyament infantil (0-3 anys)', 'pre_kindergarten'),
        pick(san, 'Farmàcies', 'pharmacy'),
    ]
    c = pd.read_csv(os.path.join(folder, F_CENSUS), encoding='utf-8-sig', dtype=str,
                    usecols=['ID_Global', 'Nom_Principal_Activitat', 'Nom_Activitat',
                             'Nom_Local', 'Latitud', 'Longitud'])
    c = c[(c['Nom_Activitat'] == 'Autoservei / Supermercat') &
          (c['Nom_Principal_Activitat'] == 'Actiu')].drop_duplicates('ID_Global')
    parts.append(pd.DataFrame({'poi_id': 'BCN|supermarket|' + c['ID_Global'],
                               'poi_type': 'supermarket', 'name': c['Nom_Local'].fillna(''),
                               'lat': c['Latitud'].astype(float), 'lon': c['Longitud'].astype(float),
                               'source': 'opendatabcn'}))
    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=['lat', 'lon'])
    return out


RX_CAP = re.compile(r"\bCAP\b|\bABS\b|\bEAP\b|Atenci[oó]n? Prim[aà]ria", re.I)


RX_SOCIAL = re.compile(r"Serveis Socials|Servicios Sociales", re.I)


RX_DAY = re.compile(r"Centre de Dia|Centro de D[ií]a", re.I)


RX_PRIM = re.compile(r"^(Escola|Institut Escola|CEIP|Escuela) ")


RX_SEC = re.compile(r"^(Institut|IES|INS|Secció d'Institut|Instituto) ")


RX_NOT_SCHOOL = re.compile(r"Pia\b|Bressol|Adults|Idiomes|M[uú]sica|Dansa|Conducci|Superior|Universit", re.I)


def classify_osm(tags):
    """Return the list of service types an OSM element belongs to."""
    a = tags.get('amenity', '')
    n = re.sub(r'\s+', ' ', tags.get('name', '')).strip()
    out = []
    if a == 'pharmacy':
        out.append('pharmacy')
    if a == 'library':
        out.append('library')
    if (a in ('clinic', 'doctors') or tags.get('healthcare') == 'centre') and RX_CAP.search(n):
        out.append('cap')
    if RX_SOCIAL.search(n):
        out.append('social_services')
    sf_for = tags.get('social_facility:for', '')
    if (a == 'social_facility' and tags.get('social_facility') == 'day_care' and 'senior' in sf_for) or \
       (RX_DAY.search(n) and (sf_for == '' or 'senior' in sf_for)):
        out.append('elderly_day_centre')
    if a == 'school' and not RX_NOT_SCHOOL.search(n):
        if RX_PRIM.match(n):
            out.append('primary_school')
        if RX_SEC.match(n):
            out.append('secondary_school')
    if a in ('kindergarten', 'childcare'):
        out.append('pre_kindergarten')
    if tags.get('shop') == 'supermarket':
        out.append('supermarket')
    return out


def osm_elements_to_pois(elements):
    rows = []
    for el in elements:
        tags = el.get('tags') or {}
        if 'lat' in el:
            lat, lon = el['lat'], el['lon']
        elif 'center' in el:
            lat, lon = el['center']['lat'], el['center']['lon']
        else:
            continue
        for t in classify_osm(tags):
            rows.append(dict(poi_id=f"OSM|{t}|{el['type'][0]}{el['id']}", poi_type=t,
                             name=tags.get('name', ''), lat=float(lat), lon=float(lon), source='osm'))
    return pd.DataFrame(rows, columns=['poi_id', 'poi_type', 'name', 'lat', 'lon', 'source'])


def fetch_osm(south, west, north, east, n_tiles=4, wait_s=10):
    """Download candidate service elements in n_tiles x n_tiles tiles; each tile
    is retried every wait_s seconds on three Overpass servers until it succeeds
    (same scheme as the bus-route download in Create Graph BCN.py).  An answer
    with an Overpass 'remark' (timeout / memory error, sent with HTTP 200) is
    incomplete and counts as a failure."""
    headers = {'Accept': 'application/json', 'User-Agent': 'UrbanNetworkAnalysis/1.0'}
    servers = ["https://overpass-api.de/api/interpreter",
               "https://overpass.kumi.systems/api/interpreter",
               "https://overpass.private.coffee/api/interpreter"]
    dlat = (north - south) / n_tiles
    dlon = (east - west) / n_tiles
    elements = {}
    total, done = n_tiles * n_tiles, 0
    for i in range(n_tiles):
        for j in range(n_tiles):
            bbox = (f'{south + i * dlat},{west + j * dlon},'
                    f'{south + (i + 1) * dlat},{west + (j + 1) * dlon}')
            query = (f'[out:json][timeout:120];('
                     f'nwr["amenity"~"^(pharmacy|library|clinic|doctors|social_facility|school|kindergarten|childcare)$"]({bbox});'
                     f'nwr["healthcare"="centre"]({bbox});'
                     f'nwr["shop"="supermarket"]({bbox});'
                     f'nwr["name"~"Serveis Socials|Servicios Sociales|Centre de Dia|Centro de D",i]({bbox});'
                     f');out center tags;')
            attempt = 0
            while True:
                attempt += 1
                ok = False
                for url in servers:
                    try:
                        resp = requests.get(url, params={'data': query}, headers=headers, timeout=150)
                        resp.raise_for_status()
                        data = resp.json()
                        # Overpass reports a timeout / out-of-memory with HTTP 200 and a
                        # 'remark' field; the elements are then incomplete -> retry the tile
                        if data.get('remark'):
                            raise RuntimeError('incomplete answer: ' + str(data['remark'])[:80])
                        for el in data.get('elements', []):
                            elements[(el['type'], el['id'])] = el     # tiles overlap at edges
                        ok = True
                        break
                    except Exception as e:
                        reason = str(e) if isinstance(e, RuntimeError) else type(e).__name__
                        print(f"  tile {done + 1}/{total} try {attempt}: "
                              f"{url.split('/')[2]} failed ({reason})")
                if ok:
                    break
                time.sleep(wait_s)
            done += 1
            print(f"  OSM services: tile {done}/{total} done, {len(elements)} elements so far")
    return list(elements.values())



# ============================================================================
#  PARIS: INSEE BPE + FINESS + Ville de Paris social services
# ============================================================================

BPE_COLS = ['TYPEQU', 'NOMRS', 'LONGITUDE', 'LATITUDE', 'LAMBERT_X', 'LAMBERT_Y', 'EPSG',
            'QUALITE_XY', 'SECTEUR', 'DEPCOM']


def services_map(cap_codes, social):
    m = {'library': ['F307'], 'cap': cap_codes,
         'secondary_school': ['C201', 'C301', 'C302'], 'primary_school': ['C108', 'C109'],
         'pre_kindergarten': ['D502', 'D509'], 'supermarket': ['B104', 'B105', 'B201'],
         'pharmacy': ['D307']}
    if social == 'bpe':
        m['social_services'] = ['D506']
    return m


PUBLIC_ONLY = {'secondary_school', 'primary_school'}


RX_SPECIALISED = r"DENTAIRE|DENTAL|DENTEGO|ORTHODONT|SMILE|OPH|VISION|OPTIQUE|RADIOLOG|IMAGERIE|AUDITION"


RX_GENERAL = r"MEDIC|MÉDIC|POLYVAL|PLURI|GENERAL|GÉNÉRAL"


def find_file(folder, patterns, what, required=True):
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[-1]
    if required:
        raise SystemExit(f"{what} not found in {folder} (looked for {patterns})")
    return None


def read_bpe(path, zone_wgs, codes):
    """BPE rows with the wanted TYPEQU inside the zone (bbox test, then polygon in caller)."""
    w, s, e, n = zone_wgs
    keep = []
    if path.lower().endswith('.parquet'):
        d = pd.read_parquet(path)
        d.columns = [c.upper() for c in d.columns]
        d['row'] = np.arange(len(d))
        chunks = [d]
    else:
        if path.lower().endswith('.zip'):
            z = zipfile.ZipFile(path)
            name = max([x for x in z.namelist() if x.lower().endswith('.csv')], key=lambda x: z.getinfo(x).file_size)
            opener = lambda: z.open(name)
        else:
            opener = lambda: open(path, 'rb')
        with opener() as f:
            sample = f.read(4_000_000)
        try:
            sample.decode('utf-8')
            enc = 'utf-8'
        except UnicodeDecodeError as ex:
            enc = 'utf-8' if ex.start > len(sample) - 4 else 'latin-1'   # cut in the middle of a character
        head = sample.split(b'\n', 1)[0].decode(enc, errors='replace')
        sep = ';' if head.count(';') > head.count(',') else ','
        cols = [c.strip().strip('"').lstrip('\ufeff') for c in head.strip().split(sep)]
        missing = [c for c in ['TYPEQU', 'NOMRS', 'QUALITE_XY'] if c not in cols]
        if missing or not ({'LONGITUDE', 'LATITUDE'} <= set(cols) or {'LAMBERT_X', 'LAMBERT_Y'} <= set(cols)):
            raise SystemExit(f"Unexpected BPE columns ({missing} missing); first columns: {cols[:20]}")
        use = [c for c in BPE_COLS if c in cols]

        def gen():
            start = 0
            with opener() as f:
                for ch in pd.read_csv(f, sep=sep, dtype=str, usecols=lambda c: c.strip().strip('"').lstrip('\ufeff') in use,
                                      chunksize=500_000, keep_default_na=False, encoding=enc):
                    ch.columns = [c.strip().strip('"').lstrip('\ufeff') for c in ch.columns]
                    ch['row'] = np.arange(start, start + len(ch))
                    start += len(ch)
                    yield ch
        chunks = gen()
    for ch in chunks:
        ch = ch[ch['TYPEQU'].isin(codes)].copy()
        if ch.empty:
            continue
        lon = pd.to_numeric(ch.get('LONGITUDE', pd.Series(index=ch.index, dtype=str)).astype(str).str.replace(',', '.'), errors='coerce')
        lat = pd.to_numeric(ch.get('LATITUDE', pd.Series(index=ch.index, dtype=str)).astype(str).str.replace(',', '.'), errors='coerce')
        if 'LAMBERT_X' in ch.columns and (lon.isna().any()):
            lx = pd.to_numeric(ch['LAMBERT_X'].astype(str).str.replace(',', '.'), errors='coerce')
            ly = pd.to_numeric(ch['LAMBERT_Y'].astype(str).str.replace(',', '.'), errors='coerce')
            ep = ch['EPSG'].astype(str).str.strip() if 'EPSG' in ch.columns else pd.Series('2154', index=ch.index)
            m = lon.isna() & lx.notna() & ly.notna() & ep.isin(['2154', ''])
            if m.any():
                g = gpd.GeoSeries(gpd.points_from_xy(lx[m], ly[m]), crs=2154).to_crs(4326)
                lon[m], lat[m] = g.x.values, g.y.values
        ch['lon'], ch['lat'] = lon, lat
        ch = ch[(ch.lon >= w) & (ch.lon <= e) & (ch.lat >= s) & (ch.lat <= n)]
        keep.append(ch)
    if not keep:
        return pd.DataFrame(columns=BPE_COLS + ['row', 'lon', 'lat'])
    return pd.concat(keep, ignore_index=True)


def find_finess(folder):
    """The FINESS establishments file is the CSV whose lines start with 'structureet' and which also
    has 'geolocalisation' lines (whatever its file name)."""
    for f in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        with open(f, 'rb') as fh:
            head = fh.read(3_000_000).decode('latin-1')
        if 'structureet;' in head and 'geolocalisation;' in open(f, 'rb').read().decode('latin-1')[-3_000_000:]:
            return f
    raise SystemExit(f"FINESS file (establishments, géolocalisés) not found in {folder}")


def read_finess_day_centres(path, cats):
    """FINESS etalab file (checked on the 12 May 2026 extract): 'structureet' lines, field 1 =
    nofinesset, 3 = name, 18 = category code, 19 = category label; 'geolocalisation' lines,
    field 1 = nofinesset, 2/3 = x/y in Lambert-93 (mainland France)."""
    data = open(path, 'rb').read()
    try:
        raw = data.decode('utf-8')
    except UnicodeDecodeError:
        raw = data.decode('latin-1')
    est, geo, lab = {}, {}, {}
    for line in raw.splitlines():
        f = line.split(';')
        if f[0] == 'structureet' and len(f) > 19 and f[18] in cats:
            est[f[1]] = f[3] if f[3] else f[4]
            lab[f[18]] = f[19]
        elif f[0] == 'geolocalisation' and len(f) >= 4:
            try:
                geo[f[1]] = (float(f[2]), float(f[3]))
            except ValueError:
                pass
    if not est:
        raise SystemExit(f"No FINESS establishment of categories {sorted(cats)} in {path}")
    ids = [i for i in est if i in geo]
    print(f"  FINESS categories used: " + '; '.join(f"{k} = {v}" for k, v in sorted(lab.items())))
    print(f"  FINESS: {len(est)} establishments in France, {len(ids)} with coordinates")
    xy = np.array([geo[i] for i in ids])
    g = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=2154).to_crs(4326)
    return pd.DataFrame({'poi_id': ['FINESS|elderly_day_centre|' + i for i in ids],
                         'poi_type': 'elderly_day_centre', 'name': [est[i] for i in ids],
                         'lat': g.y.values, 'lon': g.x.values, 'source': 'finess'})


def read_points(path):
    """Points from a vector file (GeoJSON/GPKG/SHP) or a CSV with lat/lon or geo_point_2d ('lat, lon').
    Returns columns name, lat, lon (WGS84)."""
    if path.lower().endswith('.csv'):
        d = pd.read_csv(path, sep=None, engine='python', dtype=str)
        low = {c.lower(): c for c in d.columns}
        if 'lat' in low and 'lon' in low:
            lat, lon = num(d[low['lat']]), num(d[low['lon']])
        elif 'latitude' in low and 'longitude' in low:
            lat, lon = num(d[low['latitude']]), num(d[low['longitude']])
        elif 'geo_point_2d' in low:
            ll = d[low['geo_point_2d']].astype(str).str.split(',', expand=True)
            lat, lon = num(ll[0]), num(ll[1])
        else:
            raise SystemExit(f"{path}: no lat/lon or geo_point_2d column; columns: {list(d.columns)}")
        g = pd.DataFrame({'lat': lat, 'lon': lon})
    else:
        gg = gpd.read_file(path)
        gg = (gg.set_crs(4326) if gg.crs is None else gg).to_crs(4326)
        pts = gg.geometry.representative_point()
        d = gg.drop(columns='geometry')
        g = pd.DataFrame({'lat': pts.y.values, 'lon': pts.x.values})
    namecol = next((c for c in d.columns if c.lower() in ('name', 'nom', 'libelle', 'nom_etablissement', 'intitule')),
                   None) or next((c for c in d.columns if 'nom' in c.lower() or 'name' in c.lower()), None)
    g['name'] = d[namecol].astype(str).values if namecol else ''
    return g.dropna(subset=['lat', 'lon']).reset_index(drop=True)


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False).str.strip(), errors='coerce')


def make_paris_loader(o, area_25831, city_25831):
    zone_wgs = gpd.GeoSeries([area_25831], crs=25831).to_crs(4326).total_bounds
    shapely.prepare(area_25831)

    def inside(df):
        if df.empty:
            return df
        xy = to_utm(df.lat.values, df.lon.values)
        return df[shapely.contains(area_25831, xy)]

    def load_paris(folder):
        smap = services_map([c.strip() for c in o.cap_codes.split(',') if c.strip()], o.social)
        codes = sorted({c for v in smap.values() for c in v} | ({'D506'} if o.social == 'file' else set()))
        bpe_path = o.bpe or find_file(folder, ['BPE*.parquet', 'BPE*.zip', 'BPE*.csv', 'bpe*.csv'], 'BPE file')
        print(f"  BPE: {bpe_path}")
        b = read_bpe(bpe_path, zone_wgs, codes)
        b = b.dropna(subset=['lat', 'lon'])
        b = inside(b)
        q = b['QUALITE_XY'].astype(str).str.strip()
        print("  BPE geolocation quality in the study area: " +
              ', '.join(f"{k}: {v}" for k, v in q.value_counts().items()) + "  ('M' not used)")
        b = b[q != 'M']
        parts = []
        for ptype, cl in smap.items():
            x = b[b['TYPEQU'].isin(cl)]
            if ptype in PUBLIC_ONLY:
                sec_counts = x['SECTEUR'].astype(str).str.strip().replace('', '(empty)').value_counts().to_dict() \
                    if 'SECTEUR' in x.columns else {}
                print(f"  {ptype}: SECTEUR (1 public, 2 private, 3 private under contract): {sec_counts} -> public kept")
                if 'SECTEUR' not in x.columns or not (x['SECTEUR'].astype(str).str.strip() == '1').any():
                    raise SystemExit(f"{ptype}: no public establishment (SECTEUR = 1) found - check the BPE file")
                x = x[x['SECTEUR'].astype(str).str.strip() == '1']
            if ptype == 'cap' and not o.cap_keep_specialised:
                nm = x['NOMRS'].astype(str).str.upper()
                spec = nm.str.contains(RX_SPECIALISED) & ~nm.str.contains(RX_GENERAL) & (x['TYPEQU'] == 'D108')
                print(f"  cap: {int(spec.sum())} single-specialty centres de santé (dental / eye / imaging) left out, "
                      f"{int((~spec).sum())} kept")
                x = x[~spec]
            for c in cl:
                if not (b['TYPEQU'] == c).any():
                    print(f"  WARNING: BPE code {c} ({ptype}) not found in the study area - check TYPEQU_2025")
            parts.append(pd.DataFrame({'poi_id': 'BPE|' + ptype + '|' + x['row'].astype(str),
                                       'poi_type': ptype, 'name': x['NOMRS'].astype(str),
                                       'lat': x['lat'].astype(float), 'lon': x['lon'].astype(float),
                                       'source': 'bpe'}))
        fin_path = o.finess or find_finess(folder)
        print(f"  FINESS: {fin_path}")
        parts.append(inside(read_finess_day_centres(fin_path, {c.strip() for c in o.elderly_cats.split(',') if c.strip()})))
        if o.social == 'file':
            f = read_points(o.social_file)
            f = inside(f)
            xy = to_utm(f.lat.values, f.lon.values)
            in_city = shapely.contains(city_25831, xy)
            print(f"  social services from {o.social_file}: {len(f)} in the study area ({int(in_city.sum())} in Paris)")
            parts.append(pd.DataFrame({'poi_id': 'FILE|social_services|' + pd.Series(range(len(f))).astype(str).values,
                                       'poi_type': 'social_services', 'name': f['name'].values,
                                       'lat': f['lat'].values, 'lon': f['lon'].values, 'source': 'file'}))
            if o.social_buffer == 'bpe':              # buffer municipalities: centres sociaux (BPE D506)
                x = b[(b['TYPEQU'] == 'D506')]
                if len(x):
                    bx = to_utm(x.lat.values, x.lon.values)
                    x = x[~shapely.contains(city_25831, bx)]
                parts.append(pd.DataFrame({'poi_id': 'BPE|social_services|' + x['row'].astype(str),
                                           'poi_type': 'social_services', 'name': x['NOMRS'].astype(str),
                                           'lat': x['lat'].astype(float), 'lon': x['lon'].astype(float),
                                           'source': 'bpe'}))
        out = pd.concat(parts, ignore_index=True).dropna(subset=['lat', 'lon'])
        print("  services from BPE / FINESS in the study area: " +
              ', '.join(f"{t} {int((out.poi_type == t).sum())}" for t in TYPES if t not in ('metro_tram_stop', 'bus_stop')))
        return out
    return load_paris



# ============================================================================
#  NEAREST-NODE LINKS AND NEO4J
# ============================================================================

def to_utm(lat, lon):
    return gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(25831).values


def nearest_within(poi_xy, node_xy, max_d):
    """For each POI: index of the nearest node and its distance (-1 if none within max_d)."""
    tree = shapely.STRtree(node_xy)
    (pi, ni), dist = tree.query_nearest(poi_xy, max_distance=max_d, return_distance=True,
                                        all_matches=False)
    idx = np.full(len(poi_xy), -1)
    dd = np.full(len(poi_xy), np.nan)
    idx[pi] = ni
    dd[pi] = dist
    return idx, dd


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
        print(f"  {label}: {len(rows)} written in {(len(rows) + BATCH - 1) // BATCH} batches "
              f"({time.time() - t0:.0f} s)")


Q_POI = """UNWIND $rows AS r
CREATE (:POI {poi_id: r.id, poi_type: r.type, name: r.name, source: r.src, in_city: r.city,
              stop_key: r.stop, lat: r.lat, lon: r.lon,
              location: point({latitude: r.lat, longitude: r.lon}),
              geometry: 'POINT(' + toString(r.lat) + ' ' + toString(r.lon) + ')'})"""


Q_WALK = """UNWIND $rows AS r
MATCH (p:POI {poi_id: r.p}), (w:SidewalkNode {sw_id: r.n})
CREATE (p)-[:NEAR_WALK {distance: r.d, t_walk: r.t}]->(w)"""


Q_CAR = """UNWIND $rows AS r
MATCH (p:POI {poi_id: r.p}), (j:RoadJunction {osmnode_id: r.n})
CREATE (p)-[:NEAR_CAR {distance: r.d, t_walk: r.t}]->(j)"""


Q_BIKE = """UNWIND $rows AS r
MATCH (p:POI {poi_id: r.p}), (j:RoadJunction {osmnode_id: r.n})
CREATE (p)-[:NEAR_BIKE {distance: r.d, t_walk: r.t}]->(j)"""


Q_JUNCTIONS = """
MATCH (j:RoadJunction) WHERE j.lat IS NOT NULL AND j.lon IS NOT NULL
RETURN j.osmnode_id AS jid, j.lat AS lat, j.lon AS lon,
       EXISTS { (j)-[r:ROUTE]-() WHERE r.driveable = true
                AND NOT toString(r.highway) CONTAINS 'motorway'
                AND NOT toString(r.highway) CONTAINS 'trunk' } AS drv,
       EXISTS { (j)-[r:ROUTE]-() WHERE r.bike_allowed = true } AS bike
"""



def main():
    ap = argparse.ArgumentParser(description='Import the 11 services as POIs (batched).')
    config.add_city_arg(ap)
    ap.add_argument('--neo4jURL', '-n', required=True)
    ap.add_argument('--neo4juser', '-u', required=True)
    ap.add_argument('--neo4jpwd', '-p', required=True)
    ap.add_argument('--services', '-s', required=True, help='folder with the service files (Data/services)')
    ap.add_argument('--boundary', '-b', required=True, help='administrative units (TERME), EPSG:25831')
    ap.add_argument('--buffer_m', type=float, default=4000, help='same buffer as the road layer')
    ap.add_argument('--walk_max_m', type=float, default=300, help='POI -> sidewalk node max distance')
    ap.add_argument('--report_m', type=float, default=100, help='report POIs snapped farther than this')
    # Paris only
    ap.add_argument('--bpe', default=None, help='Paris: BPE file (default: BPE* in -s)')
    ap.add_argument('--finess', default=None, help='Paris: FINESS establishments file (default: found in -s)')
    ap.add_argument('--cap_codes', default='D265',
                    help='Paris: BPE codes for cap (default D265 general practitioner; sensitivity D108,D113 centres de sante)')
    ap.add_argument('--cap_keep_specialised', action='store_true',
                    help='Paris: keep dental / eye / imaging-only centres de sante (left out by default)')
    ap.add_argument('--elderly_cats', default='207',
                    help='Paris: FINESS categories (default 207 centre de jour pour personnes agees; 500 = EHPAD, not a day centre)')
    ap.add_argument('--social', default='bpe', choices=['bpe', 'file'],
                    help='Paris: BPE D506 centres sociaux in city and buffer (bpe, default: one definition everywhere) '
                         'or the municipal list inside Paris (file, sensitivity)')
    ap.add_argument('--social_file', default=None, help='Paris: coordonnees-ssp-et-casvp file (default: in -s)')
    ap.add_argument('--social_buffer', default='bpe', choices=['bpe', 'none'],
                    help='Paris: centres sociaux (BPE D506) in the buffer municipalities')
    o = ap.parse_args()
    t_start = time.time()

    app = App(o.neo4jURL, o.neo4juser, o.neo4jpwd)
    cnt = app.run("""CALL { MATCH (n:SidewalkNode) RETURN count(n) AS sw }
                     CALL { MATCH (n:TransitStop) RETURN count(n) AS ts }
                     CALL { MATCH (n:POI) RETURN count(n) AS poi }
                     RETURN sw, ts, poi""")[0]
    if cnt['sw'] == 0 or cnt['ts'] == 0:
        app.close()
        raise SystemExit("Run graph_sidewalks.py and graph_transit.py first.")
    if cnt['poi'] > 0:
        app.close()
        raise SystemExit(f"{cnt['poi']} POI nodes already exist. Delete them first:\n"
                         "  MATCH (n:POI) DETACH DELETE n")

    # --- study area ------------------------------------------------------------------
    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    city = adm[adm['TIPUS_UA'] == 'TERME'].to_crs(25831).geometry
    city = city.union_all() if hasattr(city, 'union_all') else city.unary_union
    area = city.buffer(o.buffer_m)
    shapely.prepare(city)
    shapely.prepare(area)

    if o.city == 'paris':
        # --- 1+2. Paris: BPE / FINESS / Ville de Paris for the city AND the buffer --------------
        if o.social == 'file' and not o.social_file:
            o.social_file = find_file(o.services, ['coordonnees-ssp-et-casvp*.geojson', 'coordonnees-ssp-et-casvp*.csv'],
                                      'Paris social services file (coordonnees-ssp-et-casvp.geojson)')
        print("Reading BPE / FINESS / Ville de Paris services ...")
        bcn = make_paris_loader(o, area, city)(o.services)
        osm = bcn.iloc[0:0].copy()
    else:
        # --- 1. Open Data BCN ------------------------------------------------------------
        print("Reading Open Data BCN services ...")
        bcn = load_bcn(o.services)
        # --- 2. OSM in the buffer --------------------------------------------------------------
        print("Downloading OSM services for the buffer ...")
        w, s, e, n = gpd.GeoSeries([area], crs=25831).to_crs(4326).total_bounds
        osm = osm_elements_to_pois(fetch_osm(s, w, n, e))
        oxy = to_utm(osm.lat.values, osm.lon.values) if len(osm) else np.array([])
        if len(osm):
            osm = osm[shapely.contains(area, oxy) & ~shapely.contains(city, oxy)]
        osm = osm.drop_duplicates('poi_id')

    # --- 3. transit stops (already in Neo4j) ---------------------------------------------
    ts = pd.DataFrame(app.run("MATCH (s:TransitStop) RETURN s.stop_key AS k, s.name AS name, "
                              "s.modes AS modes, s.lat AS lat, s.lon AS lon"))
    rows = []
    for r in ts.itertuples():
        m = set(r.modes or [])
        if m & {'metro', 'tram'}:
            rows.append(dict(poi_id='GTFS|metro_tram_stop|' + r.k, poi_type='metro_tram_stop',
                             name=r.name, lat=r.lat, lon=r.lon, source='gtfs', stop_key=r.k))
        if 'bus' in m:
            rows.append(dict(poi_id='GTFS|bus_stop|' + r.k, poi_type='bus_stop',
                             name=r.name, lat=r.lat, lon=r.lon, source='gtfs', stop_key=r.k))
    gt = pd.DataFrame(rows)

    poi = pd.concat([bcn, osm, gt], ignore_index=True)
    poi['stop_key'] = poi.get('stop_key')
    poi['name'] = poi['name'].fillna('').astype(str)
    pxy = to_utm(poi.lat.values, poi.lon.values)
    poi['in_city'] = shapely.contains(city, pxy)
    if poi.poi_id.duplicated().any():
        raise SystemExit(f"Duplicate poi_id: {poi[poi.poi_id.duplicated()].poi_id.head().tolist()}")

    print("\n=== POIs by service (Rhoads Table S1 order) ===")
    print(f"  {'service':20s} {'city':>6s} {'buffer':>7s}   source")
    for t in TYPES:
        x = poi[poi.poi_type == t]
        print(f"  {t:20s} {int(x.in_city.sum()):6d} {int((~x.in_city).sum()):7d}   "
              f"{', '.join(sorted(x.source.unique()))}")
    print(f"  {'TOTAL':20s} {int(poi.in_city.sum()):6d} {int((~poi.in_city).sum()):7d}")

    # --- 4. write POIs -------------------------------------------------------------------------
    print("\nWriting to Neo4j ...")
    for q in ["CREATE INDEX IF NOT EXISTS FOR (n:POI) ON (n.poi_id)",
              "CREATE INDEX IF NOT EXISTS FOR (n:POI) ON (n.poi_type)",
              "CREATE POINT INDEX IF NOT EXISTS FOR (n:POI) ON (n.location)"]:
        app.run(q)
    app.run("CALL db.awaitIndexes(300)")
    app.write(Q_POI, [dict(id=r.poi_id, type=r.poi_type, name=r.name, src=r.source,
                           city=bool(r.in_city), stop=r.stop_key if isinstance(r.stop_key, str) else None,
                           lat=float(r.lat), lon=float(r.lon)) for r in poi.itertuples()], 'POI')

    # --- 5. NEAR_WALK -----------------------------------------------------------------------------
    sw = pd.DataFrame(app.run("MATCH (w:SidewalkNode) RETURN w.sw_id AS sw, w.lat AS lat, w.lon AS lon"))
    sxy = to_utm(sw.lat.values, sw.lon.values)
    idx, dd = nearest_within(pxy, sxy, o.walk_max_m)
    has = idx >= 0
    app.write(Q_WALK, [dict(p=poi.poi_id.iat[i], n=int(sw.sw.iat[idx[i]]), d=round(float(dd[i]), 2),
                            t=round(float(dd[i]) / WALK_MS, 2)) for i in np.where(has)[0]],
              'NEAR_WALK')
    print(f"    distance median {np.nanmedian(dd):.1f} m, 95th pct {np.nanpercentile(dd, 95):.1f} m; "
          f"city POIs without a sidewalk node within {o.walk_max_m:.0f} m: "
          f"{int((~has & poi.in_city.values).sum())}, buffer POIs without: "
          f"{int((~has & ~poi.in_city.values).sum())}")

    # --- 6. NEAR_CAR / NEAR_BIKE --------------------------------------------------------------------
    jx = pd.DataFrame(app.run(Q_JUNCTIONS))
    jid = jx['jid'].tolist()                       # keep the exact type stored in Neo4j
    jxy = to_utm(jx.lat.values, jx.lon.values)
    for name, col, q in [('NEAR_BIKE', 'bike', Q_BIKE), ('NEAR_CAR', 'drv', Q_CAR)]:
        ok = np.where(jx[col].values.astype(bool))[0]
        k, d = nearest_within(pxy, jxy[ok], None)
        app.write(q, [dict(p=poi.poi_id.iat[i], n=jid[ok[k[i]]], d=round(float(d[i]), 2),
                           t=round(float(d[i]) / WALK_MS, 2)) for i in range(len(poi))], name)
        print(f"    distance median {np.median(d):.1f} m, 95th pct {np.percentile(d, 95):.1f} m, "
              f"max {d.max():.0f} m; POIs farther than {o.report_m:.0f} m: {int((d > o.report_m).sum())} "
              f"(city {int(((d > o.report_m) & poi.in_city.values).sum())})")

    # --- final check ----------------------------------------------------------------------------------
    r = app.run("""CALL { MATCH (p:POI) RETURN count(p) AS poi }
                   CALL { MATCH (:POI)-[x:NEAR_WALK]->() RETURN count(x) AS walk }
                   CALL { MATCH (:POI)-[x:NEAR_CAR]->() RETURN count(x) AS car }
                   CALL { MATCH (:POI)-[x:NEAR_BIKE]->() RETURN count(x) AS bike }
                   RETURN poi, walk, car, bike""")[0]
    print("\n=== POI layer in Neo4j ===")
    print(f"  POI       : {r['poi']}")
    print(f"  NEAR_WALK : {r['walk']}")
    print(f"  NEAR_CAR  : {r['car']}")
    print(f"  NEAR_BIKE : {r['bike']}")
    app.close()
    print(f"Execution time: {time.time() - t_start:.1f} s")



if __name__ == '__main__':
    main()
