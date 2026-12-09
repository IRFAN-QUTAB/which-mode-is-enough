"""
figures.py  -  step 13: all figures and tables
==============================================

Reads the results of access_model.py (run -> Results/access, hourly -> Results/access_hourly) and
validation.py cars (Results/validation), plus the graph cache, and writes the figures and tables
of the paper (styles modelled on Rhoads et al. 2023, Plaza-Herrera & Mercade-Aloy 2025,
Campanelli et al. 2026, Schumann et al. 2026, Yu & Higgins 2024, Larsson et al. 2022, Canestrini &
Giannopoulos 2025).  Nothing is recomputed except population-weighted summaries; no Neo4j access.
The same figures are made for both cities (--city), so they can be put side by side.

Figures (PNG 300 dpi + PDF) in <out>/figures:
  F1_study_area             municipality + 4 km buffer, districts, services, transit stops; sidewalk inset
  F2_method                 multilayer graph and label rule (schematic)
  F3_rq1_sidewalk_vs_road   services reachable on foot: road network vs walking network, and difference
  F4_rq2_label_map          minimum sufficient mode per sidewalk node + population shares
  F5_services_by_mode       services reachable within 15 min, one panel per mode
  F6_rq3_realism            realism penalty: residents whose label changes per constraint
  F7_ecdf_services          population-weighted ECDF of minutes to each service by mode
  F8_rq4_elderly            label map for residents 65+ (no cycling) + all vs 65+ by district
  F9_districts              population density vs % walking-sufficient by district
  F10_validation            cars per 1,000 residents vs walking sufficiency (census sections)
  F11_sensitivity           label shares across scenarios and thresholds
  F12_time_of_day           transit- and car-dependent shares by hour (all residents and 65+)
Tables (CSV + LaTeX) in <out>/tables:
  T1_services, T2_parameters, T3_labels_all_vs_65, T4_coverage_by_service, T5_realism,
  T6_districts, T7_validation

Colours: one colour-blind-safe palette for the five labels in every figure (walking-sufficient
#009E73, cycling #56B4E9, transit #E69F00, car #D55E00, underserved #8E44AD); every figure also
has a legend and the numbers are in the tables.

Example:
  python figures.py --city barcelona --results ".../Results" --cache ".../Data/access_cache" ^
     -b ".../Data/population/BCN_UNITATS_ADM/0301100100_UNITATS_ADM_POLIGONS.json"
  (--access / --hourly / --validation point to other result folders; default <results>/access,
   <results>/access_hourly, <results>/validation)
"""

import argparse
import datetime as dt
import os

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

import config
from access_model import SERVICES, MODES, LABELS, labels as label_fn   # same label rule as the model

COL = dict(zip(LABELS, ['#009E73', '#56B4E9', '#E69F00', '#D55E00', '#8E44AD']))
MODE_COL = {'walk': '#009E73', 'bike': '#56B4E9', 'transit': '#E69F00', 'car': '#D55E00'}
MODE_NAME = {'walk': 'Walk', 'bike': 'Bike (LTS ≤ 2)', 'transit': 'Public transport', 'car': 'Car'}
SHORT = {'walking-sufficient': 'Walking', 'cycling-dependent': 'Cycling', 'transit-dependent': 'Transit',
         'car-dependent': 'Car', 'underserved': 'Underserved'}
SERV_NAME = {'social_services': 'Social services', 'library': 'Library', 'cap': 'Primary-care clinic',
             'secondary_school': 'Secondary school', 'elderly_day_centre': 'Elderly day centre',
             'primary_school': 'Primary school', 'pre_kindergarten': 'Pre-kindergarten',
             'metro_tram_stop': 'Metro/tram stop', 'supermarket': 'Supermarket', 'pharmacy': 'Pharmacy',
             'bus_stop': 'Bus stop'}
RHOADS = {'social_services': 37, 'library': 40, 'cap': 55, 'secondary_school': 105, 'elderly_day_centre': 146,
          'primary_school': 163, 'pre_kindergarten': 230, 'metro_tram_stop': 374, 'supermarket': 456,
          'pharmacy': 1015, 'bus_stop': 2104}
INK, MUTED, GRID = '#222222', '#666666', '#DDDDDD'

# what differs between the cities in the figures and tables
CITY = {
    'barcelona': dict(title='Barcelona municipality', inset='central Barcelona', inset_xy=(430600, 4582200),
                      stops='Transit stops (GTFS)', poi_city='Services, Open Data BCN',
                      poi_buffer='Services in buffer, OSM', district_size=6,
                      cars_label='Private cars per 1,000 residents', gtfs='GTFS', tomtom='TomTom 2025',
                      t1_caption='The 11 services: sources and counts (Rhoads et al. 2023, Table S1, for comparison).',
                      t7_caption='Spearman correlation between private cars per 1,000 residents and access '
                                 'metrics (census sections).'),
    'paris': dict(title='Paris', inset='central Paris', inset_latlon=(48.8584, 2.3470),          # Chatelet
                  stops='Transit stops (GTFS, IDFM)', poi_city='Services in Paris',
                  poi_buffer='Services in the 4 km buffer', district_size=5,
                  cars_label='Cars per 1,000 residents (census)', gtfs='GTFS IDFM', tomtom='TomTom 2025 (Paris)',
                  t1_caption='The 11 services in Paris: sources and counts.',
                  t7_caption='Spearman correlation between cars per 1,000 residents (INSEE census) and access '
                             'metrics (IRIS).'),
}
SRC_PARIS = {'bpe': 'INSEE BPE 2025', 'finess': 'FINESS', 'gtfs': 'GTFS (IDFM)', 'csv': 'Ville de Paris (list)'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
                     'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})


# ============================================================================
#  HELPERS
# ============================================================================

def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)
    print(f"  figure {name}")


def table(df, out, name, caption):
    df.to_csv(os.path.join(out, f'{name}.csv'), index=False)
    cols = list(df.columns)
    lines = ['\\begin{table}[ht]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{tab:{name}}}',
             '\\begin{tabular}{' + 'l' * 1 + 'r' * (len(cols) - 1) + '}', '\\toprule',
             ' & '.join(str(c).replace('_', ' ').replace('%', '\\%') for c in cols) + ' \\\\', '\\midrule']
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                cells.append(f'{v:,.1f}' if abs(v) >= 1 or v == 0 else f'{v:.3f}')
            else:
                cells.append(str(v).replace('%', '\\%').replace('_', ' ').replace('&', '\\&'))
        lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(os.path.join(out, f'{name}.tex'), 'w', encoding='utf-8').write('\n'.join(lines))
    print(f"  table  {name}")


def utm(lat, lon):
    g = gpd.GeoSeries(gpd.points_from_xy(np.asarray(lon, float), np.asarray(lat, float)), crs=4326).to_crs(25831)
    return g.x.values, g.y.values


def scalebar(ax, x0, y0, km=2, dy=250):
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=INK, lw=2, solid_capstyle='butt', zorder=20)
    ax.text(x0 + km * 500, y0 + dy, f'{km} km', ha='center', va='bottom', fontsize=7, color=INK, zorder=20,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))


def north(ax, x, y, h=1200):
    ax.annotate('N', xy=(x, y + h), xytext=(x, y), ha='center', va='top', fontsize=8, color=INK,
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=1), zorder=20)


def base_map(ax, B, buffer=False):
    if buffer:
        gpd.GeoSeries([B['area']]).plot(ax=ax, facecolor='#F4F4F4', edgecolor='#BBBBBB', lw=0.4, ls='--')
    gpd.GeoSeries([B['city']]).plot(ax=ax, facecolor='#ECECEC', edgecolor='none')
    B['districts'].boundary.plot(ax=ax, color='#FFFFFF', lw=0.8, zorder=3)
    gpd.GeoSeries([B['city']]).boundary.plot(ax=ax, color='#999999', lw=0.6, zorder=3)
    ax.set_axis_off()
    ax.set_aspect('equal')


def district_labels(ax, B, size=6):
    for r in B['districts'].itertuples():
        p = r.geometry.representative_point()
        ax.text(p.x, p.y, r.NOM, fontsize=size, color=INK, ha='center', va='center', zorder=21,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))


def frame_city(ax, B, pad=600):
    x0, y0, x1, y1 = B['city'].bounds
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    return x0, y0, x1, y1


def node_map(ax, B, xy, values, colors, s=1.6, order=None):
    base_map(ax, B)
    idx = np.arange(len(values)) if order is None else order
    ax.scatter(xy[0][idx], xy[1][idx], c=[colors[v] for v in np.asarray(values)[idx]], s=s, lw=0, zorder=5,
               rasterized=True)
    x0, y0, x1, y1 = frame_city(ax, B)
    scalebar(ax, x0 + 200, y0 + 200)
    north(ax, x1 - 300, y1 - 1600)


def shares(lab_names, w):
    w = np.asarray(w, float)
    return {l: 100 * w[np.asarray(lab_names) == l].sum() / w.sum() for l in LABELS}


def nobike_labels(min_df, T=15):
    M = {m: min_df[[f'{m}_{s}' for s in SERVICES]].values for m in MODES}
    M['bike'] = np.full_like(M['bike'], np.nan)
    lab, _ = label_fn(M, T)
    return np.array([LABELS[i] for i in lab])


# ============================================================================
#  LOAD
# ============================================================================

def load(o):
    D = {}
    rd = lambda f: pd.read_csv(os.path.join(o.access, f))
    D['min_main'] = rd('minutes_main.csv.gz')
    D['lab_main'] = rd('labels_main.csv.gz')
    for k in ['drop_sidewalk', 'elderly']:
        D[f'min_{k}'] = rd(f'minutes_{k}.csv.gz')
        D[f'lab_{k}'] = rd(f'labels_{k}.csv.gz')
    D['summary'] = rd('summary.csv')
    D['decomp'] = rd('decomposition.csv')
    hp = os.path.join(o.hourly, 'hourly_summary.csv')
    D['hourly'] = pd.read_csv(hp) if os.path.exists(hp) else None
    vp = o.validation
    D['val_sec'] = pd.read_csv(os.path.join(vp, 'validation_sections.csv')) if os.path.exists(
        os.path.join(vp, 'validation_sections.csv')) else None
    D['val_stats'] = pd.read_csv(os.path.join(vp, 'validation_stats.csv')) if D['val_sec'] is not None else None

    C = o.cache
    sw = pd.read_pickle(os.path.join(C, 'sw.pkl')).reset_index(drop=True)
    D['sw'] = sw
    D['sw_xy'] = utm(sw.lat, sw.lon)
    walk = pd.read_pickle(os.path.join(C, 'walk.pkl'))
    pos = {v: i for i, v in enumerate(sw['id'])}
    a = walk['a'].map(pos).values
    b = walk['b'].map(pos).values
    keep = a < b
    D['walk_seg'] = np.stack([np.c_[D['sw_xy'][0][a[keep]], D['sw_xy'][1][a[keep]]],
                              np.c_[D['sw_xy'][0][b[keep]], D['sw_xy'][1][b[keep]]]], axis=1)
    poi = pd.read_pickle(os.path.join(C, 'poi.pkl'))
    pxy = pd.read_pickle(os.path.join(C, 'poi_xy.pkl'))
    poi = poi.join(pxy, on='id')
    poi['x'], poi['y'] = utm(poi.lat, poi.lon)
    D['poi'] = poi
    ts = pd.read_pickle(os.path.join(C, 'ts_0809.pkl'))
    ts['x'], ts['y'] = utm(ts.lat, ts.lon)
    D['ts'] = ts

    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    adm = adm.to_crs(25831)
    city = adm[adm['TIPUS_UA'] == 'TERME'].geometry.union_all()
    dist = adm[adm['TIPUS_UA'] == 'DISTRICTE'][['DISTRICTE', 'NOM', 'geometry']].copy()
    dist['district'] = dist['DISTRICTE'].astype(int)
    D['B'] = dict(city=city, area=city.buffer(4000), districts=dist)
    # order rows of results like the cache
    for k in [k for k in D if k.startswith(('min_', 'lab_'))]:
        D[k] = D[k].set_index('sw_id').reindex(sw['id']).reset_index()
    return D


# ============================================================================
#  FIGURES
# ============================================================================

def f1(D, out, city):
    C = CITY[city]
    B, poi, ts = D['B'], D['poi'], D['ts']
    fig = plt.figure(figsize=(7.2, 4.4))
    ax = fig.add_axes([0, 0, 0.62, 1])
    base_map(ax, B, buffer=True)
    gpd.GeoSeries([B['area']]).boundary.plot(ax=ax, color='#BBBBBB', lw=0.5, ls='--')
    ax.scatter(ts.x, ts.y, s=0.8, c='#9E9E9E', lw=0, zorder=4, label=C['stops'])
    inside = poi[poi.city == True]
    ax.scatter(inside.x, inside.y, s=1.2, c='#0B5394', lw=0, zorder=5, label=C['poi_city'])
    buf = poi[poi.src == 'osm'] if city == 'barcelona' else poi[poi.city != True]
    ax.scatter(buf.x, buf.y, s=1.2, c='#B45F06', lw=0, zorder=5, label=C['poi_buffer'])
    district_labels(ax, B, size=C['district_size'])
    x0, y0, x1, y1 = B['area'].bounds
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    scalebar(ax, x0 + 800, y0 + 800, km=4)
    north(ax, x1 - 1200, y1 - 3200)
    ax.legend(loc='upper left', frameon=False, markerscale=5)
    ax.set_title(f"(a) Study area: {C['title']} and 4 km buffer", loc='left')
    ax2 = fig.add_axes([0.64, 0.1, 0.36, 0.8])
    if 'inset_xy' in C:
        cx, cy = C['inset_xy']
    else:
        cx, cy = utm([C['inset_latlon'][0]], [C['inset_latlon'][1]])
        cx, cy = float(cx[0]), float(cy[0])
    seg = D['walk_seg']
    m = (np.abs(seg[:, 0, 0] - cx) < 900) & (np.abs(seg[:, 0, 1] - cy) < 900)
    ax2.add_collection(LineCollection(seg[m], colors='#333333', linewidths=0.5))
    ax2.set_xlim(cx - 800, cx + 800); ax2.set_ylim(cy - 800, cy + 800)
    ax2.set_aspect('equal'); ax2.set_xticks([]); ax2.set_yticks([])
    for s in ax2.spines.values():
        s.set_visible(True); s.set_color('#999999')
    scalebar(ax2, cx - 750, cy - 760, km=0.5, dy=40)
    ax2.set_title(f"(b) Sidewalk network (Rhoads et al.),\n{C['inset']}", loc='left')
    save(fig, out, 'F1_study_area')


def f2(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_axis_off()
    layers = [(4.6, 'Transit layer', 'TransitStop, RouteStop\nBOARD (half-headway wait), RIDE, ALIGHT', '#FCE9C8'),
              (2.9, 'Sidewalk layer', 'SidewalkNode (residents), WALK\nTobler slope speed; 11 services via NEAR_WALK', '#D7F0E7'),
              (1.2, 'Road layer', 'RoadJunction, ROUTE\nbike LTS ≤ 2 (+slope), car t × (1+congestion) + parking', '#DCEBF7')]
    for y, t, d, c in layers:
        ax.add_patch(FancyBboxPatch((0.2, y - 0.6), 5.6, 1.2, boxstyle='round,pad=0.02', fc=c, ec='#999999', lw=0.6))
        ax.text(0.4, y + 0.3, t, fontsize=8, weight='bold', color=INK, va='center')
        ax.text(0.4, y - 0.2, d, fontsize=6.5, color=INK, va='center')
    for (y0, y1, t) in [(3.5, 4.0, 'ACCESS'), (1.8, 2.3, 'INTERLAYER')]:
        ax.add_patch(FancyArrowPatch((4.9, y0), (4.9, y1), arrowstyle='<|-|>', mutation_scale=8, color=MUTED))
        ax.text(5.0, (y0 + y1) / 2, t, fontsize=6.5, color=MUTED, va='center')
    steps = ['Walk enough?', 'Low-stress bike?', 'Public transport?', 'Car?']
    labs = ['walking-sufficient', 'cycling-dependent', 'transit-dependent', 'car-dependent']
    ax.text(6.3, 5.6, 'Minimum sufficient mode\n(all 11 services within 15 min)', fontsize=7.5, weight='bold', color=INK)
    for i, (s, l) in enumerate(zip(steps, labs)):
        y = 4.7 - i * 1.0
        ax.add_patch(FancyBboxPatch((6.3, y - 0.3), 1.6, 0.6, boxstyle='round,pad=0.02', fc='white', ec='#999999', lw=0.6))
        ax.text(7.1, y, s, fontsize=6.5, ha='center', va='center', color=INK)
        ax.add_patch(FancyArrowPatch((7.9, y), (8.3, y), arrowstyle='-|>', mutation_scale=7, color=MUTED))
        ax.text(8.35, y, 'yes → ' + SHORT[l], fontsize=6.5, va='center', color=COL[l], weight='bold')
        if i < 3:
            ax.add_patch(FancyArrowPatch((7.1, y - 0.3), (7.1, y - 0.7), arrowstyle='-|>', mutation_scale=7, color=MUTED))
            ax.text(7.18, y - 0.5, 'no', fontsize=6, color=MUTED, va='center')
    ax.add_patch(FancyArrowPatch((7.1, 1.4), (7.1, 1.1), arrowstyle='-|>', mutation_scale=7, color=MUTED))
    ax.text(7.18, 1.25, 'no', fontsize=6, color=MUTED, va='center')
    ax.text(7.1, 0.92, 'Underserved', fontsize=6.5, ha='center', color=COL['underserved'], weight='bold')
    ax.text(0.2, 0.15, 'Origins: sidewalk nodes with census-section population. Multi-source Dijkstra from all '
                       'facilities of each service; vehicle used at most once (walk → vehicle → walk).',
            fontsize=6.3, color=MUTED)
    save(fig, out, 'F2_method')


def f3(D, out):
    B, xy = D['B'], D['sw_xy']
    road = D['lab_drop_sidewalk']['n_walk_T15'].values
    side = D['lab_main']['n_walk_T15'].values
    diff = side - road
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    cmap = plt.get_cmap('Greens', 12)
    for ax, v, t in [(axs[0], road, '(a) Road-network walking'), (axs[1], side, '(b) Walking network')]:
        base_map(ax, B)
        sc = ax.scatter(xy[0], xy[1], c=v, cmap=cmap, vmin=-0.5, vmax=11.5, s=1.2, lw=0, zorder=5, rasterized=True)
        frame_city(ax, B); ax.set_title(t, loc='left')
    cb = fig.colorbar(sc, ax=axs[:2], orientation='horizontal', fraction=0.05, pad=0.02, ticks=range(0, 12))
    cb.set_label('Services reachable on foot in 15 min (of 11)')
    ax = axs[2]
    base_map(ax, B)
    cm = matplotlib.colors.ListedColormap(['#B2182B', '#EF8A62', '#D9D9D9', '#67A9CF'])
    bins = np.digitize(diff, [-2.5, -0.5, 0.5])
    ax.scatter(xy[0], xy[1], c=bins, cmap=cm, vmin=-0.5, vmax=3.5, s=1.2, lw=0, zorder=5, rasterized=True)
    x0, y0, x1, y1 = frame_city(ax, B)
    scalebar(ax, x0 + 200, y0 + 200)
    ax.set_title('(c) Walking network − road network', loc='left')
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cm.colors, ['≤ −3 services', '−1 to −2', 'no change', 'more'])],
              loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6)
    save(fig, out, 'F3_rq1_sidewalk_vs_road')


def f4(D, out):
    B, xy = D['B'], D['sw_xy']
    lab = D['lab_main']['label_T15'].values
    w = D['lab_main']['population'].values
    order = np.argsort([LABELS.index(l) for l in lab])          # rarer labels drawn on top
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = fig.add_axes([0, 0, 0.66, 1])
    node_map(ax, B, xy, lab, COL, s=2.0, order=order)
    district_labels(ax, B)
    ax.set_title('(a) Minimum sufficient mode to reach all 11 services within 15 min', loc='left')
    ax2 = fig.add_axes([0.77, 0.25, 0.21, 0.5])
    sh = shares(lab, w)
    y = np.arange(5)[::-1]
    ax2.barh(y, [sh[l] for l in LABELS], color=[COL[l] for l in LABELS], height=0.7)
    for yi, l in zip(y, LABELS):
        ax2.text(sh[l] + 1.5, yi, f'{sh[l]:.1f} %', va='center', fontsize=7, color=INK)
    ax2.set_yticks(y); ax2.set_yticklabels([SHORT[l] for l in LABELS])
    ax2.set_xlim(0, 115); ax2.set_xlabel('% of residents')
    ax2.set_title('(b) Residents', loc='left')
    ax2.grid(axis='x', color=GRID, lw=0.5); ax2.set_axisbelow(True)
    save(fig, out, 'F4_rq2_label_map')


def f5(D, out):
    B, xy = D['B'], D['sw_xy']
    lm = D['lab_main']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0), gridspec_kw=dict(wspace=0.02, hspace=0.08))
    cmap = plt.get_cmap('viridis', 12)
    for ax, m in zip(axs.ravel(), MODES):
        base_map(ax, B)
        sc = ax.scatter(xy[0], xy[1], c=lm[f'n_{m}_T15'], cmap=cmap, vmin=-0.5, vmax=11.5, s=1.4, lw=0,
                        zorder=5, rasterized=True)
        frame_city(ax, B)
        full = 100 * lm.population[lm[f'n_{m}_T15'] == 11].sum() / lm.population.sum()
        ax.set_title(f'{MODE_NAME[m]}: {full:.1f} % reach all 11', loc='left')
    cb = fig.colorbar(sc, ax=axs, orientation='horizontal', fraction=0.03, pad=0.02, ticks=range(12))
    cb.set_label('Services reachable within 15 min (of 11)')
    save(fig, out, 'F5_services_by_mode')


def f6(D, out):
    d = D['decomp'].copy()
    cons = ['sidewalk', 'slope', 'lts', 'wait', 'carc']
    nice = {'sidewalk': 'Sidewalk network', 'slope': 'Terrain slope', 'lts': 'Low-stress cycling (LTS ≤ 2)',
            'wait': 'Transit waiting time', 'carc': 'Car congestion + parking'}
    one = [d.loc[d.step == f'apparent + {c}', 'residents_label_worse'].values[0] / 1000 for c in cons]
    allb = [d.loc[d.step == f'main - {c}', 'residents_label_better'].values[0] / 1000 for c in cons]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.75))
    ax = axs[0]
    y = np.arange(len(cons))[::-1]
    xmax = max(one + allb)
    ax.set_xlim(0, xmax * 1.15)
    ax.barh(y + 0.18, one, height=0.34, color='#4D4D4D', label='added alone to the "apparent" case')
    ax.barh(y - 0.18, allb, height=0.34, color='#A6A6A6', label='removed from the realistic case')
    for yi, a, b in zip(y, one, allb):
        ax.text(a + 0.02 * xmax, yi + 0.18, f'{a:.0f}k', va='center', fontsize=6.5, color=INK)
        ax.text(b + 0.02 * xmax, yi - 0.18, f'{b:.0f}k', va='center', fontsize=6.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([nice[c] for c in cons])
    ax.set_xlabel('Residents whose label changes (thousands)')
    ax.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.25))
    ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title('(a) Effect of each realistic constraint', loc='left')
    ax = axs[1]
    rows = [('Apparent', 'apparent (no constraint)')] + [('+ ' + nice[c].split(' (')[0].lower(), f'apparent + {c}') for c in cons] + \
           [('Realistic', 'main (all constraints)')]
    yy = np.arange(len(rows))[::-1]
    for yi, (n, s) in zip(yy, rows):
        r = d[d.step == s].iloc[0]
        left = 0
        for l in LABELS:
            ax.barh(yi, r[l], left=left, color=COL[l], height=0.7, edgecolor='white', lw=0.5)
            left += r[l]
    ax.set_yticks(yy); ax.set_yticklabels([n for n, _ in rows], fontsize=6.5)
    ax.set_xlim(60, 100); ax.set_xlabel('% of residents (axis from 60 %)')
    ax.legend(handles=[Patch(color=COL[l], label=SHORT[l]) for l in LABELS], ncol=3, frameon=False,
              fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.25))
    ax.set_title('(b) Label shares', loc='left')
    save(fig, out, 'F6_rq3_realism')


def f7(D, out):
    mm, w = D['min_main'], D['lab_main']['population'].values
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.4), sharex=True, sharey=True)
    for ax, s in zip(axs.ravel(), SERVICES):
        for m in MODES:
            v = mm[f'{m}_{s}'].values
            v = np.where(np.isnan(v), 99, v)
            o = np.argsort(v)
            cw = np.cumsum(w[o]) / w.sum() * 100
            ax.plot(v[o], cw, color=MODE_COL[m], lw=1.2)
        ax.axvline(15, color=MUTED, lw=0.6, ls='--')
        ax.set_xlim(0, 30); ax.set_ylim(0, 101)
        ax.set_title(SERV_NAME[s], fontsize=7)
        ax.grid(color=GRID, lw=0.4)
    ax = axs.ravel()[-1]
    ax.set_axis_off()
    ax.legend(handles=[Line2D([0], [0], color=MODE_COL[m], lw=1.5, label=MODE_NAME[m]) for m in MODES],
              loc='center', frameon=False)
    for a in axs[-1]:
        a.set_xlabel('Minutes')
    for a in axs[:, 0]:
        a.set_ylabel('% of residents')
    save(fig, out, 'F7_ecdf_services')


def f8(D, out):
    B, xy = D['B'], D['sw_xy']
    lab = nobike_labels(D['min_elderly'])
    p65 = D['lab_elderly']['pop65'].values
    order = np.argsort([LABELS.index(l) for l in lab])
    fig = plt.figure(figsize=(7.2, 4.2))
    ax = fig.add_axes([0, 0, 0.55, 1])
    node_map(ax, B, xy, lab, COL, s=1.6, order=order)
    ax.set_title('(a) Residents 65+, walking 2.7 km/h, no cycling', loc='left')
    ax2 = fig.add_axes([0.62, 0.12, 0.37, 0.76])
    dist = D['lab_main']['district'].values
    allab = D['lab_main']['label_T15'].values
    pop = D['lab_main']['population'].values
    names = D['B']['districts'].set_index('district')['NOM']
    rows = []
    for dd in sorted(pd.unique(dist[~pd.isna(dist)])):
        m = dist == dd
        rows.append((names.get(int(dd), str(dd)), shares(allab[m], pop[m]), shares(lab[m], p65[m])))
    y = np.arange(len(rows))[::-1]
    for yi, (n, a, e) in zip(y, rows):
        for off, sh in [(0.2, a), (-0.2, e)]:
            left = 0
            for l in LABELS:
                ax2.barh(yi + off, sh[l], left=left, height=0.36, color=COL[l], edgecolor='white', lw=0.3)
                left += sh[l]
    ax2.set_yticks(y); ax2.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax2.set_xlabel('% of residents (upper bar: all; lower bar: 65+)')
    ax2.set_xlim(0, 100)
    ax2.legend(handles=[Patch(color=COL[l], label=SHORT[l]) for l in LABELS], ncol=3, frameon=False, fontsize=6,
               loc='upper center', bbox_to_anchor=(0.5, -0.12))
    ax2.set_title('(b) All residents vs 65+ by district', loc='left')
    save(fig, out, 'F8_rq4_elderly')


def f9(D, out):
    lm = D['lab_main']
    dist = D['B']['districts'].copy()
    dist['area'] = dist.geometry.area / 1e6
    rows = []
    for r in dist.itertuples():
        m = lm.district == r.district
        p = lm.population[m].sum()
        ws = 100 * lm.population[m & (lm.label_T15 == 'walking-sufficient')].sum() / p
        rows.append((r.NOM, p / r.area, ws))
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for n, x, yv in rows:
        ax.scatter(x, yv, s=28, color=COL['walking-sufficient'], edgecolor='white', lw=1, zorder=3)
        off = {'Nou Barris': (-5, -2), 'Sant Andreu': (4, 3)}.get(n, (4, 2))
        ax.annotate(n, (x, yv), xytext=off, textcoords='offset points', fontsize=6.5, color=INK,
                    ha='right' if off[0] < 0 else 'left')
    ax.set_xlabel('Population density (residents per km²)')
    ax.set_ylabel('% walking-sufficient (T = 15 min)')
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, out, 'F9_districts')


def f10(D, out, city='barcelona'):
    v = D['val_sec']
    if v is None:
        print("  (F10 skipped: run validation.py cars first)")
        return
    st = D['val_stats']
    r = st[(st.cars == 'cars_per_1000') & (st.metric == 'walk_suff_pct')].iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    ax.scatter(v.walk_suff_pct, v.cars_per_1000, s=v.residents / 400, color='#4D4D4D', alpha=0.45, lw=0)
    ax.set_xlabel('% residents walking-sufficient (census section)')
    ax.set_ylabel(CITY[city]['cars_label'])
    ax.text(0.02, 0.97, f"Spearman ρ = {r.spearman_rho:.2f} (p < 0.001)\ncontrolling for density ρ = "
                        f"{r.partial_rho_density:.2f}\nn = {int(r.n_sections)} sections",
            transform=ax.transAxes, va='top', fontsize=6.5, color=INK, zorder=10,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.85))
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title('(a) Census sections', loc='left')
    ax = axs[1]
    groups = [('< 50 %', v[v.walk_suff_pct < 50]), ('50–95 %', v[(v.walk_suff_pct >= 50) & (v.walk_suff_pct < 95)]),
              ('≥ 95 %', v[v.walk_suff_pct >= 95])]
    names = [f'{n}\n(n={len(g)})' for n, g in groups]
    kw = dict(patch_artist=True, showfliers=False, widths=0.5, medianprops=dict(color=INK))
    try:
        bp = ax.boxplot([g.cars_per_1000 for _, g in groups], tick_labels=names, **kw)    # matplotlib >= 3.9
    except TypeError:
        bp = ax.boxplot([g.cars_per_1000 for _, g in groups], labels=names, **kw)
    for b in bp['boxes']:
        b.set_facecolor('#D9D9D9'); b.set_edgecolor(MUTED)
    ax.set_xlabel('Share of residents walking-sufficient')
    ax.set_ylabel(CITY[city]['cars_label'])
    ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title('(b) Groups of sections', loc='left')
    save(fig, out, 'F10_validation')


def f11(D, out):
    s = D['summary']
    order = ['main', 'apparent', 'drop_sidewalk', 'drop_slope', 'drop_lts', 'drop_wait', 'drop_carc',
             'sidewalk_only', 'nofill',
             'nobuffer', 'bike12', 'bike16', 'park0', 'park10', 'park15', 'freeflow']
    nice = {'main': 'Realistic (main)', 'apparent': 'Apparent (no constraint)', 'drop_sidewalk': '– sidewalks',
            'drop_slope': '– slope', 'drop_lts': '– LTS filter', 'drop_wait': '– transit waiting',
            'drop_carc': '– car congestion/parking', 'sidewalk_only': 'No OSM pedestrian ways',
            'nofill': 'Sidewalk layer only (no OSM ways)',
            'nobuffer': 'No services outside the city', 'bike12': 'Bike 12 km/h', 'bike16': 'Bike 16.4 km/h',
            'park0': 'Parking 0 min', 'park10': 'Parking 10 min', 'park15': 'Parking 15 min',
            'freeflow': 'Car free-flow'}
    order = [x for x in order if x in set(s.scenario)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.2), sharey=True)
    for ax, T in zip(axs, (10, 15, 20)):
        t = s[(s.threshold == T)].set_index('scenario')
        y = np.arange(len(order))[::-1]
        for yi, sc in zip(y, order):
            left = 0
            for l in LABELS:
                ax.barh(yi, t.loc[sc, l], left=left, color=COL[l], height=0.75, edgecolor='white', lw=0.3)
                left += t.loc[sc, l]
        ax.set_title(f'T = {T} min', loc='left')
        ax.set_xlim(0, 100)
        ax.set_yticks(y); ax.set_yticklabels([nice[x] for x in order], fontsize=6.5)
        ax.set_xlabel('% of residents')
    axs[1].legend(handles=[Patch(color=COL[l], label=SHORT[l]) for l in LABELS], ncol=5, frameon=False,
                  fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    save(fig, out, 'F11_sensitivity')


def f12(D, out):
    h = D['hourly']
    if h is None:
        print("  (F12 skipped: run access_model.py hourly first)")
        return
    t = h[h.threshold == 15]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, scen, title in [(axs[0], 'main', '(a) All residents'), (axs[1], 'elderly_nobike', '(b) Residents 65+, no cycling')]:
        d = t[t.scenario == scen].sort_values('hour')
        for l in ['transit-dependent', 'car-dependent']:
            ax.plot(d.hour, d[l], color=COL[l], lw=2, marker='o', ms=3, label=SHORT[l] + '-dependent')
        ax.set_xticks(range(7, 23, 2)); ax.set_xticklabels([f'{x:02d}:00' for x in range(7, 23, 2)], rotation=45)
        ax.set_ylabel('% of residents')
        ax.set_ylim(0, None)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(title, loc='left')
    axs[0].legend(frameon=False)
    save(fig, out, 'F12_time_of_day')


# ============================================================================
#  TABLES
# ============================================================================

def tables(D, out, city, cong):
    C = CITY[city]
    poi = D['poi']
    rows = []
    for s in SERVICES:
        x = poi[poi.type == s]
        if city == 'paris':
            rows.append(dict(service=SERV_NAME[s],
                             source=', '.join(sorted(SRC_PARIS.get(v, v) for v in x.src.unique())),
                             city=int((x.city == True).sum()), buffer=int((x.city != True).sum())))
        else:
            rows.append(dict(service=SERV_NAME[s], source_city='GTFS' if 'stop' in s else 'Open Data BCN',
                             city=int((x.city == True).sum()), buffer=int((x.city != True).sum()),
                             rhoads_2023=RHOADS[s]))
    table(pd.DataFrame(rows), out, 'T1_services', C['t1_caption'])

    day = dt.datetime.strptime(config.get(city)['date'], '%Y%m%d')
    day = f"Thu {day.day} {day:%b %Y}"

    par = [('Walking speed (adults / 65+)', '1.4 m/s / 0.75 m/s', 'Rhoads et al. 2023; Plaza-Herrera & Mercade-Aloy 2025'),
           ('Walking network', 'sidewalks + OSM pedestrian ways (no steps for 65+); OSM roads where no sidewalk data',
            'Rhoads et al. 2023; OpenStreetMap'),
           ('Slope effect on walking', 'Tobler hiking function, scaled to flat speed', 'Rahman et al. 2026'),
           ('Cycling speed', '15 km/h (sensitivity 12 / 16.4)', 'Knap et al. 2023; Williams et al. 2024; Fink et al. 2024'),
           ('Slope effect on cycling', '-1.44 km/h per % up, +0.86 per % down (cap 5 %), push if slower than walking',
            'Parkin & Rotheram 2010; Canestrini & Giannopoulos 2025'),
           ('Low-stress cycling', 'LTS <= 2', 'Williams et al. 2024; Capasso Da Silva et al. 2020'),
           ('Bike unlock / lock', '30 s + 30 s', 'Fink et al. 2024'),
           ('Transit waiting', f"half headway, {C['gtfs']}, {day}", 'Canestrini & Giannopoulos 2025'),
           ('Car speed', f'speed limit x (1 + congestion); {cong:.3f} (08-09)', f"Campanelli et al. 2026; {C['tomtom']}"),
           ('Parking time', '5 min (sensitivity 0 / 10 / 15)', 'Fink et al. 2024; Campanelli et al. 2026'),
           ('Snapping', 'nearest node, distance walked', 'Rhoads et al. 2023; Fink et al. 2024; Lai et al. 2026'),
           ('Threshold', '15 min (sensitivity 10 / 20)', 'Moreno et al. 2021; Staricco 2022')]
    table(pd.DataFrame(par, columns=['parameter', 'value', 'reference']), out, 'T2_parameters',
          f"Model parameters ({config.get(city)['name']}).")

    s = D['summary']
    rows = []
    for sc, name in [('main', 'All residents'), ('elderly_nobike', '65+, no cycling'), ('elderly', '65+, cycling allowed')]:
        for T in (10, 15, 20):
            r = s[(s.scenario == sc) & (s.threshold == T)]
            if len(r):
                d = dict(group=name, threshold_min=T)
                d.update({SHORT[l]: round(float(r.iloc[0][l]), 1) for l in LABELS})
                rows.append(d)
    table(pd.DataFrame(rows), out, 'T3_labels_all_vs_65', 'Minimum sufficient mode: share of residents (%).')

    mm, w = D['min_main'], D['lab_main']['population'].values
    rows = []
    for sv in SERVICES:
        d = dict(service=SERV_NAME[sv])
        for m in MODES:
            d[MODE_NAME[m]] = round(100 * w[(mm[f'{m}_{sv}'] <= 15).values].sum() / w.sum(), 1)
        rows.append(d)
    table(pd.DataFrame(rows), out, 'T4_coverage_by_service', 'Residents reaching each service within 15 min (%).')

    d = D['decomp'].copy()
    keep = ['step'] + LABELS + ['residents_label_worse', 'residents_label_better']
    d = d[keep].rename(columns=SHORT)
    for c in ['residents_label_worse', 'residents_label_better']:
        d[c] = d[c].round(0)
    table(d.round(2), out, 'T5_realism', 'Realism decomposition (T = 15 min).')

    lm = D['lab_main']
    lab65 = nobike_labels(D['min_elderly'])
    names = D['B']['districts'].set_index('district')['NOM']
    rows = []
    for dd in sorted(pd.unique(lm.district.dropna())):
        m = (lm.district == dd).values
        a = shares(lm.label_T15.values[m], lm.population.values[m])
        e = shares(lab65[m], D['lab_elderly']['pop65'].values[m])
        rows.append(dict(district=names.get(int(dd), str(dd)), residents=round(lm.population.values[m].sum()),
                         walking_all=round(a['walking-sufficient'], 1), cycling_all=round(a['cycling-dependent'], 1),
                         car_or_under_all=round(a['car-dependent'] + a['underserved'], 1),
                         walking_65=round(e['walking-sufficient'], 1), transit_65=round(e['transit-dependent'], 1),
                         car_or_under_65=round(e['car-dependent'] + e['underserved'], 1)))
    table(pd.DataFrame(rows).sort_values('walking_all', ascending=False), out, 'T6_districts',
          'Labels by district: all residents and residents 65+ (no cycling), %.')

    if D['val_stats'] is not None:
        st = D['val_stats'][D['val_stats'].cars == 'cars_per_1000'].copy()
        for c in ['p_value', 'partial_p']:
            st[c] = st[c].map(lambda x: f'{x:.1e}')
        for c in ['spearman_rho', 'partial_rho_density']:
            st[c] = st[c].round(3)
        table(st, out, 'T7_validation', C['t7_caption'])


def main():
    ap = argparse.ArgumentParser(description='Figures and tables.')
    config.add_city_arg(ap)
    ap.add_argument('--results', required=True, help='<city folder>/Results')
    ap.add_argument('--cache', required=True, help='Data/access_cache')
    ap.add_argument('--boundary', '-b', required=True, help='administrative units (TERME, DISTRICTE), EPSG:25831')
    ap.add_argument('--access', default=None, help='default <results>/access')
    ap.add_argument('--hourly', default=None, help='default <results>/access_hourly')
    ap.add_argument('--validation', default=None, help='default <results>/validation')
    ap.add_argument('--cong', type=float, default=None, help='congestion shown in T2 (default: config.py, morning)')
    ap.add_argument('--out', default=None, help='default <results> (sub-folders figures and tables)')
    o = ap.parse_args()
    o.access = o.access or os.path.join(o.results, 'access')
    o.hourly = o.hourly or os.path.join(o.results, 'access_hourly')
    o.validation = o.validation or os.path.join(o.results, 'validation')
    cong = o.cong if o.cong is not None else config.get(o.city)['cong_morning']
    out = o.out or o.results
    fo, to = os.path.join(out, 'figures'), os.path.join(out, 'tables')
    os.makedirs(fo, exist_ok=True)
    os.makedirs(to, exist_ok=True)
    print("Loading results ...")
    D = load(o)
    print("Figures:")
    f1(D, fo, o.city); f2(fo); f3(D, fo); f4(D, fo); f5(D, fo); f6(D, fo); f7(D, fo)
    f8(D, fo); f9(D, fo); f10(D, fo, o.city); f11(D, fo); f12(D, fo)
    print("Tables:")
    tables(D, to, o.city, cong)
    print(f"\nSaved in {fo} and {to}")


if __name__ == '__main__':
    main()
