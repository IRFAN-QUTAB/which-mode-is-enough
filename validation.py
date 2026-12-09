"""
validation.py  -  step 11: external validation with car ownership
=================================================================

Is the modelled need for motorised modes reflected in real behaviour?  Following Schumann et
al. (2026, J. Transport Geography), who relate sustainable-mobility areas to car ownership, the
access results (main scenario, T = 15 min) are compared, per census section, with car ownership.

Sub-commands
------------
  cars    per census section: residents, cars per 1,000 residents, walking-sufficient share
          (walk_suff_pct), not_walk_pct, car-dependent or underserved share (car_dep_pct), mean
          number of services reachable on foot (services_on_foot, population-weighted) and
          density; Spearman correlation of cars with each access metric, partial Spearman
          controlling for density (rank residuals), and three groups of sections
          (< 50 %, 50-95 %, >= 95 % walking-sufficient) with a Kruskal-Wallis test.
            barcelona  private passenger cars ("Turismes", owner "Subjecte Fisic") per section,
                       Open Data BCN 2025_Parc_vehicles_tipus_prop.csv (company cars are
                       registered at company addresses and are excluded; cars_all_per_1000 =
                       sensitivity); residents 2026_pad_mdbas_sexe.csv
            paris      INSEE census "Logement 2022" by IRIS (base-ic-logement-2022):
                       cars = VOIT1 + 2 x VOIT2P (a lower bound), hh_car_pct = % of households
                       with a car (sensitivity); IRIS merged to sections as prepare_paris.py
  income  car ownership modelled with income, household size and share 65+, with spatial
          autocorrelation tested and modelled:
            cars_per_1000 = b0 + b1 access metric + b2 log(income) + b3 log(density)
                            + b4 mean household size + b5 share 65+ (+ error)
          OLS with HC3-robust standard errors (standardised variables -> comparable betas);
          Moran's I of the OLS residuals (k = 6 nearest section centroids, row-standardised,
          999 permutations); spatial error model (maximum likelihood, log|I - lambda W| from the
          eigenvalues of W); partial Spearman controlling for density, income and all controls.
          The access metrics are recomputed per section from labels_main.csv.gz at full
          precision.  Only numpy / pandas / scipy / geopandas are needed.
            barcelona  INE ADRH "Indicadores de renta media y mediana" (province of Barcelona;
                       median income per consumption unit) and "Indicadores demograficos"
                       (table 30904: mean household size, % 65+)
            paris      INSEE Filosofi by IRIS (DISP_MED, the .zip as downloaded) and
                       iris_sections.csv (prepare_paris.py: 65+ share; household size =
                       residents / households from the cars step)

Outputs (--out, default <city folder>/Results/validation)
  cars    validation_sections.csv, validation_stats.csv, validation_groups.csv
  income  income_models.csv, income_moran.csv, income_partial_spearman.csv,
          income_sections_with_covariates.csv

Examples
  python validation.py cars --city barcelona --results ".../Results/access" --cache ".../Data/access_cache" ^
     -b ".../0301100100_UNITATS_ADM_POLIGONS.json" --pop ".../Data/population/2026_pad_mdbas_sexe.csv" ^
     --vehicles ".../Data/Validation/2025_Parc_vehicles_tipus_prop.csv"
  python validation.py income --city barcelona --results ".../Results/access" --cache ".../Data/access_cache" ^
     -b ".../0301100100_UNITATS_ADM_POLIGONS.json" --ine_renta ".../Data/Validation/ine_renta_barcelona.csv" ^
     --ine_demog ".../Data/Validation/ine_demog_barcelona_30904.csv"
"""

import argparse
import io
import os
import re
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import optimize, stats

import config


# ============================================================================
#  shared
# ============================================================================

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


def num_series(s):
    return pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False).str.strip(), errors='coerce')



def partial_spearman_1(x, y, z):
    """Spearman correlation of x and y controlling for z (rank residuals)."""
    rx, ry, rz = (pd.Series(v).rank().values for v in (x, y, z))
    A = np.c_[np.ones(len(rz)), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = stats.pearsonr(ex, ey)
    return r, p


# ============================================================================
#  cars
# ============================================================================

def cars_barcelona(o, out):
    # --- sections ------------------------------------------------------------------
    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    sc = adm[adm['TIPUS_UA'] == 'SEC_CENS'].to_crs(25831).copy()
    sc['sec'] = sc['DISTRICTE'].astype(int) * 1000 + sc['SEC_CENS'].astype(int)
    sc['area_km2'] = sc.geometry.area / 1e6

    # --- node -> section (same rule as population.py) ---------------------------------
    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl'))
    g = gpd.GeoDataFrame(sw[['id']], geometry=gpd.points_from_xy(sw.lon.astype(float), sw.lat.astype(float)),
                         crs=4326).to_crs(25831)
    j = gpd.sjoin(g, sc[['sec', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')]
    sec_of = dict(zip(j['id'], j['sec']))

    lab = pd.read_csv(os.path.join(o.results, 'labels_main.csv.gz'))
    lab['sec'] = lab['sw_id'].map(sec_of)
    lab = lab.dropna(subset=['sec'])
    lab['sec'] = lab['sec'].astype(int)
    w = lab['population']
    lab['ws'] = (lab['label_T15'] == 'walking-sufficient') * w
    lab['cd'] = lab['label_T15'].isin(['car-dependent', 'underserved']) * w
    lab['nw'] = lab['n_walk_T15'] * w
    a = lab.groupby('sec').agg(res_nodes=('population', 'sum'), ws=('ws', 'sum'), cd=('cd', 'sum'), nw=('nw', 'sum'))
    a['walk_suff_pct'] = 100 * a.ws / a.res_nodes
    a['not_walk_pct'] = 100 - a['walk_suff_pct']
    a['car_dep_pct'] = 100 * a.cd / a.res_nodes
    a['services_on_foot'] = a.nw / a.res_nodes

    # --- population and cars ------------------------------------------------------------
    pop = pd.read_csv(o.pop).groupby('Seccio_Censal')['Valor'].sum().rename('residents')
    v = pd.read_csv(o.vehicles)
    v = v[v['Tipus_Vehicles'] == 'Turismes'].copy()
    dd = pd.to_numeric(v['Codi_districte'], errors='coerce')
    ss = pd.to_numeric(v['Seccio_censal'], errors='coerce')
    nc = dd.isna() | ss.isna()                      # 'NC' = address not geocoded to a section
    print(f"Cars without a census section ('NC'): {pd.to_numeric(v.loc[nc, 'Nombre'], errors='coerce').sum():.0f} "
          f"of {pd.to_numeric(v['Nombre'], errors='coerce').sum():.0f} - excluded")
    v = v[~nc].copy()
    v['sec'] = dd[~nc].astype(int) * 1000 + ss[~nc].astype(int)
    v['n'] = pd.to_numeric(v['Nombre'], errors='coerce').fillna(0)
    cars_priv = v[v['Desc_tipus_propietari'] == 'Subjecte Físic'].groupby('sec')['n'].sum()
    cars_all = v.groupby('sec')['n'].sum()

    d = a.join(pop, how='left').join(sc.set_index('sec')['area_km2'], how='left')
    d['cars_private'] = cars_priv.reindex(d.index).fillna(0)
    d['cars_all'] = cars_all.reindex(d.index).fillna(0)
    d['cars_per_1000'] = 1000 * d.cars_private / d.residents
    d['cars_all_per_1000'] = 1000 * d.cars_all / d.residents
    d['density'] = d.residents / d.area_km2
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['cars_per_1000', 'density'])
    d.drop(columns=['ws', 'cd', 'nw']).round(4).to_csv(os.path.join(out, 'validation_sections.csv'))

    print(f"Sections: {len(d)}; residents {d.residents.sum():.0f}; private cars {d.cars_private.sum():.0f} "
          f"({1000 * d.cars_private.sum() / d.residents.sum():.0f} per 1,000 residents)")

    rows = []
    for car_col in ['cars_per_1000', 'cars_all_per_1000']:
        for m in ['walk_suff_pct', 'not_walk_pct', 'car_dep_pct', 'services_on_foot']:
            r, p = stats.spearmanr(d[car_col], d[m])
            rp, pp = partial_spearman_1(d[car_col].values, d[m].values, d['density'].values)
            rows.append(dict(cars=car_col, metric=m, n_sections=len(d), spearman_rho=r, p_value=p,
                             partial_rho_density=rp, partial_p=pp))
    st = pd.DataFrame(rows)
    st.round({'spearman_rho': 4, 'partial_rho_density': 4}).to_csv(os.path.join(out, 'validation_stats.csv'), index=False)

    # groups of sections (as Schumann et al.: compare car ownership between classes)
    d['group'] = pd.cut(d['walk_suff_pct'], [0, 50, 95, 100.001], right=False, include_lowest=True,
                        labels=['<50 % walking-sufficient', '50-95 %', '>=95 %'])
    grp = d.groupby('group', observed=True)['cars_per_1000'].agg(['count', 'median', 'mean']).round(1)
    groups = [g['cars_per_1000'].values for _, g in d.groupby('group', observed=True) if len(g) > 1]
    kw = stats.kruskal(*groups) if len(groups) > 1 else None
    grp.to_csv(os.path.join(out, 'validation_groups.csv'))

    print("\nSpearman correlation with private cars per 1,000 residents (n sections):")
    for r in st[st.cars == 'cars_per_1000'].itertuples():
        print(f"  {r.metric:18s} rho {r.spearman_rho:+.3f} (p {r.p_value:.1e});  "
              f"controlling for density rho {r.partial_rho_density:+.3f} (p {r.partial_p:.1e})")
    print("\nPrivate cars per 1,000 residents by group of sections:")
    print(grp.to_string())
    if kw is not None:
        print(f"  Kruskal-Wallis H = {kw.statistic:.1f}, p = {kw.pvalue:.1e}")
    print(f"\nSaved in {out}")


def cars_paris(o, out):
    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    sc = adm[adm['TIPUS_UA'] == 'SEC_CENS'].to_crs(25831).copy()
    sc['sec'] = sc['DISTRICTE'].astype(int) * 1000 + sc['SEC_CENS'].astype(int)
    sc['area_km2'] = sc.geometry.area / 1e6

    sw = pd.read_pickle(os.path.join(o.cache, 'sw.pkl'))
    g = gpd.GeoDataFrame(sw[['id']], geometry=gpd.points_from_xy(sw.lon.astype(float), sw.lat.astype(float)),
                         crs=4326).to_crs(25831)
    j = gpd.sjoin(g, sc[['sec', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')]
    sec_of = dict(zip(j['id'], j['sec']))

    lab = pd.read_csv(os.path.join(o.results, 'labels_main.csv.gz'))
    lab['sec'] = lab['sw_id'].map(sec_of)
    lab = lab.dropna(subset=['sec'])
    lab['sec'] = lab['sec'].astype(int)
    w = lab['population']
    lab['ws'] = (lab['label_T15'] == 'walking-sufficient') * w
    lab['cd'] = lab['label_T15'].isin(['car-dependent', 'underserved']) * w
    lab['nw'] = lab['n_walk_T15'] * w
    a = lab.groupby('sec').agg(res_nodes=('population', 'sum'), ws=('ws', 'sum'), cd=('cd', 'sum'), nw=('nw', 'sum'))
    a = a[a.res_nodes > 0]
    a['walk_suff_pct'] = 100 * a.ws / a.res_nodes
    a['not_walk_pct'] = 100 - a['walk_suff_pct']
    a['car_dep_pct'] = 100 * a.cd / a.res_nodes
    a['services_on_foot'] = a.nw / a.res_nodes

    # --- census: households and cars per IRIS -> section ----------------------------------------
    t = pd.read_csv(o.iris_sections, dtype={'iris': str})
    L = read_table(o.logement)
    col = lambda suffix: [c for c in L.columns if c.upper().endswith(suffix) and c.upper().startswith('P')]
    need = {'MEN': col('_MEN'), 'V1P': col('_RP_VOIT1P'), 'V1': col('_RP_VOIT1'), 'V2P': col('_RP_VOIT2P')}
    bad = {k: v for k, v in need.items() if len(v) != 1}
    if bad:
        raise SystemExit(f"Census columns not found or ambiguous: {bad}")
    L = L.rename(columns={'IRIS': 'iris'})
    for k, v in need.items():
        L[k] = num_series(L[v[0]])
    L = L[['iris', 'MEN', 'V1P', 'V1', 'V2P']].merge(t[['iris', 'sec', 'pop']], on='iris', how='inner')
    print(f"Census households: {len(L)} Paris IRIS matched (of {len(t)})")
    c = L.groupby('sec').agg(households=('MEN', 'sum'), hh_car=('V1P', 'sum'), v1=('V1', 'sum'),
                             v2p=('V2P', 'sum'), residents=('pop', 'sum'))
    c['cars'] = c.v1 + 2 * c.v2p

    d = a.join(c, how='inner').join(sc.set_index('sec')['area_km2'], how='left')
    d['cars_per_1000'] = 1000 * d.cars / d.residents
    d['hh_car_pct'] = 100 * d.hh_car / d.households
    d['density'] = d.residents / d.area_km2
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['cars_per_1000', 'hh_car_pct', 'density'])
    d = d[d.residents >= 50]                                    # tiny sections: shares are noise
    d.drop(columns=['ws', 'cd', 'nw']).round(4).to_csv(os.path.join(out, 'validation_sections.csv'))
    print(f"Sections: {len(d)}; residents {d.residents.sum():.0f}; households {d.households.sum():.0f}; "
          f"cars (lower bound) {d.cars.sum():.0f} = {1000 * d.cars.sum() / d.residents.sum():.0f} per 1,000 residents; "
          f"households with a car {100 * d.hh_car.sum() / d.households.sum():.1f} %")

    rows = []
    for car_col in ['cars_per_1000', 'hh_car_pct']:
        for m in ['walk_suff_pct', 'not_walk_pct', 'car_dep_pct', 'services_on_foot']:
            r, p = stats.spearmanr(d[car_col], d[m])
            rp, pp = partial_spearman_1(d[car_col].values, d[m].values, d['density'].values)
            rows.append(dict(cars=car_col, metric=m, n_sections=len(d), spearman_rho=r, p_value=p,
                             partial_rho_density=rp, partial_p=pp))
    st = pd.DataFrame(rows)
    st.round({'spearman_rho': 4, 'partial_rho_density': 4}).to_csv(os.path.join(out, 'validation_stats.csv'), index=False)

    d['group'] = pd.cut(d['walk_suff_pct'], [0, 50, 95, 100.001], right=False, include_lowest=True,
                        labels=['<50 % walking-sufficient', '50-95 %', '>=95 %'])
    grp = d.groupby('group', observed=True)['cars_per_1000'].agg(['count', 'median', 'mean']).round(1)
    groups = [g['cars_per_1000'].values for _, g in d.groupby('group', observed=True) if len(g) > 1]
    kw = stats.kruskal(*groups) if len(groups) > 1 else None
    grp.to_csv(os.path.join(out, 'validation_groups.csv'))

    print("\nSpearman correlation with cars per 1,000 residents (n sections):")
    for r in st.itertuples():
        print(f"  {r.cars:14s} {r.metric:18s} rho {r.spearman_rho:+.3f} (p {r.p_value:.1e});  "
              f"controlling for density rho {r.partial_rho_density:+.3f} (p {r.partial_p:.1e})")
    print("\nCars per 1,000 residents by group of sections:")
    print(grp.to_string())
    if kw is not None:
        print(f"  Kruskal-Wallis H = {kw.statistic:.1f}, p = {kw.pvalue:.1e}")
    print(f"\nSaved in {out}")


# ============================================================================
#  income: covariates
# ============================================================================

def num(x, spanish=False):
    """'1.234,5' / '1234.5' / '..' -> float.  spanish=True (INE): '.' is ALWAYS the
    thousands separator ('17.724' = 17724) and ',' the decimal mark."""
    s = str(x).strip()
    if s in ('', '..', '.', '-', 'nan', 'None', 's', 'nd'):
        return np.nan
    if spanish or ',' in s:
        s = s.replace('.', '').replace(',', '.')
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_ine(path):
    """INE jaxiT3 CSV (semicolon or tab). Returns long table: sec10, indicator, year, value."""
    for sep in (';', '\t', ','):
        try:
            d = pd.read_csv(path, sep=sep, dtype=str, encoding='utf-8-sig')
        except UnicodeDecodeError:
            d = pd.read_csv(path, sep=sep, dtype=str, encoding='latin-1')
        if d.shape[1] >= 4:
            break
    cols = {c.lower(): c for c in d.columns}
    sec_col = next((cols[c] for c in cols if 'seccion' in c or 'sección' in c), None)
    year_col = next((cols[c] for c in cols if 'periodo' in c), None)
    val_col = next((cols[c] for c in cols if c == 'total'), d.columns[-1])
    ind_col = next((cols[c] for c in cols if 'indicador' in c or 'renta' in c and c != val_col.lower()), None)
    if sec_col is None or year_col is None:
        raise SystemExit(f"{path}: could not find the 'Secciones' / 'Periodo' columns: {list(d.columns)}")
    d = d[d[sec_col].fillna('').str.match(r'^\s*\d{10}')]
    out = pd.DataFrame({'sec10': d[sec_col].str.extract(r'(\d{10})')[0],
                        'indicator': d[ind_col] if ind_col else 'value',
                        'year': pd.to_numeric(d[year_col], errors='coerce'),
                        'value': d[val_col].map(lambda v: num(v, spanish=True))})
    return out.dropna(subset=['value'])


def pick(long, pattern, year):
    m = long[long.indicator.str.contains(pattern, case=False, regex=True)]
    if m.empty:
        raise SystemExit(f"indicator matching '{pattern}' not found; available: {sorted(long.indicator.unique())[:12]}")
    y = year or int(m.year.max())
    m = m[m.year == y]
    print(f"  {m.indicator.iloc[0]!r}, year {y}: {len(m)} sections")
    return m.set_index('sec10')['value'], y


INCOME_BCN = r'mediana de la renta por unidad de consumo'   # = INSEE Filosofi DISP_MED (Paris)


def barcelona_covariates(renta_path, demog_path, year, income_pattern=INCOME_BCN):
    r, d = read_ine(renta_path), read_ine(demog_path)
    inc, y = pick(r, income_pattern, year)
    hh, _ = pick(d, r'tama.o medio del hogar', y)
    p65, _ = pick(d, r'65 y m.s', y)
    c = pd.DataFrame({'income': inc, 'hh_size': hh, 'share65': p65})
    c = c[c.index.str[:5] == '08019']                     # municipality of Barcelona
    c.index = c.index.str[5:7].astype(int) * 1000 + c.index.str[7:10].astype(int)
    c.index.name = 'sec'
    return c, f'INE ADRH {y}'


def paris_covariates(filosofi_path, iris_path, sections):
    if filosofi_path.lower().endswith('.zip'):              # the INSEE download, used as it is
        import zipfile
        z = zipfile.ZipFile(filosofi_path)
        member = next(n for n in z.namelist() if n.lower().endswith('.csv') and not
                      os.path.basename(n).lower().startswith('meta'))
        f = pd.read_csv(z.open(member), sep=';', dtype=str)
    else:
        f = pd.read_csv(filosofi_path, sep=None, engine='python', dtype=str)
    col = next((c for c in f.columns if re.match(r'DISP_MED\d*$', c)), None)
    if col is None:
        raise SystemExit(f"no DISP_MEDxx column in {filosofi_path}")
    f['income'] = f[col].map(num)
    f = f.rename(columns={'IRIS': 'iris'})[['iris', 'income']]
    m = pd.read_csv(iris_path, dtype={'iris': str})
    m = m.merge(f, on='iris', how='left')
    m['w'] = m['pop']
    g = m.dropna(subset=['income']).groupby('sec').apply(
        lambda x: np.average(x.income, weights=x.w) if x.w.sum() > 0 else np.nan, include_groups=False)
    p = m.groupby('sec')[['pop', 'p65']].sum()
    c = pd.DataFrame({'income': g, 'share65': 100 * p.p65 / p['pop']})
    s = sections.set_index('sec')
    c['hh_size'] = s['residents'] / s['households']
    return c, f'INSEE Filosofi ({col})'


# ============================================================================
#  income: statistics
# ============================================================================

def knn_W(xy, k=6):
    from scipy.spatial import cKDTree
    d, i = cKDTree(xy).query(xy, k=k + 1)
    n = len(xy)
    W = np.zeros((n, n))
    for r in range(n):
        W[r, i[r, 1:]] = 1.0 / k
    return W


def ols(y, X):
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, XtX_inv, X)
    meat = X.T @ (X * (e / (1 - h))[:, None] ** 2)
    se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))         # HC3
    dof = len(y) - X.shape[1]
    p = 2 * stats.t.sf(np.abs(b / se), dof)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, p, e, r2


def moran(e, W, perm=999, seed=1):
    z = e - e.mean()
    I = len(z) / W.sum() * (z @ W @ z) / (z @ z)
    rng = np.random.default_rng(seed)
    sims = np.array([(lambda zz: len(zz) / W.sum() * (zz @ W @ zz) / (zz @ zz))(rng.permutation(z)) for _ in range(perm)])
    p = (1 + (np.abs(sims) >= abs(I)).sum()) / (perm + 1)
    return I, p


def sem(y, X, W):
    """spatial error model y = Xb + u, u = lambda W u + e, by maximum likelihood."""
    ev = np.linalg.eigvals(W).real
    n = len(y)
    def nll(lam):
        ys, Xs = y - lam * W @ y, X - lam * W @ X
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = ys - Xs @ b
        s2 = e @ e / n
        return -(-n / 2 * np.log(s2) + np.log(np.abs(1 - lam * ev)).sum())
    lo, hi = 1 / ev.min() + 1e-6, 0.999
    lam = optimize.minimize_scalar(nll, bounds=(max(lo, -0.99), hi), method='bounded').x
    ys, Xs = y - lam * W @ y, X - lam * W @ X
    XtX_inv = np.linalg.inv(Xs.T @ Xs)
    b = XtX_inv @ Xs.T @ ys
    e = ys - Xs @ b
    s2 = e @ e / n
    se = np.sqrt(np.diag(XtX_inv) * s2)
    p = 2 * stats.norm.sf(np.abs(b / se))
    nll0 = nll(0.0)
    lr = 2 * (nll0 - nll(lam))
    return b, se, p, lam, lr, stats.chi2.sf(lr, 1)


def partial_spearman(x, y, Z):
    rk = lambda v: stats.rankdata(v)
    Zr = np.column_stack([np.ones(len(x))] + [rk(z) for z in Z.T])
    res = lambda v: rk(v) - Zr @ np.linalg.lstsq(Zr, rk(v), rcond=None)[0]
    return stats.pearsonr(res(x), res(y))


def unrounded_metrics(labels_path, cache, sc, T=15):
    """Per-section walk_suff_pct / car_dep_pct / services_on_foot exactly as the cars step,
    but kept at full precision."""
    import geopandas as gpd
    sw = pd.read_pickle(os.path.join(cache, 'sw.pkl'))
    g = gpd.GeoDataFrame(sw[['id']], geometry=gpd.points_from_xy(sw.lon.astype(float), sw.lat.astype(float)),
                         crs=4326).to_crs(25831)
    j = gpd.sjoin(g, sc[['sec', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')]
    lab = pd.read_csv(labels_path)
    lab['sec'] = lab['sw_id'].map(dict(zip(j['id'], j['sec'])))
    lab = lab.dropna(subset=['sec'])
    lab['sec'] = lab['sec'].astype(int)
    w = lab['population']
    lab['ws'] = (lab[f'label_T{T}'] == 'walking-sufficient') * w
    lab['cd'] = lab[f'label_T{T}'].isin(['car-dependent', 'underserved']) * w
    lab['nw'] = lab[f'n_walk_T{T}'] * w
    a = lab.groupby('sec').agg(pop=('population', 'sum'), ws=('ws', 'sum'), cd=('cd', 'sum'), nw=('nw', 'sum'))
    a = a[a['pop'] > 0]
    return pd.DataFrame({'walk_suff_pct': 100 * a.ws / a['pop'], 'not_walk_pct': 100 - 100 * a.ws / a['pop'],
                         'car_dep_pct': 100 * a.cd / a['pop'], 'services_on_foot': a.nw / a['pop']})



def income(o, out):
    o.sections = o.sections or os.path.join(out, 'validation_sections.csv')
    if not os.path.exists(o.sections):
        raise SystemExit(f"{o.sections} not found: run 'validation.py cars' first (or give --sections)")
    s = pd.read_csv(o.sections)
    if o.city == 'barcelona':
        if not (o.ine_renta and o.ine_demog):
            raise SystemExit('barcelona: give --ine_renta and --ine_demog')
        cov, src = barcelona_covariates(o.ine_renta, o.ine_demog, o.year, o.income)
    else:
        if not (o.filosofi and o.iris_sections):
            raise SystemExit('paris: give --filosofi and --iris_sections')
        cov, src = paris_covariates(o.filosofi, o.iris_sections, s)
    adm = gpd.read_file(o.boundary)
    if adm.crs is None or adm.total_bounds[0] > 1000:
        adm = adm.set_crs(25831, allow_override=True)
    sc = adm[adm['TIPUS_UA'] == 'SEC_CENS'].to_crs(25831).copy()
    sc['sec'] = sc['DISTRICTE'].astype(int) * 1000 + sc['SEC_CENS'].astype(int)
    o.labels = os.path.join(o.results, 'labels_main.csv.gz')
    if True:
        s = s.set_index('sec').drop(columns=['walk_suff_pct', 'not_walk_pct', 'car_dep_pct', 'services_on_foot'],
                                    errors='ignore').join(unrounded_metrics(o.labels, o.cache, sc, o.T)).reset_index()
        print(f"Access metrics recomputed without rounding from {os.path.basename(o.labels)} (T = {o.T})")
    d = s.set_index('sec').join(cov, how='left')
    miss = d[['income', 'hh_size', 'share65']].isna().any(axis=1)
    print(f"Sections {len(d)}; with all covariates {int((~miss).sum())} (source {src})")
    d = d[~miss].copy()

    cen = sc.set_index('sec').geometry.centroid
    d = d.join(pd.DataFrame({'x': cen.x, 'y': cen.y}), how='left').dropna(subset=['x'])
    W = knn_W(d[['x', 'y']].to_numpy(), o.k)
    d.to_csv(os.path.join(out, 'income_sections_with_covariates.csv'))

    car = o.car_col or 'cars_per_1000'
    controls = ['log_income', 'log_density', 'hh_size', 'share65']
    d['log_income'], d['log_density'] = np.log(d.income), np.log(d.density)
    zs = lambda v: (v - v.mean()) / v.std()
    rows, mor, ps = [], [], []
    for metric in ('walk_suff_pct', 'car_dep_pct', 'services_on_foot'):
        for spec, xs in (('label only', [metric]), ('label + density', [metric, 'log_density']),
                         ('label + all controls', [metric] + controls), ('controls only', controls)):
            y = zs(d[car]).to_numpy()
            X = np.column_stack([np.ones(len(d))] + [zs(d[c]).to_numpy() for c in xs])
            b, se, p, e, r2 = ols(y, X)
            I, pI = moran(e, W)
            mor.append(dict(metric=metric, spec=spec, moran_I=round(I, 3), p_perm=round(pI, 4)))
            for name, bb, ss, pp in zip(['const'] + xs, b, se, p):
                rows.append(dict(metric=metric, spec=spec, model='OLS (HC3)', variable=name,
                                 std_beta=round(bb, 3), se=round(ss, 3), p=pp, r2=round(r2, 3), n=len(d)))
            if spec == 'label + all controls':
                b2, se2, p2, lam, lr, plr = sem(y, X, W)
                for name, bb, ss, pp in zip(['const'] + xs, b2, se2, p2):
                    rows.append(dict(metric=metric, spec=spec, model=f'spatial error (lambda {lam:.2f}, LR p {plr:.1e})',
                                     variable=name, std_beta=round(bb, 3), se=round(ss, 3), p=pp, r2=np.nan, n=len(d)))
        r1, p1 = partial_spearman(d[car].values, d[metric].values, d[['density']].to_numpy())
        r2_, p2_ = partial_spearman(d[car].values, d[metric].values, d[['density', 'income']].to_numpy())
        r3_, p3_ = partial_spearman(d[car].values, d[metric].values, d[['density', 'income', 'hh_size', 'share65']].to_numpy())
        ps.append(dict(metric=metric, rho_raw=round(stats.spearmanr(d[car], d[metric])[0], 3),
                       partial_density=round(r1, 3), p_density=p1, partial_density_income=round(r2_, 3),
                       p_density_income=p2_, partial_all=round(r3_, 3), p_all=p3_, n=len(d)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'income_models.csv'), index=False)
    pd.DataFrame(mor).to_csv(os.path.join(out, 'income_moran.csv'), index=False)
    pd.DataFrame(ps).to_csv(os.path.join(out, 'income_partial_spearman.csv'), index=False)
    pd.set_option('display.width', 200)
    print("\n=== Effect of the access metric on cars per 1,000 (standardised beta) ===")
    key = res[res.variable.isin(['walk_suff_pct', 'car_dep_pct', 'services_on_foot'])]
    print(key[['metric', 'spec', 'model', 'std_beta', 'se', 'p', 'r2']].to_string(index=False))
    print("\n=== Moran's I of OLS residuals ===")
    print(pd.DataFrame(mor).to_string(index=False))
    print("\n=== Partial Spearman (cars vs metric) ===")
    print(pd.DataFrame(ps).to_string(index=False))
    print(f"\nSaved in {out}")



# ============================================================================

def main():
    ap = argparse.ArgumentParser(description='Validation of the access labels with car ownership.')
    ap.add_argument('cmd', choices=['cars', 'income'])
    config.add_city_arg(ap)
    ap.add_argument('--results', required=True, help='Results/access (labels_main.csv.gz)')
    ap.add_argument('--cache', required=True, help='Data/access_cache (sw.pkl)')
    ap.add_argument('--boundary', '-b', required=True, help='census sections (TIPUS_UA = SEC_CENS), EPSG:25831')
    ap.add_argument('--out', default=None, help='default <city folder>/Results/validation')
    # cars
    ap.add_argument('--pop', default=None, help='cars, barcelona: 2026_pad_mdbas_sexe.csv')
    ap.add_argument('--vehicles', default=None, help='cars, barcelona: 2025_Parc_vehicles_tipus_prop.csv')
    ap.add_argument('--logement', default=None, help='cars, paris: base-ic-logement-2022 (csv or zip)')
    ap.add_argument('--iris_sections', default=None, help='paris: iris_sections.csv (prepare_paris.py inputs)')
    # income
    ap.add_argument('--sections', default=None, help='income: validation_sections.csv (default: in --out)')
    ap.add_argument('--ine_renta', default=None, help='income, barcelona: INE ADRH income CSV')
    ap.add_argument('--ine_demog', default=None, help='income, barcelona: INE ADRH demography CSV (30904)')
    ap.add_argument('--year', type=int, default=None, help='income, barcelona: ADRH year (default latest)')
    ap.add_argument('--income', default=INCOME_BCN,
                    help="income, barcelona: INE indicator (regex); default median income per consumption unit "
                         "(= Filosofi DISP_MED); alternative 'renta neta media por hogar'")
    ap.add_argument('--filosofi', default=None, help='income, paris: INSEE Filosofi IRIS (csv or zip)')
    ap.add_argument('--car_col', default=None, help='income: default cars_per_1000')
    ap.add_argument('--T', type=int, default=15)
    ap.add_argument('--k', type=int, default=6, help='income: nearest neighbours for W (default 6)')
    o = ap.parse_args()
    out = o.out or os.path.join(os.path.dirname(os.path.abspath(o.results)), 'validation')
    os.makedirs(out, exist_ok=True)
    if o.cmd == 'income':
        return income(o, out)
    if o.city == 'barcelona':
        if not (o.pop and o.vehicles):
            raise SystemExit('cars, barcelona: give --pop and --vehicles')
        return cars_barcelona(o, out)
    if not (o.logement and o.iris_sections):
        raise SystemExit('cars, paris: give --logement and --iris_sections')
    return cars_paris(o, out)


if __name__ == '__main__':
    main()
