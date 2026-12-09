# Realistic 15-minute accessibility: the minimum sufficient mode

A multilayer network model (walking, cycling, public transport and car) of 15-minute accessibility for Barcelona (main case) and Paris (second case). For each sidewalk node and its residents, the model finds the minimum sufficient mode: the least car-intensive mode, tested in the order walking → low-stress cycling → public transport → car, that reaches all 11 everyday services of Rhoads et al. (2023) within 15 minutes. A Shapley decomposition then measures how much five realistic constraints change the result: the sidewalk network, terrain slope, low-stress cycling, transit waiting, and car congestion with parking.

Both cities run on the same code. Pick the city with `--city barcelona` (the default) or
`--city paris`. All city-specific settings (analysis day, GTFS feeds, TomTom congestion, speed
rules) are set in `config.py`.

## Files

| Step | Script | What it does | Needs Neo4j |
|---|---|---|---|
| 0 | `prepare_paris.py` | Paris only. `inputs` converts the IRIS, population and sidewalk data to the format of the scripts. `gtfs` cuts the IDFM GTFS to the study area. | no |
| 1 | `graph_roads.py` | OSM road, bike and car layer (speeds, LTS, one-way rules), imported into an empty Neo4j database | yes |
| 2 | `graph_lts_check.py` | Read-only check of LTS and speeds against city bike-lane and 30 km/h data | yes (read) |
| 3 | `graph_sidewalks.py` | Walking layer from the sidewalk network of Rhoads et al. (2023) | yes |
| 4 | `graph_population.py` | Residents (and 65+) of each census section, spread over its sidewalk nodes | yes |
| 5 | `graph_elevation.py` | Terrain height on every node (ICGC for Barcelona, IGN for Paris) | yes |
| 6 | `graph_transit.py` | Frequency-based public transport layer from GTFS for one time window | yes |
| 7 | `graph_services.py` | The 11 services as POIs, linked to the walk, bike and car layers | yes |
| 8 | `access_model.py` | `export` reads Neo4j once into a cache. `run` computes all scenarios. `window` runs another time window; `hourly` runs every hour from 07:00 to 23:00. | `export` only |
| 9 | `scenarios.py` | `shapley` (32 constraint subsets), `elderly` (65+ speeds), `roundtrip`, `network` (walking-network sensitivity), `variants` (no cycling, bundle time, …) | no |
| 10 | `transit_check_r5.py` | Checks the transit minutes against R5 timetable routing. `sample` uses 500 random origins; `tier` uses every node that fails on foot. | no |
| 11 | `validation.py` | Car ownership per census section: `cars` (correlations), `income` (OLS, Moran's I, spatial error model) | no |
| 12 | `sidewalk_audit.py` | Street View audit of the sidewalk rule: `sample`, `barriers`, `summarise` | no |
| 13 | `figures.py` | All figures and tables | no |
| – | `config.py` | City settings (imported by all scripts) | – |

The scripts are not numbered in their file names because several of them import each other
(`scenarios.py` imports `access_model.py`, for example). The table above gives the run order.

## Model in short

- **Walking network.** It has three parts:
  - The sidewalk network of Rhoads et al. (2023).
  - OSM pedestrian ways (footway, pedestrian street, living street, path, steps, corridor, bridleway), which are always walkable. For residents 65+, steps are not used.
  - OSM roads where the sidewalk data have no coverage (no sidewalk edge within 25 m, or outside the municipality).

  `--network sidewalk_only` drops the OSM pedestrian ways and keeps the other two parts; it is a sensitivity case.
- **Walking speed.** Tobler slope speed, scaled so that flat ground is 1.4 m/s (0.75 m/s for the 65+ runs).
- **Bike.** 15 km/h with the Parkin & Rotheram slope rule. In the realistic case only LTS ≤ 2 edges are used, plus 30 s each to unlock and lock the bike.
- **Public transport.** The waiting time is half the headway (GTFS, Thursday 08:00–09:00). The trip is walk → one public transport journey (transfers between lines allowed) → walk. Public transport is not combined with a bike or a car.
- **Car.** Free-flow travel time at the speed limit, multiplied by (1 + congestion) from the TomTom 2025 morning peak (0.588 Barcelona, 0.604 Paris), plus 5 min to park.
- **Routing.** Multi-source Dijkstra on the reversed state-expanded graph, with a 30 min limit. Results are read at 10, 15 and 20 min.

## Folder layout

Each city has its own folder with the same sub-folders; default output paths follow this layout:

```
<city folder>/
  Data/        inputs (see below) and Data/access_cache (written by access_model.py export)
  Results/     access, access_<tag>, access_hourly, scenarios, transit_check, validation,
               sidewalk_audit, figures, tables
```

## Data (not included)

| Data | Barcelona | Paris |
|---|---|---|
| Sidewalk network | Rhoads et al. 2023, OSF doi:10.17605/OSF.IO/94TDC (`sidewalk_networks.zip`) | same file, `data/paris` (converted by `prepare_paris.py inputs`) |
| Boundaries and census sections | Open Data BCN, administrative units (`0301100100_UNITATS_ADM_POLIGONS.json`) | IGN CONTOURS-IRIS 2025 → `PARIS_UNITATS_ADM.geojson` |
| Population | Open Data BCN `2026_pad_mdbas_sexe.csv`, `2026_pad_mdbas_edat-q.csv` | INSEE `base-ic-evol-struct-pop-2022` → `paris_pop_sexe.csv`, `paris_pop_edat-q.csv` |
| GTFS | TMB, FGC, Renfe (Rodalies), TRAM TBX and TBS | IDFM `IDFM-gtfs.zip` → `IDFM_area` |
| Services | Open Data BCN (health, education, libraries, social services, day centres, commercial census 2024); OSM in the buffer | INSEE BPE 2025, FINESS, Ville de Paris `coordonnees-ssp-et-casvp.geojson` |
| Roads, terrain | OSM (downloaded by `graph_roads.py`); ICGC MET 5 m (downloaded by `graph_elevation.py`) | OSM; IGN RGE ALTI (downloaded by `graph_elevation.py`) |
| LTS check | Open Data BCN bike lanes and 30 km/h streets | Ville de Paris bike-lane layer |
| Validation | Open Data BCN `2025_Parc_vehicles_tipus_prop.csv`; INE ADRH income and demography | INSEE `base-ic-logement-2022`; INSEE Filosofi IRIS 2021 |
| R5 check | OSM Catalonia extract (`.osm.pbf`) | OSM Île-de-France extract |
| Hourly congestion | TomTom Traffic Index 2025 (values in `config.py`) | TomTom 2025, CSV `hour,minutes,seconds` (`--tomtom`) |

## Run order

Use one empty Neo4j database per city. In the commands below, `-p <password>` is your Neo4j password.

```
# Paris only: data in the format of the scripts
python prepare_paris.py inputs --iris ... --pop ... --sidewalk ... --out <Paris>/Data/prepared
python prepare_paris.py gtfs --src IDFM-gtfs.zip --gtfs <Paris>/Data/gtfs -b <Paris>/Data/prepared/PARIS_UNITATS_ADM.geojson

# 1-7: graph in Neo4j
python graph_roads.py      --city barcelona -n neo4j://localhost:7687 -u neo4j -p <password> -f city.graphml -b <boundary>
python graph_lts_check.py  --city barcelona -n ... -u ... -p ... -b <boundary> --bike_lanes <bike lanes> [--carrers30 <file>] --out <city>/Data/checks
python graph_sidewalks.py  -n ... -u ... -p ... -s <sidewalk folder>
python graph_population.py -n ... -u ... -p ... --pop <population> --age <age file> -b <boundary>
python graph_elevation.py  --city barcelona -n ... -u ... -p ... --out <city>/Data/elevation
python graph_transit.py    --city barcelona -n ... -u ... -p ... -g <city>/Data/gtfs -b <boundary>
python graph_services.py   --city barcelona -n ... -u ... -p ... -s <city>/Data/services -b <boundary>

# 8: access model
python access_model.py export --city barcelona -n ... -u ... -p ... -b <boundary> --cache <city>/Data/access_cache
python access_model.py run    --city barcelona --cache <city>/Data/access_cache
python access_model.py window --city barcelona --cache <city>/Data/access_cache --start 10:00 --end 11:00 --tag 1011 -g <gtfs> -b <boundary> -n ... -u ... -p ...
python access_model.py hourly --city barcelona --cache <city>/Data/access_cache -g <gtfs> -b <boundary> -n ... -u ... -p ...   (Paris: --tomtom <csv>)

# 9-13: analyses (no Neo4j)
python scenarios.py shapley|elderly|roundtrip|network --city barcelona --cache <city>/Data/access_cache
python scenarios.py variants --city barcelona --results <city>/Results/access
python transit_check_r5.py sample|tier --city barcelona --cache ... --results <city>/Results/access --gtfs ... --osm <pbf>
python validation.py cars   --city barcelona --results ... --cache ... -b <boundary> --pop ... --vehicles ...
python validation.py income --city barcelona --results ... --cache ... -b <boundary> --ine_renta ... --ine_demog ...
python sidewalk_audit.py sample   --city barcelona --results <city>/Results/access --cache ...
python sidewalk_audit.py barriers --city barcelona --cache ... --sheet <city>/Results/sidewalk_audit/audit_sheet.csv
python sidewalk_audit.py summarise --city barcelona --sheet <filled sheet>
python figures.py --city barcelona --results <city>/Results --cache ... -b <boundary>
```

Paris uses the same commands with `--city paris` and the Paris files. For Paris, `validation.py`
takes `--logement`, `--iris_sections` and `--filosofi` in place of the Barcelona files. Every script
lists all of its options with `-h`, and the docstring at the top of each script explains the
method and the outputs.

`transit_check_r5.py` needs Java 21 and `r5py`. `access_model.py window` and `hourly` read
Neo4j only when a time window is not yet in the cache.
