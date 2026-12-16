"""
config.py  -  city settings shared by all scripts (Barcelona = main city, Paris = second city)
===========================================================================================

Every script takes  --city barcelona  (default) or  --city paris.  Only the values below differ
between the two cities; the model code is the same.

Expected folder layout (one folder per city, the same sub-folders):
  <city folder>/Data/...      input data (see README)
  <city folder>/Results/...   outputs written by the scripts
"""

import datetime as dt

CITIES = {
    'barcelona': dict(
        name='Barcelona',
        # analysis day (a normal Thursday inside every GTFS calendar)
        date='20261008',
        # public transport feeds inside --gtfs: (folder, code, route_id prefix or None)
        feeds=[('TMB', 'TMB', None),                 # metro + city bus + funicular
               ('google_transit', 'FGC', None),      # FGC
               ('fomento_transit', 'RENFE', '51'),   # Renfe -> Rodalies de Catalunya only
               ('TBX', 'TBX', None),                 # TRAM Trambaix
               ('TBS', 'TBS', None)],                # TRAM Trambesos
        # car congestion, TomTom Traffic Index 2025 (travel time / free-flow time - 1)
        cong_morning=0.588,                          # Thursday 08:00-09:00 (main model)
        cong_day=0.411,                              # daily average (other time windows)
        # TomTom 2025, Thursday, minutes per 10 km for hours 00..23 (hourly profile)
        tomtom_thu_min=[28 + 30 / 60, 28 + 30 / 60, 28 + 40 / 60, 28 + 40 / 60, 26 + 20 / 60, 21 + 50 / 60,
                        23 + 10 / 60, 31 + 20 / 60, 37.0, 36 + 20 / 60, 34 + 50 / 60, 36 + 10 / 60,
                        37.0, 36 + 20 / 60, 34 + 10 / 60, 33 + 40 / 60, 35 + 40 / 60, 39.0,
                        40 + 20 / 60, 38.0, 33 + 50 / 60, 30.0, 28 + 20 / 60, 28 + 30 / 60],
        tomtom_avg_min=32 + 37 / 60, tomtom_avg_cong=0.411,   # yearly average -> free-flow time
        speed_rules='ES',                            # Spanish urban speed limits (RD 970/2020)
        bus_tiles=8,                                 # Overpass tiles per side for the bus routes
    ),
    'paris': dict(
        name='Paris',
        date='20261015',
        feeds=[('IDFM_area', 'IDFM', None)],         # one IDFM feed, cut by prepare_paris.py gtfs
        cong_morning=0.604,
        cong_day=0.40,
        tomtom_thu_min=None,                         # read from --tomtom (CSV hour,minutes,seconds)
        tomtom_avg_min=30.0, tomtom_avg_cong=0.40,
        speed_rules='FR',                            # French limits (30 km/h in Paris since 2021)
        bus_tiles=8,
    ),
}


def get(city):
    c = city.lower()
    if c not in CITIES:
        raise SystemExit(f"unknown --city {city}; use one of {sorted(CITIES)}")
    return dict(CITIES[c], key=c)


def check_date(date):
    """GTFS analysis day YYYYMMDD; must be Monday-Friday (we use a Thursday)."""
    d = dt.datetime.strptime(date, '%Y%m%d')
    if d.weekday() > 4:
        raise SystemExit(f"--date {date} is a weekend day; use a normal weekday (Thursday).")
    return d


def add_city_arg(ap):
    ap.add_argument('--city', default='barcelona', choices=sorted(CITIES),
                    help='barcelona (default) or paris')
    return ap
