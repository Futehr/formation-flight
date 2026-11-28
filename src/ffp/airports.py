"""Airports and aircraft types.

The tables are read from ``data/airports.csv`` and ``data/aircraft.csv`` (see the README for
the format) when ``load_tables`` is called; the built-in North-Atlantic defaults below are
used for the synthetic data generator, the tests, and as a fallback.

All dictionaries are module-level and updated *in place*, so every module that imported
them sees the loaded tables.
"""
import numpy as np

R_EARTH = 6371.0
LAT0 = np.deg2rad(47.0)

# ---------------------------------------------------------------- built-in defaults
DEFAULT_AIRPORTS = {  # code: (lat, lon, region, congestion 0..1)
    "LHR": (51.47, -0.45, "EU", 0.95), "CDG": (49.01, 2.55, "EU", 0.80), "FRA": (50.03, 8.57, "EU", 0.75),
    "AMS": (52.31, 4.76, "EU", 0.70), "MAD": (40.47, -3.57, "EU", 0.45), "FCO": (41.80, 12.25, "EU", 0.55),
    "MUC": (48.35, 11.79, "EU", 0.50), "ZRH": (47.46, 8.55, "EU", 0.40), "DUB": (53.42, -6.27, "EU", 0.35),
    "JFK": (40.64, -73.78, "NA", 0.90), "BOS": (42.36, -71.01, "NA", 0.55), "ORD": (41.98, -87.90, "NA", 0.85),
    "ATL": (33.64, -84.43, "NA", 0.80), "IAD": (38.95, -77.46, "NA", 0.50), "YYZ": (43.68, -79.63, "NA", 0.60),
    "MIA": (25.80, -80.29, "NA", 0.55), "DFW": (32.90, -97.04, "NA", 0.65),
}
# Cruise fuel burn [kg/km] - representative order of magnitude for wide-bodies.
DEFAULT_AIRCRAFT = {"B787": 5.2, "A350": 5.4, "A330": 5.9, "B767": 5.6, "B777": 7.4}

# Used only by the synthetic delay generator.
AIRLINES = ["AL1", "AL2", "AL3", "AL4", "AL5"]
AIRLINE_EFFECT = {"AL1": -4.0, "AL2": 0.0, "AL3": 3.0, "AL4": 6.0, "AL5": 10.0}

# ---------------------------------------------------------------- live tables
AIRPORTS: dict = {}     # code -> (lat, lon)
REGION: dict = {}       # code -> region label, e.g. "EU", "NA"
CONGESTION: dict = {}   # code -> 0..1
XY: dict = {}           # code -> planar (x, y) km
LL: dict = {}           # code -> np.array([lat, lon])
AIRCRAFT: dict = {}     # type -> burn kg/km
EUROPE: dict = {}       # kept for backwards compatibility (region "EU")
NORTH_AMERICA: dict = {}


def project(lat: float, lon: float) -> np.ndarray:
    """(lat, lon) in degrees -> planar (x, y) in km (equirectangular, centred at 47N)."""
    return np.array([R_EARTH * np.deg2rad(lon) * np.cos(LAT0), R_EARTH * np.deg2rad(lat)])


def unproject(xy) -> tuple[float, float]:
    """Planar (x, y) in km -> (lat, lon) in degrees (inverse of ``project``)."""
    x, y = float(xy[0]), float(xy[1])
    return float(np.rad2deg(y / R_EARTH)), float(np.rad2deg(x / (R_EARTH * np.cos(LAT0))))


def set_tables(airports: dict, aircraft: dict):
    """Replace the live tables. ``airports``: code -> (lat, lon, region, congestion)."""
    for d in (AIRPORTS, REGION, CONGESTION, XY, LL, AIRCRAFT, EUROPE, NORTH_AMERICA):
        d.clear()
    for code, (lat, lon, region, cong) in airports.items():
        AIRPORTS[code] = (float(lat), float(lon))
        REGION[code] = str(region)
        CONGESTION[code] = float(cong)
        XY[code] = project(lat, lon)
        LL[code] = np.array([lat, lon], float)
        if region == "EU":
            EUROPE[code] = AIRPORTS[code]
        if region == "NA":
            NORTH_AMERICA[code] = AIRPORTS[code]
    AIRCRAFT.update({k: float(v) for k, v in aircraft.items()})


set_tables(DEFAULT_AIRPORTS, DEFAULT_AIRCRAFT)
