"""Airports, aircraft types and a planar projection for the North-Atlantic case study.

Coordinates are projected with an equirectangular projection centred at 47N.
This keeps the join/split problem a Euclidean (convex) problem; the distortion
against great-circle distances is a documented modelling simplification.
"""
import numpy as np

R_EARTH = 6371.0
LAT0 = np.deg2rad(47.0)

EUROPE = {
    "LHR": (51.47, -0.45), "CDG": (49.01, 2.55), "FRA": (50.03, 8.57),
    "AMS": (52.31, 4.76), "MAD": (40.47, -3.57), "FCO": (41.80, 12.25),
    "MUC": (48.35, 11.79), "ZRH": (47.46, 8.55), "DUB": (53.42, -6.27),
}
NORTH_AMERICA = {
    "JFK": (40.64, -73.78), "BOS": (42.36, -71.01), "ORD": (41.98, -87.90),
    "ATL": (33.64, -84.43), "IAD": (38.95, -77.46), "YYZ": (43.68, -79.63),
    "MIA": (25.80, -80.29), "DFW": (32.90, -97.04),
}
AIRPORTS = {**EUROPE, **NORTH_AMERICA}

# Congestion index per airport (0..1) used by the synthetic delay generator.
CONGESTION = {
    "LHR": 0.95, "CDG": 0.80, "FRA": 0.75, "AMS": 0.70, "MAD": 0.45, "FCO": 0.55,
    "MUC": 0.50, "ZRH": 0.40, "DUB": 0.35, "JFK": 0.90, "BOS": 0.55, "ORD": 0.85,
    "ATL": 0.80, "IAD": 0.50, "YYZ": 0.60, "MIA": 0.55, "DFW": 0.65,
}

# Cruise fuel burn [kg/km] - representative order of magnitude for wide-bodies.
AIRCRAFT = {"B787": 5.2, "A350": 5.4, "A330": 5.9, "B767": 5.6, "B777": 7.4}

AIRLINES = ["AL1", "AL2", "AL3", "AL4", "AL5"]
AIRLINE_EFFECT = {"AL1": -4.0, "AL2": 0.0, "AL3": 3.0, "AL4": 6.0, "AL5": 10.0}


def project(lat: float, lon: float) -> np.ndarray:
    """(lat, lon) in degrees -> planar (x, y) in km."""
    return np.array([R_EARTH * np.deg2rad(lon) * np.cos(LAT0), R_EARTH * np.deg2rad(lat)])


XY = {code: project(*ll) for code, ll in AIRPORTS.items()}


def unproject(xy) -> tuple[float, float]:
    """Planar (x, y) in km -> (lat, lon) in degrees (inverse of ``project``)."""
    x, y = float(xy[0]), float(xy[1])
    return float(np.rad2deg(y / R_EARTH)), float(np.rad2deg(x / (R_EARTH * np.cos(LAT0))))
