"""Synthetic but structured data.

* ``delay_ground_truth`` - the hidden data-generating process for departure delays
  (non-linear mean, heteroscedastic and right-skewed noise).
* ``historical_flights`` - a training/test table of past flights with realised delays.
* ``sample_instance``    - one planning day: a bank of transatlantic flights to pair.
"""
import numpy as np
import pandas as pd

from .airports import (AIRCRAFT, AIRLINE_EFFECT, AIRLINES, CONGESTION, EUROPE,
                       NORTH_AMERICA, XY)
from .config import Params

FEATURES_CAT = ["origin", "airline", "aircraft", "dow"]
FEATURES_NUM = ["dep_hour", "weather", "congestion", "buffer", "load_factor"]

_SIGMA_LN = 0.75
_LN_MEAN = np.exp(_SIGMA_LN ** 2 / 2)
_LN_SD = np.sqrt((np.exp(_SIGMA_LN ** 2) - 1) * np.exp(_SIGMA_LN ** 2))


def _peak(hour):
    """Smooth congestion profile over the day: morning and evening peaks."""
    return 0.5 + 0.5 * np.exp(-((hour - 8.5) / 2.0) ** 2) + 0.7 * np.exp(-((hour - 18.0) / 2.5) ** 2)


def delay_mean_sd(df: pd.DataFrame):
    """Conditional mean and scale of the departure delay [min]."""
    cong = df["congestion"].to_numpy()
    w = df["weather"].to_numpy()
    mu = (4.0 + 18.0 * cong * _peak(df["dep_hour"].to_numpy())
          + 14.0 * np.maximum(0.0, w - 1.0) ** 1.3
          + df["airline"].map(AIRLINE_EFFECT).to_numpy()
          + 6.0 * df["dow"].isin([4, 6]).to_numpy()
          - 0.12 * (df["buffer"].to_numpy() - 60.0)
          + 5.0 * df["load_factor"].to_numpy() * cong)
    sd = 3.0 + 5.0 * cong + 7.0 * w
    return mu, sd


def delay_ground_truth(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    mu, sd = delay_mean_sd(df)
    z = (rng.lognormal(0.0, _SIGMA_LN, len(df)) - _LN_MEAN) / _LN_SD  # mean 0, sd 1, right-skewed
    return np.maximum(-10.0, mu + sd * z)


def _random_features(n, rng, origins, hours, weather_by_origin=None):
    origin = rng.choice(origins, n)
    if weather_by_origin is None:
        weather = rng.gamma(1.5, 0.6, n)
    else:
        weather = np.array([weather_by_origin[o] for o in origin])
    return pd.DataFrame({
        "origin": origin,
        "airline": rng.choice(AIRLINES, n),
        "aircraft": rng.choice(list(AIRCRAFT), n),
        "dow": rng.integers(0, 7, n),
        "dep_hour": hours,
        "weather": weather,
        "congestion": [CONGESTION[o] for o in origin],
        "buffer": rng.uniform(40, 120, n),
        "load_factor": rng.uniform(0.6, 1.0, n),
    })


def historical_flights(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origins = list(EUROPE) + list(NORTH_AMERICA)
    df = _random_features(n, rng, origins, rng.uniform(6, 23, n))
    df["delay"] = delay_ground_truth(df, rng)
    return df


def sample_instance(p: Params, seed: int) -> pd.DataFrame:
    """One day's bank of eastbound + westbound transatlantic flights.

    Weather is drawn per origin airport and shared by all its departures that day,
    so flights from the same airport have correlated conditions.
    """
    rng = np.random.default_rng(seed)
    n_w = p.n_flights // 2
    n_e = p.n_flights - n_w
    eu, na = list(EUROPE), list(NORTH_AMERICA)
    weather = {a: rng.gamma(1.5, 0.6) for a in eu + na}
    # westbound bank leaves Europe ~10:00-13:00, eastbound leaves America ~18:00-21:00
    t_w = rng.uniform(0, p.bank_minutes, n_w)
    t_e = rng.uniform(0, p.bank_minutes, n_e)
    west = _random_features(n_w, rng, eu, 10 + t_w / 60, weather)
    west["dest"] = rng.choice(na, n_w)
    west["sched"] = t_w
    west["direction"] = "W"
    east = _random_features(n_e, rng, na, 18 + t_e / 60, weather)
    east["dest"] = rng.choice(eu, n_e)
    east["sched"] = t_e
    east["direction"] = "E"
    df = pd.concat([west, east], ignore_index=True)
    df["delay"] = delay_ground_truth(df, rng)
    df["burn"] = df["aircraft"].map(AIRCRAFT)
    df["dist"] = [np.linalg.norm(XY[o] - XY[d]) for o, d in zip(df["origin"], df["dest"])]
    df["flight_id"] = [f"{o}-{d}-{i}" for i, (o, d) in enumerate(zip(df["origin"], df["dest"]))]
    return df
