"""Loading the flight dataset from CSV files (synthetic now, real data later).

Everything the model needs comes from three files in ``data/`` (configured in
``data/dataset.json``):

* ``flights.csv``  one row per flight (required columns below, optional ones may be missing)
* ``airports.csv`` code, lat, lon, region, congestion
* ``aircraft.csv`` type, burn_kg_per_km

Every flight is assigned to one of three parts (column ``part``):

* ``train``  - used to train the delay model,
* ``cal``    - used to calibrate the delay model's error distribution,
* ``eval``   - planned by the optimiser, shown in the dashboard and used by the experiments.

Two ways to split (``"split"`` in dataset.json):

* ``"within_day"`` - one (or few) days: inside every date and corridor, flights are randomly
  assigned to train / cal / eval with the given fractions (default 60 / 20 / 20 %).
* ``"by_date"``    - many days: the last ``eval_days`` dates are evaluated, the
  ``calibration_days`` before them calibrate, all earlier dates train (or list dates explicitly).
* ``"auto"`` (default) - ``by_date`` if there are at least 3 dates, else ``within_day``.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import airports as AP

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CONFIG_FILE = DATA_DIR / "dataset.json"

REQUIRED = ["flight_id", "date", "origin", "dest", "sched_dep", "dep_delay_min"]
OPTIONAL = {  # column: value used when the column is missing entirely
    "airline": "UNKNOWN", "aircraft": "UNKNOWN",
    "weather": None, "buffer_min": None, "load_factor": None,
}
FEATURES_CAT = ["origin", "airline", "aircraft", "dow"]
FEATURES_NUM_ALWAYS = ["dep_hour", "congestion"]
FEATURES_NUM_OPTIONAL = ["weather", "buffer", "load_factor"]

DEFAULT_CONFIG = {
    "flights": "flights.csv", "airports": "airports.csv", "aircraft": "aircraft.csv",
    "split": "auto",            # "within_day", "by_date" or "auto"
    "train_fraction": 0.6,      # within_day: share of each day's flights used for training
    "calibration_fraction": 0.2,  # within_day: share used for calibration (the rest is evaluated)
    "eval_days": 1,             # by_date: last N dates are planned / evaluated (or "eval_dates": [...])
    "calibration_days": 1,      # by_date: the N dates before them calibrate the error model
    "seed": 0,                  # random assignment for within_day
}


class DataError(ValueError):
    pass


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    return cfg


def fingerprint() -> str:
    """Hash of the data files and config; trained models are retrained when it changes."""
    cfg = load_config()
    h = hashlib.md5(json.dumps(cfg, sort_keys=True).encode())
    for key in ("flights", "airports", "aircraft"):
        f = DATA_DIR / cfg[key]
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()


def load_tables(cfg=None):
    """Read airports.csv and aircraft.csv into the live tables of ``ffp.airports``."""
    cfg = cfg or load_config()
    fa, fc = DATA_DIR / cfg["airports"], DATA_DIR / cfg["aircraft"]
    if not fa.exists() or not fc.exists():
        raise DataError(f"Missing {fa.name} or {fc.name} in {DATA_DIR}. Run: python run.py data")
    a = pd.read_csv(fa, keep_default_na=False, na_values=[""])   # "NA" is a region, not missing
    c = pd.read_csv(fc, keep_default_na=False, na_values=[""])
    for col in ("code", "lat", "lon", "region"):
        if col not in a:
            raise DataError(f"{fa.name} needs a '{col}' column")
    if "congestion" not in a:
        a["congestion"] = 0.5
    if not {"type", "burn_kg_per_km"} <= set(c.columns):
        raise DataError(f"{fc.name} needs columns 'type' and 'burn_kg_per_km'")
    AP.set_tables({r.code: (r.lat, r.lon, r.region, r.congestion) for r in a.itertuples()},
                  dict(zip(c["type"], c["burn_kg_per_km"])))


def _minutes(hhmm: pd.Series) -> np.ndarray:
    t = pd.to_datetime(hhmm.astype(str), format="mixed", errors="coerce")
    if t.isna().any():
        bad = hhmm[t.isna()].head(3).tolist()
        raise DataError(f"sched_dep must look like HH:MM (or a timestamp); bad values: {bad}")
    return (t.dt.hour * 60 + t.dt.minute).to_numpy(float)


def load_flights(cfg=None) -> pd.DataFrame:
    """Read, validate and enrich flights.csv. Returns one row per flight."""
    cfg = cfg or load_config()
    load_tables(cfg)
    f = DATA_DIR / cfg["flights"]
    if not f.exists():
        raise DataError(f"Missing {f}. Run: python run.py data   (creates the synthetic dataset)")
    df = pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"])
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise DataError(f"{f.name} is missing required columns: {missing}")
    for col, default in OPTIONAL.items():
        if col not in df and default is not None:
            df[col] = default
    unknown = sorted((set(df["origin"]) | set(df["dest"])) - set(AP.AIRPORTS))
    if unknown:
        raise DataError(f"Airports not in {cfg['airports']}: {unknown[:10]}")
    df = df.dropna(subset=["dep_delay_min"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["sched"] = _minutes(df["sched_dep"])            # minutes after 00:00 UTC
    df["dep_hour"] = df["sched"] / 60
    df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    df["delay"] = df["dep_delay_min"].astype(float)
    df["congestion"] = df["origin"].map(AP.CONGESTION)
    mean_burn = float(np.mean(list(AP.AIRCRAFT.values())))
    df["burn"] = df["aircraft"].map(AP.AIRCRAFT).fillna(mean_burn)
    df["direction"] = df["origin"].map(AP.REGION) + ">" + df["dest"].map(AP.REGION)
    df["dist"] = [float(np.linalg.norm(AP.XY[o] - AP.XY[d])) for o, d in zip(df["origin"], df["dest"])]
    if "buffer_min" in df:
        df["buffer"] = df["buffer_min"]
    for c in FEATURES_NUM_OPTIONAL:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].fillna(df[c].median() if df[c].notna().any() else 0.0)
    for c in ("airline", "aircraft", "origin"):
        df[c] = df[c].astype(str)
    df["part"] = assign_parts(df, cfg)
    return df


def numeric_features(df) -> list:
    return FEATURES_NUM_ALWAYS + [c for c in FEATURES_NUM_OPTIONAL if c in df]


def split_mode(df, cfg=None) -> str:
    cfg = cfg or load_config()
    mode = cfg.get("split", "auto")
    if mode == "auto":
        mode = "by_date" if df["date"].nunique() >= 3 else "within_day"
    if mode not in ("by_date", "within_day"):
        raise DataError(f'"split" must be "auto", "by_date" or "within_day", not {mode!r}')
    return mode


def _date_lists(df, cfg):
    dates = sorted(df["date"].unique())
    ev = list(cfg["eval_dates"]) if "eval_dates" in cfg else dates[-int(cfg["eval_days"]):]
    rest = [d for d in dates if d not in ev]
    cal = list(cfg["calibration_dates"]) if "calibration_dates" in cfg else rest[-int(cfg["calibration_days"]):]
    tr = [d for d in rest if d not in cal]
    if not tr or not cal or not ev:
        raise DataError(f'"by_date" needs at least 3 dates (train / calibration / evaluation); found {len(dates)}. '
                        f'Use "split": "within_day" for one or two days.')
    return tr, cal, ev


def assign_parts(df, cfg=None) -> pd.Series:
    """train / cal / eval label for every flight."""
    cfg = cfg or load_config()
    if split_mode(df, cfg) == "by_date":
        tr, cal, ev = _date_lists(df, cfg)
        return df["date"].map({**{d: "train" for d in tr}, **{d: "cal" for d in cal}, **{d: "eval" for d in ev}})
    f_tr, f_cal = float(cfg["train_fraction"]), float(cfg["calibration_fraction"])
    if not (0 < f_tr and 0 < f_cal and f_tr + f_cal < 1):
        raise DataError("train_fraction and calibration_fraction must be > 0 and sum to < 1")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    part = pd.Series("eval", index=df.index)
    for _, idx in df.groupby(["date", "direction"]).groups.items():   # stratified by day and corridor
        idx = rng.permutation(np.asarray(idx))
        n_tr, n_cal = int(round(f_tr * len(idx))), int(round(f_cal * len(idx)))
        part[idx[:n_tr]] = "train"
        part[idx[n_tr:n_tr + n_cal]] = "cal"
    return part


def split(df, cfg=None):
    """(train_dates, calibration_dates, eval_dates). With "within_day" each list holds every date."""
    cfg = cfg or load_config()
    if split_mode(df, cfg) == "by_date":
        return _date_lists(df, cfg)
    dates = sorted(df["date"].unique())
    return dates, dates, dates


def day(df, date, part="eval") -> pd.DataFrame:
    """Flights of one date (and part), ready for planning, sorted by departure time."""
    d = df[df["date"] == date]
    if part is not None and "part" in d:
        d = d[d["part"] == part]
    d = d.sort_values("sched").reset_index(drop=True)
    if d.empty:
        raise DataError(f"No {part or ''} flights on {date}")
    return d


def summary(df=None) -> str:
    df = load_flights() if df is None else df
    mode = split_mode(df)
    n = df["part"].value_counts()
    lines = [f"{len(df)} flights, {df['date'].nunique()} date(s), {len(set(df.origin) | set(df.dest))} airports",
             "corridors: " + ", ".join(f"{k} ({v})" for k, v in df["direction"].value_counts().items()),
             f"split: {mode} -> train {n.get('train', 0)}, calibration {n.get('cal', 0)}, "
             f"evaluation / dashboard {n.get('eval', 0)} flights",
             f"evaluation date(s): {sorted(df.loc[df.part == 'eval', 'date'].unique())}",
             f"delay: mean {df.delay.mean():.1f} min, median {df.delay.median():.1f} min",
             f"optional features present: {[c for c in FEATURES_NUM_OPTIONAL if c in df]}"]
    return "\n".join(lines)
