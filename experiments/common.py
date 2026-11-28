"""Shared helpers: dataset access, model training (cached) and the evaluation loop."""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ffp import dataset  # noqa: E402
from ffp.config import DEFAULT, LEGACY, Params  # noqa: E402,F401
from ffp.formation import candidate_groups, plan_day  # noqa: E402
from ffp.predict import default_models  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
MODEL_FILE = RESULTS / "models.pkl"

_FLIGHTS = None


def flights():
    """The whole dataset (cached), from data/flights.csv."""
    global _FLIGHTS
    if _FLIGHTS is None:
        _FLIGHTS = dataset.load_flights()
    return _FLIGHTS


def dates():
    """(train_dates, calibration_dates, eval_dates) from data/dataset.json."""
    return dataset.split(flights())


def split_history():
    """Train / calibration / test flights (test = the flights that are planned)."""
    df = flights()
    return df[df.part == "train"], df[df.part == "cal"], df[df.part == "eval"]


def trained_models(cache=True):
    """The delay models, trained on the training days; retrained when the data change."""
    fp = dataset.fingerprint()
    flights()                              # loads the airport tables as a side effect
    if cache and MODEL_FILE.exists():
        try:
            with open(MODEL_FILE, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, dict) and obj.get("fingerprint") == fp:
                return obj["models"]
        except Exception:                  # incompatible pickle (other library versions): retrain
            pass
    tr, cal, _ = split_history()
    print(f"Training delay models on {len(tr)} flights ({len(cal)} for calibration)...", flush=True)
    models = [m.fit(tr, cal) for m in default_models()]
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"fingerprint": fp, "models": models}, f)
    return models


_CAND_CACHE: dict = {}
_GEOM_KEYS = ("eta", "eta_decay", "rotate_leader", "max_detour", "k_max", "geometry", "max_extend")


def candidates(p: Params, date: str, subset=None, part="eval"):
    """Flights of ``date`` (one part) and their candidate formations (cached: delay-free)."""
    key = (date, subset, part) + tuple(getattr(p, k) for k in _GEOM_KEYS)
    if key not in _CAND_CACHE:
        if len(_CAND_CACHE) > 60:
            _CAND_CACHE.clear()
        df = dataset.day(flights(), date, part)
        if subset is not None and subset < len(df):
            df = df.sample(subset, random_state=0).sort_values("sched").reset_index(drop=True)
        _CAND_CACHE[key] = (df, candidate_groups(df, p))
    return _CAND_CACHE[key]


def eval_dates():
    return dates()[2]


def calibration_dates():
    return dates()[1]


def evaluate_planners(models, p: Params = DEFAULT, days=None, modes=("deterministic", "expected"),
                      matcher="milp", oracle=True, part="eval"):
    """Run every (model, mode) planner on every evaluation day; one row per run."""
    days = eval_dates() if days is None else days
    rows = []
    for d in days:
        df, cands = candidates(p, d, part=part)
        seed = int(pd.Timestamp(d).strftime("%Y%m%d"))
        if oracle:
            r, _ = plan_day(df, cands, p, df["delay"].to_numpy(), "deterministic", selector=matcher)
            rows.append({"day": d, "model": "oracle (true delays)", "mode": "oracle", **r})
        for m in models:
            eps_hat = m.predict(df)
            for mode in modes:
                rng = np.random.default_rng(seed)
                r, _ = plan_day(df, cands, p, eps_hat, mode, m, rng, selector=matcher)
                rows.append({"day": d, "model": m.name, "mode": mode, **r})
    out = pd.DataFrame(rows)
    return out.drop(columns=["groups_by_size"], errors="ignore")


def mean_ci(x):
    """Mean and 95% half-width; the half-width is 0 when there is only one day."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def save_json(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)
