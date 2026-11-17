"""Shared helpers for experiment scripts: model training and the Monte-Carlo loop."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ffp.config import DEFAULT, LEGACY, Params  # noqa: E402
from ffp.data import historical_flights, sample_instance  # noqa: E402
from ffp.formation import candidate_groups, plan_day  # noqa: E402
from ffp.predict import default_models  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED_HIST = 0
N_TRAIN, N_CAL, N_TEST = 20_000, 5_000, 5_000
INSTANCE_SEEDS = range(1000, 1040)  # 40 evaluation days, disjoint from training data


def split_history():
    h = historical_flights(N_TRAIN + N_CAL + N_TEST, SEED_HIST)
    return h.iloc[:N_TRAIN], h.iloc[N_TRAIN:N_TRAIN + N_CAL], h.iloc[N_TRAIN + N_CAL:]


def trained_models(cache=True):
    path = RESULTS / "models.pkl"
    if cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    tr, cal, _ = split_history()
    models = [m.fit(tr, cal) for m in default_models()]
    with open(path, "wb") as f:
        pickle.dump(models, f)
    return models


_CAND_CACHE: dict = {}
_GEOM_KEYS = ("n_flights", "bank_minutes", "eta", "eta_decay", "rotate_leader", "max_detour", "k_max", "geometry",
              "max_extend")


def candidates(p: Params, seed: int):
    """Day ``seed`` and its candidate groups (cached: geometry does not depend on delays)."""
    key = (seed,) + tuple(getattr(p, k) for k in _GEOM_KEYS)
    if key not in _CAND_CACHE:
        if len(_CAND_CACHE) > 120:
            _CAND_CACHE.clear()
        df = sample_instance(p, seed)
        _CAND_CACHE[key] = (df, candidate_groups(df, p))
    return _CAND_CACHE[key]


def evaluate_planners(models, p: Params = DEFAULT, seeds=INSTANCE_SEEDS, modes=("deterministic", "expected"),
                      matcher="milp", oracle=True):
    """Run every (model, mode) planner on every day; return a long DataFrame (one row per run)."""
    rows = []
    for s in seeds:
        df, cands = candidates(p, s)
        if oracle:
            r, _ = plan_day(df, cands, p, df["delay"].to_numpy(), "deterministic", selector=matcher)
            rows.append({"seed": s, "model": "oracle (true delays)", "mode": "oracle", **r})
        for m in models:
            eps_hat = m.predict(df)
            for mode in modes:
                rng = np.random.default_rng(s)
                r, _ = plan_day(df, cands, p, eps_hat, mode, m, rng, selector=matcher)
                rows.append({"seed": s, "model": m.name, "mode": mode, **r})
    out = pd.DataFrame(rows)
    return out.drop(columns=["groups_by_size"], errors="ignore")


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def save_json(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)
