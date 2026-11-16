"""Shared helpers for experiment scripts: model training and the Monte-Carlo loop."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ffp.config import DEFAULT, Params  # noqa: E402
from ffp.data import historical_flights, sample_instance  # noqa: E402
from ffp.planner import candidate_pairs, plan_and_execute  # noqa: E402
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


def evaluate_planners(models, p: Params = DEFAULT, seeds=INSTANCE_SEEDS, modes=("deterministic", "expected"),
                      matcher="milp", oracle=True):
    """Run every (model, mode) planner on every instance; return a long DataFrame."""
    rows = []
    for s in seeds:
        df = sample_instance(p, s)
        cands = candidate_pairs(df, p)
        if oracle:
            r, _ = plan_and_execute(df, cands, p, df["delay"].to_numpy(), "deterministic", matcher=matcher)
            rows.append({"seed": s, "model": "oracle (true delays)", "mode": "oracle", **r})
        for m in models:
            eps_hat = m.predict(df)
            for mode in modes:
                rng = np.random.default_rng(s)
                r, _ = plan_and_execute(df, cands, p, eps_hat, mode, m, rng, matcher=matcher)
                rows.append({"seed": s, "model": m.name, "mode": mode, **r})
    return pd.DataFrame(rows)


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def save_json(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)
