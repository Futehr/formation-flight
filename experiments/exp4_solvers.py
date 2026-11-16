"""E4 - Optimisation methods: validation and computational comparison.

(a) join/split subproblem: own block-Weiszfeld and vectorised MM vs. cvxpy SOCP
    (objective gap, runtime) on all candidate pairs of one instance;
(b) matching: exact MILP (HiGHS) vs. networkx blossom vs. greedy, objective and runtime.
"""
import time

import numpy as np
import pandas as pd

from common import DEFAULT, RESULTS, trained_models
from ffp.airports import XY
from ffp.data import sample_instance
from ffp.geometry import solve_pair_socp, solve_pair_weiszfeld, solve_pairs_mm_batch
from ffp.planner import MATCHERS, candidate_pairs, execute, pair_values

# (a) ---------------------------------------------------------------------
df = sample_instance(DEFAULT, 1000)
O = np.array([XY[o] for o in df.origin]); D = np.array([XY[d] for d in df.dest]); c = df.burn.to_numpy()
I, J = np.triu_indices(len(df), 1)
k = df.direction.to_numpy()[I] == df.direction.to_numpy()[J]
I, J = I[k][:150], J[k][:150]
t = time.perf_counter(); Jm, Sm, fm = solve_pairs_mm_batch(O[I], D[I], O[J], D[J], c[I], c[J], DEFAULT.eta); t_mm = time.perf_counter() - t
gap_w, gap_mm, t_w, t_s = [], [], 0.0, 0.0
for n, (a, b) in enumerate(zip(I, J)):
    t = time.perf_counter(); w = solve_pair_weiszfeld(O[a], D[a], O[b], D[b], c[a], c[b], DEFAULT.eta); t_w += time.perf_counter() - t
    t = time.perf_counter(); s = solve_pair_socp(O[a], D[a], O[b], D[b], c[a], c[b], DEFAULT.eta, np.inf); t_s += time.perf_counter() - t
    gap_w.append((w.cost - s.cost) / s.cost); gap_mm.append((fm[n] - s.cost) / s.cost)
sub = pd.DataFrame({
    "method": ["cvxpy SOCP (Clarabel)", "block Weiszfeld (ours)", "vectorised MM (ours)"],
    "pairs": [len(I)] * 3,
    "total_time_s": [t_s, t_w, t_mm],
    "max_rel_gap_vs_SOCP": [0.0, np.max(np.abs(gap_w)), np.max(np.abs(gap_mm))],
    "mean_rel_gap_vs_SOCP": [0.0, np.mean(gap_w), np.mean(gap_mm)],
})
print(sub.to_string()); sub.to_csv(RESULTS / "e4_subproblem_solvers.csv", index=False)

# (b) ---------------------------------------------------------------------
m = [m for m in trained_models() if m.kind == "gbm_l1"][0]
rows = []
for n_fl in [40, 80, 160, 320]:
    p = DEFAULT.__class__(**{**DEFAULT.__dict__, "n_flights": n_fl})
    for s in range(1000, 1005):
        d = sample_instance(p, s)
        cands = candidate_pairs(d, p)
        eh = m.predict(d)
        edges = pair_values(cands, d, eh, p, "expected", m, np.random.default_rng(s))
        for name, f in MATCHERS.items():
            t = time.perf_counter(); ch = f(len(d), edges); dt = time.perf_counter() - t
            rows.append({"n_flights": n_fl, "seed": s, "matcher": name, "edges": len(edges), "time_s": dt,
                         "objective_t": sum(v for _, v, _ in ch) / 1e3,
                         "realised_t": execute(ch, d, eh, p)["saving_kg"] / 1e3})
M = pd.DataFrame(rows)
M.to_csv(RESULTS / "e4_matching_raw.csv", index=False)
summ = M.groupby(["n_flights", "matcher"])[["edges", "time_s", "objective_t", "realised_t"]].mean()
opt = summ.xs("milp", level="matcher")["objective_t"]
summ["obj_gap_vs_milp_%"] = [100 * (opt[n] - r) / opt[n] for (n, _), r in summ["objective_t"].items()]
print(summ.round(4).to_string()); summ.to_csv(RESULTS / "e4_matching_summary.csv")
