"""E4 - Optimisation methods: validation and computational comparison.

(a) pair join/split subproblem (planar): own block-Weiszfeld and vectorised MM vs. cvxpy SOCP;
(b) groups of 3 on the sphere: chord-space convex surrogate (vectorised MM) vs. direct
    SLSQP optimisation on the sphere - how much is lost by the convex surrogate?
(c) group selection: exact set-packing MILP (HiGHS) vs. greedy, with separation constraints,
    for growing subsets of the evaluation day; plus networkx blossom for the pairs-only (v1) case.
"""
import time

import numpy as np
import pandas as pd

from common import DEFAULT, LEGACY, RESULTS, candidates, eval_dates, trained_models
from ffp.airports import XY
from ffp.config import with_
from ffp.formation import LL, SELECTORS, candidate_groups, conflicts, group_values, refine_on_sphere
from ffp.geo import gc_dist
from ffp.geometry import solve_pair_socp, solve_pair_weiszfeld, solve_pairs_mm_batch

# (a) ---------------------------------------------------------------------
DAY = eval_dates()[0]
trained_models()                       # loads the dataset and airport tables
df, _ = candidates(DEFAULT, DAY)
O = np.array([XY[o] for o in df.origin]); D = np.array([XY[d] for d in df.dest]); c = df.burn.to_numpy()
I, J = np.triu_indices(len(df), 1)
k = df.direction.to_numpy()[I] == df.direction.to_numpy()[J]
I, J = I[k][:150], J[k][:150]   # first 150 same-direction pairs
t = time.perf_counter(); _, _, fm = solve_pairs_mm_batch(O[I], D[I], O[J], D[J], c[I], c[J], DEFAULT.eta); t_mm = time.perf_counter() - t
gap_w, gap_mm, t_w, t_s = [], [], 0.0, 0.0
for n, (a, b) in enumerate(zip(I, J)):
    t = time.perf_counter(); w = solve_pair_weiszfeld(O[a], D[a], O[b], D[b], c[a], c[b], DEFAULT.eta); t_w += time.perf_counter() - t
    t = time.perf_counter(); s = solve_pair_socp(O[a], D[a], O[b], D[b], c[a], c[b], DEFAULT.eta, np.inf); t_s += time.perf_counter() - t
    gap_w.append((w.cost - s.cost) / s.cost); gap_mm.append((fm[n] - s.cost) / s.cost)
sub = pd.DataFrame({
    "method": ["cvxpy SOCP (Clarabel)", "block Weiszfeld (ours)", "vectorised MM (ours)"],
    "pairs": [len(I)] * 3, "total_time_s": [t_s, t_w, t_mm],
    "max_rel_gap_vs_SOCP": [0.0, np.max(np.abs(gap_w)), np.max(np.abs(gap_mm))],
    "mean_rel_gap_vs_SOCP": [0.0, np.mean(gap_w), np.mean(gap_mm)],
})
print(sub.to_string()); sub.to_csv(RESULTS / "e4_subproblem_solvers.csv", index=False)

# (b) ---------------------------------------------------------------------
_, cands = candidates(DEFAULT, DAY)
gs = cands.sets[3]
rng = np.random.default_rng(0)
pick = rng.choice(len(gs), min(200, len(gs)), replace=False)
Oll = np.array([LL[o] for o in df.origin]); Dll = np.array([LL[d] for d in df.dest])
gaps, t_ref = [], 0.0
for g in pick:
    mem = gs.members[g]
    w = (gs.c[g] * (1 - gs.eta[g])).sum()
    t = time.perf_counter()
    Jr, Sr = refine_on_sphere(Oll[mem], Dll[mem], gs.c[g], w, gs.J[g], gs.S[g], np.inf)
    t_ref += time.perf_counter() - t
    cost = lambda J_, S_: float((gs.c[g] * (gc_dist(Oll[mem], J_) + gc_dist(S_, Dll[mem]))).sum()  # noqa: E731
                                + w * gc_dist(J_, S_))
    gaps.append(cost(gs.J[g], gs.S[g]) - cost(Jr, Sr))          # kg lost by the surrogate
gaps = np.array(gaps)
sph = pd.DataFrame([{"groups_of_3": len(pick), "mean_loss_kg": gaps.mean(), "max_loss_kg": gaps.max(),
                     "mean_loss_share_of_saving": float(np.mean(gaps / gs.saving[pick])),
                     "slsqp_time_per_group_s": t_ref / len(pick)}])
print(sph.to_string()); sph.to_csv(RESULTS / "e4_sphere_refinement.csv", index=False)

# (c) ---------------------------------------------------------------------
m = [m for m in trained_models() if m.kind == "gbm_l1"][0]
rows = []
n_all = len(df)
sizes = sorted({min(40, n_all), min(70, n_all), n_all})
for variant, base in [("v2 (groups<=3, separation)", DEFAULT), ("v1 (pairs only)", LEGACY)]:
    for n_fl in sizes:
        d, cg = candidates(base, DAY, subset=n_fl)
        eh = m.predict(d)
        edges = group_values(cg, d, eh, base, "expected", m, np.random.default_rng(0))
        conf = conflicts(cg, edges, base)
        for name, f in SELECTORS.items():
            try:
                t = time.perf_counter(); ch = f(len(d), cg, edges, conf); dt = time.perf_counter() - t
            except ValueError:
                continue
            rows.append({"variant": variant, "n_flights": len(d), "selector": name,
                         "candidate_groups": len(edges), "conflicts": len(conf), "time_s": dt,
                         "objective_t": sum(v for _, _, v, _ in ch) / 1e3})
M = pd.DataFrame(rows)
M.to_csv(RESULTS / "e4_matching_raw.csv", index=False)
summ = M.groupby(["variant", "n_flights", "selector"])[["candidate_groups", "conflicts", "time_s", "objective_t"]].mean()
opt = summ.xs("milp", level="selector")["objective_t"]
summ["obj_gap_vs_milp_%"] = [100 * (opt[(v, n)] - r) / opt[(v, n)] for (v, n, _), r in summ["objective_t"].items()]
print(summ.round(4).to_string()); summ.to_csv(RESULTS / "e4_matching_summary.csv")
