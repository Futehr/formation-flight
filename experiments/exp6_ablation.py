"""E6 - Ablation: what does each new model component change?

Starting from model v1 (pairs, planar distances, fixed timing tolerance, no separation),
components are added one at a time until the full model v2 is reached:

    v1  ->  + great-circle geometry  ->  + slot timing (departure slots, speed control,
    loiter)  ->  + formations of up to 3 aircraft  ->  + separation constraints  (= v2)

Then variations of v2: up to 4 aircraft, leader rotation, decreasing benefit for rear
positions (eta_decay = 0.8). Same evaluation days, GBM(absolute loss) predictor, deterministic and
expected-value planners plus the oracle.
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import DEFAULT, LEGACY, RESULTS, evaluate_planners, mean_ci, trained_models
from ffp.config import with_
from ffp.dataset import fingerprint

SEEDS = None  # = the evaluation days of data/dataset.json
gbm = [m for m in trained_models() if m.kind == "gbm_l1"]

steps = [
    ("v1: pairs, planar, tolerance", LEGACY),
    ("+ great-circle geometry", with_(LEGACY, geometry="sphere", refine_sphere=True)),
    ("+ slot timing & speed control", with_(LEGACY, geometry="sphere", refine_sphere=True, timing="slot")),
    ("+ formations up to 3", with_(DEFAULT, sep_km=0.0, sep_min=0.0)),
    ("+ separation (= v2)", DEFAULT),
    ("v2, up to 4 aircraft", with_(DEFAULT, k_max=4)),
    ("v2, leader rotation", with_(DEFAULT, rotate_leader=True)),
    ("v2, eta_decay = 0.8", with_(DEFAULT, eta_decay=0.8)),
]
out_csv = RESULTS / "e6_ablation.csv"
FP = fingerprint()
done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["variant", "data"])
if "data" not in done.columns:
    done["data"] = ""
done = done[done["data"] == FP]                    # results of other data are discarded
rows = done.to_dict("records")
for name, p in steps:
    if name in set(done["variant"]):
        continue                                   # resume: variant already computed on the same data
    R = evaluate_planners(gbm, p, SEEDS)
    for mode, g in R.groupby("mode"):
        m, ci = mean_ci(g["saving_pct"])
        rows.append({"variant": name, "mode": mode, "days": len(g), "saving_pct": m, "ci95": ci,
                     "groups": g["n_groups"].mean(), "aircraft_in_formation": g["n_in_formation"].mean(),
                     "mean_group_size": g["mean_group_size"].mean(), "success_rate": g["success_rate"].mean(),
                     "extra_delay_min": g["mean_extra_delay_paired"].mean(),
                     "separation_conflicts": g["separation_conflicts"].mean(),
                     "refine_gain_kg": g["refine_gain_kg"].mean(), "data": FP})
    pd.DataFrame(rows).to_csv(out_csv, index=False)   # save after every variant
    print(name, "done", flush=True)
A = pd.DataFrame(rows).drop(columns="data")
pd.set_option("display.width", 220)
print(A.round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 4.6))
names = [n for n, _ in steps]
w = 0.27
for j, (mode, col) in enumerate([("deterministic", "#185FA5"), ("expected", "#1D9E75"), ("oracle", "#444444")]):
    d = A[A["mode"] == mode].set_index("variant").reindex(names)
    ax.bar([i + (j - 1) * w for i in range(len(names))], d["saving_pct"], w, yerr=d["ci95"], color=col,
           label=mode if mode != "oracle" else "oracle (true delays)", capsize=2)
ax.axvline(4.5, color="k", lw=0.6, ls=":")
ax.set_xticks(range(len(names)), [n.replace(", ", ",\n").replace(" (", "\n(") for n in names], fontsize=8)
ax.set_ylabel("realised fuel saving [%]")
ax.set_title("Ablation: adding model components one at a time (left of dotted line), then v2 variations")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "e6_ablation.png", dpi=150)
