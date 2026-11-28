"""E3 - Sensitivity analysis and the fuel/delay trade-off.

(a) failure penalty: when does uncertainty-aware planning pay off?
(b) maximum loiter time at the rendezvous (timing recourse)
(c) formation benefit eta
(d) multi-objective view: sweep max allowed delay -> Pareto front fuel saving vs. delay
(e) risk aversion lambda in v = E[s] - lambda*Std[s] at a high failure penalty
(f) delay cost: fuel-equivalent price of one minute of induced arrival delay
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DEFAULT, RESULTS, evaluate_planners, mean_ci, trained_models
from ffp.config import with_

models = trained_models()
gbm = [m for m in models if m.kind in ("gbm_l2", "gbm_l1")]
SEEDS = None  # = the evaluation days of data/dataset.json


def summarise(R, **tag):
    out = []
    for (model, mode), g in R.groupby(["model", "mode"]):
        m, ci = mean_ci(g["saving_pct"])
        out.append({**tag, "model": model, "mode": mode, "saving_pct": m, "ci95": ci,
                    "n_pairs": g["n_pairs"].mean(), "success_rate": g["success_rate"].mean(),
                    "extra_delay_min": g["mean_extra_delay_paired"].mean()})
    return out


rows = []
for fp in [0, 1000, 2500, 5000, 10000]:
    rows += summarise(evaluate_planners(gbm, with_(DEFAULT, fail_penalty=fp), SEEDS), sweep="fail_penalty", value=fp)
for lo in [0, 5, 10, 20, 30]:
    rows += summarise(evaluate_planners(gbm, with_(DEFAULT, loiter_max=lo), SEEDS), sweep="loiter_max", value=lo)
for dc in [0, 20, 50, 100, 200]:
    rows += summarise(evaluate_planners(gbm, with_(DEFAULT, delay_cost=dc), SEEDS, modes=("expected",)),
                      sweep="delay_cost", value=dc)
for eta in [0.03, 0.05, 0.07, 0.10]:
    rows += summarise(evaluate_planners(gbm, with_(DEFAULT, eta=eta), SEEDS), sweep="eta", value=eta)
for md in [10, 20, 30, 45, 60, 90]:
    p = with_(DEFAULT, max_delay=md, max_hold=md)
    rows += summarise(evaluate_planners(gbm, p, SEEDS, modes=("expected",)), sweep="max_delay", value=md)
for lam in [0.0, 0.25, 0.5, 1.0]:
    p = with_(DEFAULT, fail_penalty=5000, risk_aversion=lam)
    rows += summarise(evaluate_planners(gbm, p, SEEDS, modes=("expected",), oracle=False), sweep="risk_aversion", value=lam)
S = pd.DataFrame(rows)
S.to_csv(RESULTS / "e3_sensitivity.csv", index=False)
pd.set_option("display.width", 200)
print(S.round(3).to_string())

fig, axs = plt.subplots(2, 2, figsize=(11, 8))
style = {"deterministic": "-o", "expected": "--s", "oracle": ":k^"}
for ax, sweep, xl in zip(axs.flat[:3], ["fail_penalty", "loiter_max", "eta"],
                         ["failure penalty [kg]", "max loiter at rendezvous [min]", "formation benefit eta"]):
    d = S[S.sweep == sweep]
    for (model, mode), g in d.groupby(["model", "mode"]):
        if model.startswith("oracle") or model.startswith("GBM"):
            ax.errorbar(g["value"], g["saving_pct"], yerr=g["ci95"], fmt=style[mode], ms=4, capsize=2,
                        label=f"{model} | {mode}" if mode != "oracle" else "oracle")
    ax.set(xlabel=xl, ylabel="realised saving [%]")
    ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
ax = axs[1, 1]
d = S[(S.sweep == "max_delay") & (S["mode"] != "oracle")]
for model, g in d.groupby("model"):
    ax.plot(g["extra_delay_min"], g["saving_pct"], "-o", label=model)
    for _, r in g.iterrows():
        ax.annotate(f"{int(r.value)}", (r.extra_delay_min, r.saving_pct), fontsize=7, xytext=(3, -8),
                    textcoords="offset points")
ax.set(xlabel="mean planned extra delay of paired flights [min]", ylabel="realised saving [%]",
       title="Fuel vs. delay trade-off (labels: max delay)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "e3_sensitivity.png", dpi=150)
