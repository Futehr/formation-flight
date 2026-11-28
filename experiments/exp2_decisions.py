"""E2 - Downstream decision quality of every (predictor, planner) combination.

40 evaluation days x 80 flights. Reports realised fuel saving (% of total solo fuel),
number of formations, rendezvous success rate, planned-vs-realised value, and paired
differences against the deterministic GBM(squared loss) planner (the 'best RMSE' choice).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DEFAULT, RESULTS, evaluate_planners, mean_ci, trained_models

models = trained_models()
R = evaluate_planners(models, DEFAULT)
R.to_csv(RESULTS / "e2_raw.csv", index=False)

R["planner"] = R["model"] + " | " + R["mode"]
ref = R[R.planner == "GBM (squared loss) | deterministic"].set_index("day")["saving_pct"]
rows = []
for name, g in R.groupby("planner", sort=False):
    g = g.set_index("day")
    m, ci = mean_ci(g["saving_pct"])
    dm, dci = mean_ci(g["saving_pct"] - ref)
    rows.append({"planner": name, "saving_pct": m, "ci95": ci, "diff_vs_GBM_L2_det": dm, "diff_ci95": dci,
                 "n_groups": g["n_groups"].mean(), "aircraft_in_formation": g["n_in_formation"].mean(),
                 "mean_group_size": g["mean_group_size"].mean(), "success_rate": g["success_rate"].mean(),
                 "planned_t": g["planned_value_kg"].mean() / 1e3, "realised_t": g["saving_kg"].mean() / 1e3,
                 "extra_delay_min": g["mean_extra_delay_paired"].mean()})
tab = pd.DataFrame(rows).set_index("planner")
tab.to_csv(RESULTS / "e2_decision_summary.csv")
pd.set_option("display.width", 220)
print(tab.round(3).to_string())

# figure 1: realised saving per planner
fig, ax = plt.subplots(figsize=(9, 4.2))
t = tab.drop(index=[i for i in tab.index if i.startswith("oracle")])
colors = ["tab:blue" if "deterministic" in i else "tab:green" for i in t.index]
ax.barh(range(len(t)), t["saving_pct"], xerr=t["ci95"], color=colors)
ax.axvline(tab.loc["oracle (true delays) | oracle", "saving_pct"], color="k", ls="--", label="oracle (perfect delays)")
ax.set_yticks(range(len(t)), t.index, fontsize=8)
ax.set_xlabel("realised fuel saving [% of total solo fuel], mean ± 95% CI over the evaluation days")
ax.legend(loc="lower right")
ax.set_title("Downstream decision quality (blue: deterministic, green: expected-value planner)")
fig.tight_layout()
fig.savefig(RESULTS / "e2_decisions.png", dpi=150)

# figure 2: planned vs realised value
fig, ax = plt.subplots(figsize=(5, 4.4))
for name, row in t.iterrows():
    mk = "o" if "deterministic" in name else "s"
    ax.scatter(row["planned_t"], row["realised_t"], marker=mk, label=name)
lim = [0, max(t["planned_t"].max(), t["realised_t"].max()) * 1.1]
ax.plot(lim, lim, "k:", lw=0.8)
ax.set(xlim=lim, ylim=lim, xlabel="planned saving [t/day]", ylabel="realised saving [t/day]",
       title="Does the planner know what it will get?")
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(RESULTS / "e2_planned_vs_realised.png", dpi=150)
