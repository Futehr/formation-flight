"""E5 - Extension: tune the predictor for the decision, not for accuracy.

Train GBM quantile regressors for alpha in {0.3,...,0.7}. Pick alpha by downstream
realised saving on *validation* days, then report on held-out *test* days, next to
the RMSE-selected model. Shows the accuracy-optimal and decision-optimal predictors differ.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline

from common import DEFAULT, RESULTS, evaluate_planners, mean_ci, split_history, trained_models
from ffp.predict import DelayModel, _encoder, metrics

tr, cal, te = split_history()
VAL, TEST = range(2000, 2020), range(1000, 1040)


class QuantileModel(DelayModel):
    def __init__(self, alpha):
        super().__init__(f"GBM quantile a={alpha:.2f}", "q")
        self.alpha = alpha

    def _make(self):
        return make_pipeline(_encoder(), HistGradientBoostingRegressor(
            loss="quantile", quantile=self.alpha, max_iter=400, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=40, random_state=0))


alphas = [0.3, 0.4, 0.5, 0.6, 0.7]
qms = [QuantileModel(a).fit(tr, cal) for a in alphas]
rows = []
for m in qms:
    acc = metrics(te["delay"].to_numpy(), m.predict(te))
    val = evaluate_planners([m], DEFAULT, VAL, modes=("deterministic",), oracle=False)
    rows.append({"alpha": m.alpha, "RMSE": acc["RMSE"], "MAE": acc["MAE"],
                 "val_saving_pct": val["saving_pct"].mean()})
A = pd.DataFrame(rows)
best_dec = qms[int(A["val_saving_pct"].idxmax())]
best_acc = qms[int(A["RMSE"].idxmin())]
gbm_l2 = [m for m in trained_models() if m.kind == "gbm_l2"][0]
test = evaluate_planners([gbm_l2, best_acc, best_dec] if best_acc is not best_dec else [gbm_l2, best_dec],
                         DEFAULT, TEST, modes=("deterministic",), oracle=False)
res = {n: mean_ci(g["saving_pct"]) for n, g in test.groupby("model")}
A.to_csv(RESULTS / "e5_alpha_sweep.csv", index=False)
print(A.round(3).to_string())
print("selected by RMSE  :", best_acc.name)
print("selected by decision (validation days):", best_dec.name)
for n, (mu, ci) in res.items():
    print(f"test days  {n:28s} saving = {mu:.3f} ± {ci:.3f} %")
pd.DataFrame([{"model": n, "test_saving_pct": mu, "ci95": ci} for n, (mu, ci) in res.items()]).to_csv(
    RESULTS / "e5_test.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(A["alpha"], A["val_saving_pct"], "-o", color="tab:green", label="decision: saving on validation days")
ax.set(xlabel="quantile level alpha of the point forecast", ylabel="realised saving [%]")
ax2 = ax.twinx()
ax2.plot(A["alpha"], A["RMSE"], "--s", color="tab:blue", label="accuracy: test RMSE")
ax2.set_ylabel("RMSE [min]", color="tab:blue")
ax.set_title("Decision-optimal vs. accuracy-optimal forecast")
fig.legend(loc="upper right", fontsize=8, bbox_to_anchor=(0.88, 0.88))
fig.tight_layout()
fig.savefig(RESULTS / "e5_decision_tuning.png", dpi=150)
