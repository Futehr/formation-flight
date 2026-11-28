"""E5 - Extension: tune the predictor for the decision, not for accuracy.

Repeated for two objectives: fuel only, and fuel + a delay cost of 25 kg-equivalent per
minute of induced passenger delay (a high-quantile forecast protects rendezvous by planning
later slots, which costs delay).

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
from ffp.config import with_
from ffp.predict import DelayModel, metrics

tr, cal, te = split_history()
from common import calibration_dates, eval_dates  # noqa: E402
VAL, TEST = calibration_dates(), eval_dates()   # choose alpha on the calibration flights, report on the evaluation flights


class QuantileModel(DelayModel):
    def __init__(self, alpha):
        super().__init__(f"GBM quantile a={alpha:.2f}", "q")
        self.alpha = alpha

    def _make(self):
        leaf = int(np.clip(self.n_train // 25, 5, 40))
        small = self.n_train < 5000
        return make_pipeline(self._enc(), HistGradientBoostingRegressor(
            loss="quantile", quantile=self.alpha, max_iter=400, learning_rate=0.05,
            max_leaf_nodes=8 if small else 31, min_samples_leaf=leaf, early_stopping=small,
            validation_fraction=0.2, n_iter_no_change=20, random_state=0))


alphas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
qms = [QuantileModel(a).fit(tr, cal) for a in alphas]
gbm_l2 = [m for m in trained_models() if m.kind == "gbm_l2"][0]
acc = {m.alpha: metrics(te["delay"].to_numpy(), m.predict(te)) for m in qms}
best_acc = min(qms, key=lambda m: acc[m.alpha]["RMSE"])

sweep, test_rows = [], []
for dcost in [0.0, 25.0]:                       # (a) fuel only, (b) fuel + 25 kg-equivalent per delay minute
    p = with_(DEFAULT, delay_cost=dcost)
    for m in qms:
        val = evaluate_planners([m], p, VAL, modes=("deterministic",), oracle=False, part="cal")
        sweep.append({"delay_cost": dcost, "alpha": m.alpha, "RMSE": acc[m.alpha]["RMSE"], "MAE": acc[m.alpha]["MAE"],
                      "val_saving_pct": val["saving_pct"].mean(), "val_extra_delay_min": val["mean_extra_delay_paired"].mean()})
    S = pd.DataFrame(sweep)
    Sd = S[S.delay_cost == dcost].reset_index(drop=True)
    best_dec = qms[int(Sd["val_saving_pct"].idxmax())]
    cands = [gbm_l2, best_acc] + ([best_dec] if best_dec is not best_acc else [])
    test = evaluate_planners(cands, p, TEST, modes=("deterministic",), oracle=False)
    piv = test.pivot_table(index="day", columns="model", values="saving_pct")
    for m in cands:
        g = test[test.model == m.name]
        mu, ci = mean_ci(g["saving_pct"])
        role = ("decision-tuned" if m is best_dec else "") + (" RMSE-tuned" if m is best_acc else "")
        if m is gbm_l2:
            role = "best-RMSE model class (GBM squared loss)"
        test_rows.append({"delay_cost": dcost, "model": m.name, "role": role.strip(), "test_saving_pct": mu, "ci95": ci,
                          "extra_delay_min": g["mean_extra_delay_paired"].mean(),
                          "paired_diff_vs_RMSE_tuned": mean_ci(piv[m.name] - piv[best_acc.name])[0],
                          "paired_ci95": mean_ci(piv[m.name] - piv[best_acc.name])[1]})
    print(f"delay cost {dcost}: RMSE picks a={best_acc.alpha}, decision picks a={best_dec.alpha}", flush=True)

A = pd.DataFrame(sweep)
T = pd.DataFrame(test_rows)
A.to_csv(RESULTS / "e5_alpha_sweep.csv", index=False)
T.to_csv(RESULTS / "e5_test.csv", index=False)
pd.set_option("display.width", 200)
print(A.round(3).to_string())
print(T.round(3).to_string())

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, dcost in zip(axs, [0.0, 25.0]):
    d = A[A.delay_cost == dcost]
    ax.plot(d["alpha"], d["val_saving_pct"], "-o", color="tab:green", label="decision: net saving on validation days")
    ax.set(xlabel="quantile level alpha of the point forecast", ylabel="net saving [%]",
           title=f"delay cost {dcost:g} kg/min")
    ax2 = ax.twinx()
    ax2.plot(d["alpha"], d["RMSE"], "--s", color="tab:blue", label="accuracy: test RMSE")
    ax2.set_ylabel("RMSE [min]", color="tab:blue")
    if dcost == 0:
        ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Decision-optimal vs. accuracy-optimal forecast")
fig.tight_layout()
fig.savefig(RESULTS / "e5_decision_tuning.png", dpi=150)
