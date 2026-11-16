"""E1 - Stage-1 accuracy: standard metrics vs. a decision-aware metric.

Standard metrics (MAE/RMSE/R2) score the delay *level*. The pairing decision only uses
*differences* of forecasts between two flights, so we also report the rendezvous
probability: P(|r_i - r_j| <= sync_tol) over random pairs of test flights, where r is the
forecast residual. Also checks calibration of the predicted residual distributions.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DEFAULT, RESULTS, split_history, trained_models
from ffp.predict import metrics

rng = np.random.default_rng(0)
_, _, test = split_history()
models = trained_models()
y = test["delay"].to_numpy()
pairs = rng.integers(0, len(test), (50_000, 2))
rows = []
for m in models:
    yhat = m.predict(test)
    r = y - yhat
    d = np.abs(r[pairs[:, 0]] - r[pairs[:, 1]])
    # coverage of the central 80% predictive interval from the residual model
    R = m.sample_residuals(test, 400, rng)
    lo, hi = np.quantile(R, 0.1, axis=1), np.quantile(R, 0.9, axis=1)
    rows.append({"model": m.name, **metrics(y, yhat),
                 "P_sync(10min)": np.mean(d <= DEFAULT.sync_tol),
                 "P_sync(5min)": np.mean(d <= 5),
                 "median |r_i-r_j|": np.median(d),
                 "80% PI coverage": np.mean((r >= lo) & (r <= hi))})
tab = pd.DataFrame(rows).set_index("model")
tab.to_csv(RESULTS / "e1_prediction_metrics.csv")
print(tab.round(3).to_string())

# figure: residual distributions
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.linspace(-60, 100, 120)
for m in models[1:]:
    ax[0].hist(y - m.predict(test), bins=bins, histtype="step", density=True, label=m.name)
ax[0].axvline(0, color="k", lw=0.6)
ax[0].set(xlabel="residual: true - predicted delay [min]", ylabel="density", title="Forecast residuals (test set)")
ax[0].legend(fontsize=8)
x = np.arange(len(tab))
ax[1].bar(x - 0.2, tab["RMSE"], 0.4, label="RMSE [min]")
ax2 = ax[1].twinx()
ax2.bar(x + 0.2, tab["P_sync(10min)"], 0.4, color="tab:orange", label="P(|r_i-r_j|<=10)")
ax[1].set_xticks(x, [n.replace(" (", "\n(") for n in tab.index], fontsize=7)
ax[1].set_ylabel("RMSE [min]")
ax2.set_ylabel("rendezvous probability", color="tab:orange")
ax[1].set_title("Accuracy metric vs. decision-aware metric")
fig.tight_layout()
fig.savefig(RESULTS / "e1_prediction.png", dpi=150)
