"""Departure-delay predictors (stage 1 of the pipeline).

Every model exposes
    predict(df)                     -> point forecast  (minutes)
    sample_residuals(df, n, rng)    -> (len(df), n) samples of (true - forecast)

Residual distributions are estimated on a held-out calibration split (Mondrian /
binned conformal style): a scale model sigma(x) ~ E|residual| is fitted (Poisson-loss GBM,
so it stays positive) on one half of the calibration data; the other half is binned by
predicted scale, and residuals for a new flight are resampled from the bin its own
predicted scale falls in. This keeps skewness and heteroscedasticity without the
over-dispersion caused by dividing and re-multiplying by a noisy scale estimate.
Constant models use a single pooled residual distribution.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES_CAT, FEATURES_NUM

N_BINS = 10


def _encoder():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CAT),
        ("num", StandardScaler(), FEATURES_NUM),
    ])


def _gbm(loss):
    return HistGradientBoostingRegressor(loss=loss, max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=40, random_state=0)


class DelayModel:
    """Point model + optional heteroscedastic scale model."""

    def __init__(self, name: str, kind: str, hetero: bool = True):
        self.name, self.kind, self.hetero = name, kind, hetero

    def _make(self):
        if self.kind == "linear":
            return make_pipeline(_encoder(), LinearRegression())
        if self.kind == "gbm_l2":
            return make_pipeline(_encoder(), _gbm("squared_error"))
        if self.kind == "gbm_l1":
            return make_pipeline(_encoder(), _gbm("absolute_error"))
        raise ValueError(self.kind)

    def fit(self, train: pd.DataFrame, cal: pd.DataFrame):
        X, y = train[FEATURES_CAT + FEATURES_NUM], train["delay"].to_numpy()
        if self.kind == "zero":
            self.const = 0.0
        elif self.kind == "mean":
            self.const = float(y.mean())
        else:
            self.model = self._make().fit(X, y)
        r = cal["delay"].to_numpy() - self.predict(cal)
        if self.hetero and self.kind not in ("zero", "mean"):
            h = len(cal) // 2
            Xc = cal[FEATURES_CAT + FEATURES_NUM]
            self.scale = make_pipeline(_encoder(), _gbm("poisson")).fit(Xc.iloc[:h], np.abs(r[:h]))
            s = self.scale.predict(Xc.iloc[h:])
            self.bin_edges = np.quantile(s, np.linspace(0, 1, N_BINS + 1)[1:-1])
            b = np.digitize(s, self.bin_edges)
            self.pools = [r[h:][b == k] for k in range(N_BINS)]
        else:
            self.scale = None
            self.pools = [r]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind in ("zero", "mean"):
            return np.full(len(df), self.const)
        return self.model.predict(df[FEATURES_CAT + FEATURES_NUM])

    def sigma(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted mean absolute residual (1 for constant models)."""
        if self.scale is None:
            return np.ones(len(df))
        return self.scale.predict(df[FEATURES_CAT + FEATURES_NUM])

    def sample_residuals(self, df, n, rng) -> np.ndarray:
        bins = np.zeros(len(df), int) if self.scale is None else np.digitize(self.sigma(df), self.bin_edges)
        out = np.empty((len(df), n))
        for i, k in enumerate(bins):
            pool = self.pools[k]
            out[i] = pool[rng.integers(0, len(pool), n)]
        return out


def default_models():
    return [
        DelayModel("schedule-only (0)", "zero"),
        DelayModel("historical mean", "mean"),
        DelayModel("linear", "linear"),
        DelayModel("GBM (squared loss)", "gbm_l2"),
        DelayModel("GBM (absolute loss)", "gbm_l1"),
    ]


def metrics(y, yhat):
    e = y - yhat
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)), "Bias": np.mean(e),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)}
