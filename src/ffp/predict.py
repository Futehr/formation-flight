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

from .dataset import FEATURES_CAT, numeric_features

N_BINS = 10


def _encoder(cat=FEATURES_CAT, num=("dep_hour", "congestion")):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)),
        ("num", StandardScaler(), list(num)),
    ])


def _gbm(loss, n_rows=20_000):
    """Gradient boosting; leaf size adapts to the amount of training data."""
    leaf = int(np.clip(n_rows // 25, 5, 40))
    small = n_rows < 5000                     # small data: shallower trees + early stopping
    return HistGradientBoostingRegressor(loss=loss, max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=8 if small else 31, min_samples_leaf=leaf,
                                         early_stopping=small, validation_fraction=0.2,
                                         n_iter_no_change=20, random_state=0)


class DelayModel:
    """Point model + optional heteroscedastic scale model."""

    def __init__(self, name: str, kind: str, hetero: bool = True):
        self.name, self.kind, self.hetero = name, kind, hetero

    def _enc(self):
        return _encoder(self.cat, self.num)

    def _make(self):
        if self.kind == "linear":
            return make_pipeline(self._enc(), LinearRegression())
        if self.kind == "gbm_l2":
            return make_pipeline(self._enc(), _gbm("squared_error", self.n_train))
        if self.kind == "gbm_l1":
            return make_pipeline(self._enc(), _gbm("absolute_error", self.n_train))
        raise ValueError(self.kind)

    @property
    def features(self):
        return self.cat + self.num

    def fit(self, train: pd.DataFrame, cal: pd.DataFrame):
        self.cat, self.num = list(FEATURES_CAT), numeric_features(train)
        self.n_train = len(train)
        X, y = train[self.features], train["delay"].to_numpy()
        if self.kind == "zero":
            self.const = 0.0
        elif self.kind == "mean":
            self.const = float(y.mean())
        else:
            self.model = self._make().fit(X, y)
        r = cal["delay"].to_numpy() - self.predict(cal)
        if self.hetero and self.kind not in ("zero", "mean"):
            h = len(cal) // 2
            Xc = cal[self.features]
            self.scale = make_pipeline(self._enc(), _gbm("poisson", h)).fit(Xc.iloc[:h], np.abs(r[:h]))
            s = self.scale.predict(Xc.iloc[h:])
            n_bins = int(np.clip((len(cal) - h) // 25, 1, N_BINS))   # >= ~25 residuals per bin
            self.bin_edges = np.quantile(s, np.linspace(0, 1, n_bins + 1)[1:-1])
            b = np.digitize(s, self.bin_edges)
            self.pools = [r[h:][b == k] for k in range(n_bins)]
        else:
            self.scale = None
            self.pools = [r]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind in ("zero", "mean"):
            return np.full(len(df), self.const)
        return self.model.predict(df[self.features])

    def sigma(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted mean absolute residual (1 for constant models)."""
        if self.scale is None:
            return np.ones(len(df))
        return self.scale.predict(df[self.features])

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
