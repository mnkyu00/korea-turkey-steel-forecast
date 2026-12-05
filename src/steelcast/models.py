"""Forecasting models. Every model answers one question:
given data up to origin T, what is log(unit value) at T + h?

All fitting uses training rows that were fully observed at T (no look-ahead).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import features as F

ALPHAS = np.logspace(-2, 3, 31)


@dataclass
class Context:
    """Data shared by all models for one horizon."""
    panel: pd.DataFrame
    h: int
    y: pd.Series = field(init=False)          # log unit value
    dy: pd.Series = field(init=False)         # monthly log change
    X: dict = field(init=False)               # origin features per feature set
    target: pd.Series = field(init=False)     # log change origin -> origin + h
    exog: pd.DataFrame = field(init=False)    # ARIMAX regressors

    def __post_init__(self):
        self.y = F.log_target(self.panel).asfreq("MS")
        self.dy = self.y.diff()
        self.X = {fs: F.origin_features(self.panel, fs) for fs in ("core", "core+extra")}
        self.target = F.direct_target(self.panel, self.h)
        end = self.panel.index[-1] + pd.DateOffset(months=self.h)
        self.exog = F.arimax_exog(self.panel, self.h, end)


# --- baselines -----------------------------------------------------------------
def naive(ctx: Context, T: pd.Timestamp, **_) -> float:
    return ctx.y[T]


def ma3(ctx: Context, T: pd.Timestamp, **_) -> float:
    """Mean of the last three months in logs: smooths month-to-month noise."""
    return ctx.y.loc[:T].iloc[-3:].mean()


# --- ARIMA family on monthly changes ---------------------------------------------
def _fit_sarimax(endog, exog, order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(endog, exog=exog, order=order, trend="c",
                      enforce_stationarity=True, enforce_invertibility=True)
        return mod.fit(disp=False, maxiter=200)


def _train_series(ctx, T, train_start, use_exog):
    endog = ctx.dy.loc[train_start:T]
    if not use_exog:
        return endog.dropna(), None
    ex = ctx.exog.loc[train_start:T]
    ok = endog.notna() & ex.notna().all(axis=1)
    return endog[ok], ex[ok]


def select_order(ctx, T, train_start, use_exog) -> tuple:
    """Pick (p, 0, q) by AIC on data up to T. Done once, at the first origin."""
    endog, exog = _train_series(ctx, T, train_start, use_exog)
    best, best_aic = (0, 0, 0), np.inf
    for p, q in itertools.product(range(3), range(3)):
        try:
            aic = _fit_sarimax(endog, exog, (p, 0, q)).aic
        except Exception:
            continue
        if aic < best_aic:
            best, best_aic = (p, 0, q), aic
    return best


def arima(ctx: Context, T, train_start, order, **_) -> float:
    endog, _ = _train_series(ctx, T, train_start, False)
    res = _fit_sarimax(endog.reset_index(drop=True), None, order)
    return ctx.y[T] + res.forecast(steps=ctx.h).sum()


def arimax(ctx: Context, T, train_start, order, **_) -> float:
    endog, exog = _train_series(ctx, T, train_start, True)
    res = _fit_sarimax(endog.reset_index(drop=True), exog.reset_index(drop=True), order)
    future = ctx.exog.loc[T + pd.DateOffset(months=1): T + pd.DateOffset(months=ctx.h)]
    return ctx.y[T] + res.forecast(steps=ctx.h, exog=future.reset_index(drop=True)).sum()


# --- Ridge, direct h-step -----------------------------------------------------------
def ridge_fit(ctx: Context, T, train_start, feature_set):
    """Fit on origins t with t + h <= T, so every training target was known at T."""
    X = ctx.X[feature_set]
    last_train = T - pd.DateOffset(months=ctx.h)
    rows = X.loc[train_start:last_train].join(ctx.target.rename("target")).dropna()
    model = make_pipeline(StandardScaler(),
                          RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(n_splits=5)))
    model.fit(rows.drop(columns="target"), rows["target"])
    return model, list(rows.columns.drop("target"))


def ridge(ctx: Context, T, train_start, feature_set="core", **_) -> float:
    model, cols = ridge_fit(ctx, T, train_start, feature_set)
    x = ctx.X[feature_set].loc[[T], cols]
    if x.isna().any(axis=None):
        raise ValueError(f"missing features at origin {T:%Y-%m}: {list(x.columns[x.isna().iloc[0]])}")
    return ctx.y[T] + float(model.predict(x)[0])


MODELS = {"naive": naive, "ma3": ma3, "arima": arima, "arimax": arimax, "ridge": ridge}
