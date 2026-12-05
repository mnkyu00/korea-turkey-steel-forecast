"""Feature construction for direct h-step forecasting.

Design (leakage rules live here):
- A row is indexed by the forecast ORIGIN t: the last month whose customs data is known.
- Every feature in row t uses only information published by the time month t's customs data
  is out (~15th of t+1). Series published later get an extra `publication_lag`.
- The target of row t for horizon h is the log change from t to t+h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

MODEL = CFG["model"]
N_LAGS = 3  # change at the origin plus two earlier months


def target_col() -> str:
    return f"uv_{MODEL['target']}"


def log_target(panel: pd.DataFrame) -> pd.Series:
    return np.log(panel[target_col()])


def monthly_change(s: pd.Series) -> pd.Series:
    """Log change for positive series; plain difference for indices that can be negative (GSCPI)."""
    s = s.astype(float)
    return np.log(s).diff() if (s.dropna() > 0).all() else s.diff()


def drivers(feature_set: str) -> dict[str, int]:
    """Driver name -> publication lag. 'core' or 'core+extra'."""
    d = dict(MODEL["drivers"]["core"])
    if feature_set == "core+extra":
        d.update(MODEL["drivers"]["extra"])
    return d


def origin_features(panel: pd.DataFrame, feature_set: str = "core") -> pd.DataFrame:
    """Feature matrix indexed by forecast origin t (information available at t only)."""
    y = log_target(panel)
    dy = y.diff()
    share = panel[f"share_coated_in_{'A' if MODEL['target'].startswith('A') else 'B'}"]

    X = pd.DataFrame(index=panel.index)
    for k in range(N_LAGS):
        X[f"y_d{k}"] = dy.shift(k)                       # own recent changes
    X["y_gap_ma3"] = y - y.rolling(3).mean()             # distance from 3-month mean (reversion)
    X["share_d0"] = share.diff()                         # product-mix shift this month
    for name, pub_lag in drivers(feature_set).items():
        c = monthly_change(panel[name])
        for k in range(N_LAGS):
            X[f"{name}_d{k}"] = c.shift(pub_lag + k)
    return X


def direct_target(panel: pd.DataFrame, h: int) -> pd.Series:
    """Log change from origin t to t+h (NaN where t+h is beyond the data)."""
    y = log_target(panel)
    return y.shift(-h) - y


def arimax_exog(panel: pd.DataFrame, h: int, horizon_end: pd.Timestamp) -> pd.DataFrame:
    """Exogenous regressors for SARIMAX on monthly changes, indexed by the month being explained.

    Each driver is lagged by (h + publication lag) so that, at origin T, the values needed for
    months T+1..T+h are already known. The index runs to `horizon_end` so future rows exist.
    """
    idx = pd.date_range(panel.index[0], horizon_end, freq="MS")
    ex = pd.DataFrame(index=idx)
    for name, pub_lag in drivers("core").items():
        c = monthly_change(panel[name]).reindex(idx)
        ex[name] = c.shift(h + pub_lag)
    share = panel["share_coated_in_A"].reindex(idx)
    ex["share_d"] = share.diff().shift(h)
    return ex
