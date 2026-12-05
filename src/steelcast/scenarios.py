"""Final forecast from the chosen model and simple what-if scenarios.

Chosen model (from the backtest, 2026-11-30): Ridge, core drivers, training from 2010-01.
Intervals use the model's own backtest errors (empirical 80% interval).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .config import CFG, ROOT

CHOSEN = {"label": "Ridge", "train_start": "2010-01", "feature_set": "core"}

# Human-readable names for scenario sliders (driver -> label)
SCENARIO_DRIVERS = {
    "kr_xpi_hr_sheet": "KR export price, hot-rolled sheet",
    "kr_xpi_cr": "KR export price, cold-rolled",
    "tr_ppi_iron_steel_usd": "Türkiye iron & steel PPI (USD)",
    "iron_ore_usd_t": "Iron ore price",
}


def _past_errors(h: int) -> pd.Series:
    bt = pd.read_csv(ROOT / "reports" / "backtest_results.csv")
    sel = (bt["model"] == CHOSEN["label"]) & (bt["train_start"] == CHOSEN["train_start"]) & (bt["h"] == h)
    return bt.loc[sel, "err_log"]


def final_forecast(panel: pd.DataFrame, h: int) -> dict:
    """Forecast from the last observed month, with an empirical 80% interval."""
    ctx = M.Context(panel, h)
    T = panel.index[-1]
    log_pred = M.ridge(ctx, T, CHOSEN["train_start"], CHOSEN["feature_set"])
    a = CFG["model"]["interval"]
    err = _past_errors(h)
    lo, hi = err.quantile((1 - a) / 2), err.quantile((1 + a) / 2)
    return {"h": h, "origin": T, "target_month": T + pd.DateOffset(months=h),
            "last_usd": float(np.exp(ctx.y[T])), "pred_usd": float(np.exp(log_pred)),
            "lo_usd": float(np.exp(log_pred + lo)), "hi_usd": float(np.exp(log_pred + hi)),
            "n_errors": int(err.size)}


def fit_chosen(panel: pd.DataFrame, h: int) -> dict:
    """Fit the chosen model on everything known today; keep the latest feature row for what-ifs."""
    ctx = M.Context(panel, h)
    T = panel.index[-1]
    model, cols = M.ridge_fit(ctx, T, CHOSEN["train_start"], CHOSEN["feature_set"])
    return {"h": h, "origin": T, "model": model, "cols": cols,
            "x": ctx.X[CHOSEN["feature_set"]].loc[[T], cols],
            "last_usd": float(np.exp(ctx.y[T]))}


def predict_with_shocks(fit: dict, shocks_pct: dict[str, float]) -> float:
    """USD/t forecast after adding a one-off % move to each driver's latest available month."""
    x = fit["x"].copy()
    for name, pct in shocks_pct.items():
        x[f"{name}_d0"] += np.log1p(pct / 100)
    return fit["last_usd"] * float(np.exp(fit["model"].predict(x)[0]))


def scenario(panel: pd.DataFrame, h: int, shocks_pct: dict[str, float]) -> dict:
    """What-if: each driver gets an extra one-off move of `pct` % in its latest available month.

    The answer is what the fitted model implies from past relationships. Large real shocks can
    change those relationships, so read it next to the shock-period backtest errors.
    """
    fit = fit_chosen(panel, h)
    base = predict_with_shocks(fit, {})
    shocked = predict_with_shocks(fit, shocks_pct)
    return {"h": h, "base_usd": base, "scenario_usd": shocked,
            "diff_usd": shocked - base, "diff_%": (shocked / base - 1) * 100}


def event_paths(panel: pd.DataFrame, before: int = 3, after: int = 6) -> pd.DataFrame:
    """Target unit value around each configured event, indexed so the month before = 100."""
    s = panel[f"uv_{CFG['model']['target']}"]
    out = {}
    for ev in CFG["events"]:
        t0 = pd.Timestamp(ev["date"])
        base = t0 - pd.DateOffset(months=1)
        if base not in s.index:
            continue
        out[f"{ev['date']} {ev['label']}"] = [
            s.get(t0 + pd.DateOffset(months=k), np.nan) / s[base] * 100 for k in range(-before, after + 1)]
    return pd.DataFrame(out, index=range(-before, after + 1))


def coefficients(panel: pd.DataFrame, h: int) -> pd.Series:
    """Standardized coefficients of the model fitted on all data known today."""
    ctx = M.Context(panel, h)
    model, cols = M.ridge_fit(ctx, panel.index[-1], CHOSEN["train_start"], CHOSEN["feature_set"])
    return pd.Series(model[-1].coef_, index=cols)
