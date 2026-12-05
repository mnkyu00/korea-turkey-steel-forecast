"""Rolling-origin backtest.

For each origin T (one month at a time) every model is refitted on data known at T and forecasts
the unit value at T + h. Prediction intervals come from the model's own past out-of-sample errors
(only errors whose target month is <= T, i.e. already observed at T).

Run:  python -m steelcast.backtest      -> reports/backtest_results.csv, reports/backtest_summary.csv
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from . import models as M
from .config import CFG, ROOT

MODEL = CFG["model"]

# (label, model function name, feature set)
SPECS = [
    ("Naive", "naive", None),
    ("MA3", "ma3", None),
    ("ARIMA", "arima", None),
    ("ARIMAX", "arimax", "core"),
    ("Ridge", "ridge", "core"),
    ("Ridge+extra", "ridge", "core+extra"),
]
ENSEMBLE = ("Ensemble", ["ARIMAX", "Ridge"])


def load_panel() -> pd.DataFrame:
    # models use the public panel (no BDI), so anyone can reproduce the results
    p = pd.read_csv(ROOT / CFG["paths"]["processed"] / "panel_public.csv", index_col=0, parse_dates=True)
    return p.asfreq("MS")


def origins_for(panel: pd.DataFrame, h: int) -> pd.DatetimeIndex:
    first = pd.Timestamp(MODEL["backtest_start"]) - pd.DateOffset(months=h)
    last = panel.index[-1] - pd.DateOffset(months=h)
    return pd.date_range(first, last, freq="MS")


def run_one(ctx: M.Context, train_start: str, label: str, fn: str, fs) -> list[dict]:
    origins = origins_for(ctx.panel, ctx.h)
    order = None
    if fn in ("arima", "arimax"):
        order = M.select_order(ctx, origins[0], train_start, use_exog=(fn == "arimax"))
    rows = []
    for T in origins:
        pred = M.MODELS[fn](ctx, T, train_start=train_start, order=order, feature_set=fs)
        tgt = T + pd.DateOffset(months=ctx.h)
        rows.append({"model": label, "train_start": train_start, "h": ctx.h, "origin": T,
                     "target_month": tgt, "log_pred": pred, "log_true": ctx.y[tgt],
                     "log_origin": ctx.y[T], "order": str(order) if order else ""})
    return rows


def add_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    name, members = ENSEMBLE
    keys = ["train_start", "h", "origin", "target_month"]
    sub = df[df["model"].isin(members)]
    ens = sub.groupby(keys, as_index=False).agg(log_pred=("log_pred", "mean"),
                                                log_true=("log_true", "first"),
                                                log_origin=("log_origin", "first"))
    ens["model"], ens["order"] = name, ""
    return pd.concat([df, ens], ignore_index=True)


def add_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Empirical central interval from each model's own past errors observed by the origin."""
    a = MODEL["interval"]
    qlo, qhi = (1 - a) / 2, (1 + a) / 2
    df = df.sort_values(["model", "train_start", "h", "origin"]).copy()
    df["err_log"] = df["log_true"] - df["log_pred"]
    lo, hi = [], []
    for _, g in df.groupby(["model", "train_start", "h"], sort=False):
        for _, r in g.iterrows():
            past = g.loc[g["target_month"] <= r["origin"], "err_log"]
            if len(past) >= MODEL["min_past_errors"]:
                lo.append(r["log_pred"] + past.quantile(qlo))
                hi.append(r["log_pred"] + past.quantile(qhi))
            else:
                lo.append(np.nan)
                hi.append(np.nan)
    df["log_lo"], df["log_hi"] = lo, hi
    for c in ["pred", "true", "lo", "hi", "origin"]:
        df[f"{c}_usd" if c != "origin" else "origin_usd"] = np.exp(df[f"log_{c}"])
    df["abs_err_usd"] = (df["true_usd"] - df["pred_usd"]).abs()
    return df


def in_shock(months: pd.Series) -> pd.Series:
    flag = pd.Series(False, index=months.index)
    for a, b in MODEL["shock_periods"]:
        flag |= months.between(pd.Timestamp(a), pd.Timestamp(b))
    return flag


def dm_test(e_model: np.ndarray, e_base: np.ndarray, h: int) -> float:
    """Diebold-Mariano test on absolute errors, HAC variance with h-1 lags, Harvey correction.
    Returns a two-sided p-value (small = the accuracy difference is unlikely to be chance)."""
    d = np.abs(e_model) - np.abs(e_base)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan
    stat = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(stat), df=n - 1))


def summarize(df: pd.DataFrame, period: str = "all") -> pd.DataFrame:
    df = df.copy()
    df["shock"] = in_shock(df["target_month"])
    if period == "calm":
        df = df[~df["shock"]]
    elif period == "shock":
        df = df[df["shock"]]
    keys = ["train_start", "h", "target_month"]
    naive = df[df["model"] == "Naive"].set_index(keys)
    out = []
    for (m, ts, h), g in df.groupby(["model", "train_start", "h"]):
        g = g.set_index(keys)
        base = naive.loc[g.index]
        actual_dir = np.sign(g["log_true"] - g["log_origin"])
        pred_dir = np.sign(g["log_pred"] - g["log_origin"])
        has_int = g["log_lo"].notna()
        covered = (g["log_true"] >= g["log_lo"]) & (g["log_true"] <= g["log_hi"])
        out.append({
            "model": m, "train_start": ts, "h": h, "n": len(g),
            "MAE_usd": g["abs_err_usd"].mean(),
            "MAPE_%": (g["abs_err_usd"] / g["true_usd"]).mean() * 100,
            "RMSE_usd": np.sqrt(((g["true_usd"] - g["pred_usd"]) ** 2).mean()),
            "RelMAE": g["abs_err_usd"].mean() / base["abs_err_usd"].mean(),
            "direction_%": (actual_dir == pred_dir).mean() * 100 if m != "Naive" else np.nan,
            "coverage80_%": covered[has_int].mean() * 100 if has_int.any() else np.nan,
            "n_interval": int(has_int.sum()),
            "DM_p_vs_naive": dm_test(g["err_log"].values, base["err_log"].values, int(h))
            if m != "Naive" else np.nan,
        })
    return pd.DataFrame(out).sort_values(["h", "train_start", "RelMAE"])


def run_backtest(verbose: bool = True) -> pd.DataFrame:
    panel = load_panel()
    rows = []
    for h in MODEL["horizons"]:
        ctx = M.Context(panel, h)
        for ts in MODEL["train_starts"]:
            for label, fn, fs in SPECS:
                t0 = time.time()
                rows += run_one(ctx, ts, label, fn, fs)
                if verbose:
                    print(f"h={h} train_start={ts} {label:12s} {time.time() - t0:5.1f}s")
    df = add_intervals(add_ensemble(pd.DataFrame(rows)))
    return df


def main() -> None:
    df = run_backtest()
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "backtest_results.csv", index=False, float_format="%.6g")
    summ = pd.concat({p: summarize(df, p) for p in ["all", "calm", "shock"]}, names=["period"])
    summ.to_csv(out / "backtest_summary.csv", float_format="%.4g")
    pd.set_option("display.width", 200)
    print(summarize(df, "all").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
