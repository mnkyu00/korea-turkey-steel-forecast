"""Korea -> Turkiye flat steel export price forecast: Streamlit dashboard.

Run from the repo root:  streamlit run app/streamlit_app.py
Reads only committed files (public panel + backtest results); makes no API calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steelcast import backtest as B  # noqa: E402
from steelcast import scenarios as S  # noqa: E402
from steelcast.config import CFG  # noqa: E402

# --- look ---------------------------------------------------------------------------
BLUE, ORANGE, GREEN, GOLD = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "rgba(0,0,0,0.045)"
MODEL_ORDER = ["Naive", "MA3", "ARIMA", "ARIMAX", "Ridge", "Ridge+extra", "Ensemble"]
TARGET = f"uv_{CFG['model']['target']}"
SHOCK_WIDEN = 1.5  # rule of thumb from shock-period coverage (see How far to trust)

st.set_page_config(page_title="Korea → Türkiye steel price forecast", page_icon="📈", layout="wide")


def style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=78 if title else 30, b=10),
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=INK)) if title else None,
        font=dict(family="Inter, Arial, sans-serif", size=13, color=INK2),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def shade_shocks(fig: go.Figure, start=None) -> None:
    for a, b in CFG["model"]["shock_periods"]:
        a, b = pd.Timestamp(a), pd.Timestamp(b) + pd.offsets.MonthEnd(0)
        if start is not None and b < start:
            continue
        fig.add_vrect(x0=max(a, start) if start is not None else a, x1=b, fillcolor=SHADE, line_width=0, layer="below")


def usd(x: float) -> str:
    return f"${x:,.0f}/t"


# --- data (cached) --------------------------------------------------------------------
@st.cache_data
def load_data():
    panel = B.load_panel()
    bt = pd.read_csv(ROOT / "reports" / "backtest_results.csv", parse_dates=["origin", "target_month"])
    return panel, bt


@st.cache_data
def summaries(bt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    bt = bt[bt["train_start"] == S.CHOSEN["train_start"]]
    return {p: B.summarize(bt, p) for p in ["all", "calm", "shock"]}


@st.cache_resource
def fitted(h: int):
    panel, _ = load_data()
    return S.fit_chosen(panel, h)


@st.cache_data
def forecasts(_panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([S.final_forecast(_panel, h) for h in CFG["model"]["horizons"]])


panel, bt = load_data()
summ = summaries(bt)
fc = forecasts(panel)
last_month = panel.index[-1]

# --- header ---------------------------------------------------------------------------
st.title("Korea → Türkiye flat steel export price forecast")
st.caption(
    f"Monthly FOB unit value (USD per tonne) of Korean cold-rolled and zinc/aluminium-coated steel "
    f"exported to Türkiye · public data only · customs data through {last_month:%B %Y}"
)

tab_over, tab_fc, tab_trust, tab_shock, tab_about = st.tabs(
    ["Overview", "Forecast", "How far to trust", "Shock Lab", "About"])

# ======================================================================================
with tab_over:
    s = panel[TARGET]
    vol = panel[f"{CFG['model']['target']}_t"]
    share = panel["share_coated_in_A"] * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Unit value, {last_month:%b %Y}", usd(s.iloc[-1]),
              f"{(s.iloc[-1] / s.iloc[-2] - 1) * 100:+.1f}% vs previous month", border=True)
    c2.metric("Year on year", f"{(s.iloc[-1] / s.iloc[-13] - 1) * 100:+.1f}%",
              f"vs {usd(s.iloc[-13])} in {s.index[-13]:%b %Y}", delta_color="off", delta_arrow="off", border=True)
    c3.metric(f"Export volume, {last_month:%b %Y}", f"{vol.iloc[-1] / 1000:,.1f} kt",
              f"{(vol.iloc[-1] / vol.iloc[-2] - 1) * 100:+.0f}% vs previous month", delta_color="off", delta_arrow="off", border=True)
    c4.metric("Coated share of volume", f"{share.iloc[-1]:.0f}%",
              f"{share.iloc[-1] - share.iloc[-13]:+.0f} pts year on year", delta_color="off", delta_arrow="off", border=True)

    start_year = st.select_slider("Show from", options=list(range(2010, last_month.year + 1)), value=2016)
    view = slice(f"{start_year}-01", None)
    start_ts = pd.Timestamp(f"{start_year}-01-01")

    fig = go.Figure()
    shade_shocks(fig, start_ts)
    fig.add_scatter(x=s.loc[view].index, y=s.loc[view], name="Unit value", line=dict(color=BLUE, width=2),
                    hovertemplate="%{x|%b %Y}: $%{y:,.0f}/t<extra></extra>")
    ev = pd.DataFrame(CFG["events"]).assign(date=lambda d: pd.to_datetime(d["date"]))
    ev = ev[ev["date"] >= start_ts]
    fig.add_scatter(x=ev["date"], y=s.reindex(ev["date"]).values, mode="markers", name="Event",
                    marker=dict(symbol="diamond", size=10, color=ORANGE, line=dict(color="white", width=1.5)),
                    text=ev["label"], hovertemplate="%{x|%b %Y}: %{text}<extra></extra>")
    style(fig, 400, "Unit value, USD per tonne (shaded = shock periods; hover diamonds for events)")
    st.plotly_chart(fig)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for col, name, color in [("cr_t", "Cold-rolled", BLUE), ("coated_t", "Coated", ORANGE)]:
            fig.add_bar(x=panel.loc[view].index, y=panel.loc[view, col] / 1000, name=name, marker_color=color,
                        hovertemplate=f"{name} %{{x|%b %Y}}: %{{y:,.1f}} kt<extra></extra>")
        fig.update_layout(barmode="stack", bargap=0.15)
        st.plotly_chart(style(fig, 320, "Monthly export volume, thousand tonnes"))
    with right:
        fig = go.Figure(go.Scatter(x=share.loc[view].index, y=share.loc[view], line=dict(color=INK2, width=1.8),
                                   hovertemplate="%{x|%b %Y}: %{y:.0f}%<extra></extra>", showlegend=False))
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(style(fig, 320, "Coated share of volume"))
    st.caption("The coated share matters: coated steel costs about $120/t more than cold-rolled, so a shift in mix "
               "moves the average unit value even when prices do not change. The model controls for it.")

# ======================================================================================
with tab_fc:
    st.subheader("Forecast from the latest data")
    cols = st.columns(len(fc))
    for col, (_, r) in zip(cols, fc.iterrows()):
        col.metric(f"{r.target_month:%B %Y} ({int(r.h)} month{'s' if r.h > 1 else ''} ahead)", usd(r.pred_usd),
                   f"{(r.pred_usd / r.last_usd - 1) * 100:+.1f}% vs {last_month:%b %Y}", border=True)
        col.caption(f"80% interval: {usd(r.lo_usd)} to {usd(r.hi_usd)}")

    widen = st.toggle(f"Show shock-adjusted range (×{SHOCK_WIDEN}, for volatile markets)", value=False)
    hist = panel[TARGET].loc[last_month - pd.DateOffset(months=35):]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="Actual", line=dict(color=INK, width=1.8),
                    hovertemplate="%{x|%b %Y}: $%{y:,.0f}/t<extra></extra>")
    if widen:
        lo_w = np.exp(np.log(fc.pred_usd) - SHOCK_WIDEN * (np.log(fc.pred_usd) - np.log(fc.lo_usd)))
        hi_w = np.exp(np.log(fc.pred_usd) + SHOCK_WIDEN * (np.log(fc.hi_usd) - np.log(fc.pred_usd)))
        fig.add_scatter(x=fc.target_month, y=fc.pred_usd, mode="markers", name="Shock-adjusted range",
                        marker=dict(color="rgba(0,0,0,0)"), showlegend=True,
                        error_y=dict(type="data", array=hi_w - fc.pred_usd, arrayminus=fc.pred_usd - lo_w,
                                     color=ORANGE, thickness=1.5, width=10),
                        customdata=np.c_[lo_w, hi_w],
                        hovertemplate="Shock-adjusted: $%{customdata[0]:,.0f} to $%{customdata[1]:,.0f}<extra></extra>")
    fig.add_scatter(x=fc.target_month, y=fc.pred_usd, mode="markers+text", name="Forecast, 80% interval",
                    marker=dict(color=BLUE, size=10), text=[f"${v:,.0f}" for v in fc.pred_usd],
                    textposition="middle right", textfont=dict(color=INK),
                    error_y=dict(type="data", array=fc.hi_usd - fc.pred_usd, arrayminus=fc.pred_usd - fc.lo_usd,
                                 color=BLUE, thickness=2, width=6),
                    customdata=np.c_[fc.lo_usd, fc.hi_usd],
                    hovertemplate="%{x|%b %Y}: $%{y:,.0f}/t<br>80%: $%{customdata[0]:,.0f} to "
                                  "$%{customdata[1]:,.0f}<extra></extra>")
    fig.update_xaxes(range=[hist.index[0] - pd.DateOffset(days=15), fc.target_month.max() + pd.DateOffset(days=40)])
    st.plotly_chart(style(fig, 420, "Unit value, USD per tonne: last 36 months and forecasts"))

    st.markdown(
        f"""
**How to read this**
- The point is the model's best guess; the bar is the range that held the actual value in about 8 of 10 past forecasts.
- In **calm** months those ranges were reliable (84–88% hit rate in the backtest).
- In **volatile** months they were too narrow (57–63%). When markets are moving, read the range about
  **{SHOCK_WIDEN}× wider** (toggle above).
""")

    st.markdown("**What the model sees now** (latest monthly change of each driver)")
    names = S.SCENARIO_DRIVERS
    lag = CFG["model"]["drivers"]["core"]
    rows = []
    for k, label in names.items():
        series = panel[k].dropna()
        month = series.index[-1]
        rows.append({"Driver": label, "Latest month": f"{month:%b %Y}",
                     "Change vs previous month": f"{(series.iloc[-1] / series.iloc[-2] - 1) * 100:+.1f}%",
                     "Note": "published one month later" if lag[k] else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

# ======================================================================================
with tab_trust:
    st.subheader("How far can the forecast be trusted?")
    st.markdown(
        "Every month from 2018 to 2026, each model was refitted using **only data available at that time** and "
        "asked to forecast 1 and 3 months ahead: 106 honest out-of-sample forecasts per model and horizon. "
        "**Relative error** = model error ÷ naive error on the same months (naive = \"same as this month\"); "
        "below 1 beats naive.")

    h = st.radio("Horizon", [1, 3], format_func=lambda v: f"{v} month{'s' if v > 1 else ''} ahead",
                 horizontal=True, key="trust_h")

    a = summ["all"][summ["all"]["h"] == h].set_index("model").reindex(MODEL_ORDER)
    table = pd.DataFrame({
        "Mean error ($/t)": a["MAE_usd"].round(1),
        "Relative error vs naive": a["RelMAE"].round(3),
        "Direction right (%)": a["direction_%"].round(0),
        "80% interval hit rate (%)": a["coverage80_%"].round(0),
        "Gain is chance? (DM p)": a["DM_p_vs_naive"].round(2),
    })
    table.index.name = "Model"
    fmt = {"Mean error ($/t)": "{:.1f}", "Relative error vs naive": "{:.3f}", "Direction right (%)": "{:.0f}",
           "80% interval hit rate (%)": "{:.0f}", "Gain is chance? (DM p)": "{:.2f}"}
    shown = table.apply(lambda col: col.map(lambda v: "—" if pd.isna(v) else fmt[col.name].format(v)))
    st.dataframe(shown.style.apply(lambda r: ["font-weight: 700" if r.name == "Ridge" else "" for _ in r], axis=1))
    st.caption("Chosen model: **Ridge** (core drivers, trained from 2010). DM p = Diebold–Mariano test against "
               "naive; below 0.05 means the gain is unlikely to be luck. Ridge's gain is real in direction but "
               "not yet statistically firm.")

    left, right = st.columns(2)
    with left:
        c = summ["calm"][summ["calm"]["h"] == h].set_index("model").reindex(MODEL_ORDER[1:])
        k = summ["shock"][summ["shock"]["h"] == h].set_index("model").reindex(MODEL_ORDER[1:])
        fig = go.Figure()
        fig.add_bar(y=c.index, x=c["RelMAE"], orientation="h", name="Calm months", marker_color=BLUE,
                    hovertemplate="%{y}, calm: %{x:.2f}<extra></extra>")
        fig.add_bar(y=k.index, x=k["RelMAE"], orientation="h", name="Shock months", marker_color=ORANGE,
                    hovertemplate="%{y}, shock: %{x:.2f}<extra></extra>")
        fig.add_vline(x=1, line=dict(color=INK, width=1))
        fig.update_layout(barmode="group", bargap=0.25)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0.75, 1.25])
        st.plotly_chart(style(fig, 360, "Relative error: calm vs shock months (line = naive)"))
    with right:
        r = pd.DataFrame({
            "period": ["Calm months", "Shock months"],
            "cov": [summ[p].query("model == 'Ridge' and h == @h")["coverage80_%"].iloc[0] for p in ["calm", "shock"]],
        })
        fig = go.Figure(go.Bar(x=r["period"], y=r["cov"], marker_color=[BLUE, ORANGE], width=0.5,
                               text=[f"{v:.0f}%" for v in r["cov"]], textposition="outside", showlegend=False,
                               hovertemplate="%{x}: %{y:.0f}% inside the 80% interval<extra></extra>"))
        fig.add_hline(y=80, line=dict(color=INK, width=1, dash="dash"),
                      annotation_text="promised 80%", annotation_position="top right")
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        st.plotly_chart(style(fig, 360, "Ridge: share of actual values inside its 80% interval"))

    st.markdown("**Backtest: forecast vs actual**")
    m = st.selectbox("Model", MODEL_ORDER, index=MODEL_ORDER.index("Ridge"), key="trust_model")
    r = bt[(bt["model"] == m) & (bt["train_start"] == S.CHOSEN["train_start"]) & (bt["h"] == h)].set_index("target_month")
    fig = go.Figure()
    shade_shocks(fig)
    band = r.dropna(subset=["lo_usd"])
    fig.add_scatter(x=band.index, y=band["hi_usd"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=band.index, y=band["lo_usd"], line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(37,125,224,0.15)", name="80% interval", hoverinfo="skip")
    fig.add_scatter(x=r.index, y=r["true_usd"], name="Actual", line=dict(color=INK, width=1.6),
                    hovertemplate="Actual %{x|%b %Y}: $%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=r.index, y=r["pred_usd"], name=f"{m} forecast", line=dict(color=BLUE, width=1.8),
                    hovertemplate=f"{m} %{{x|%b %Y}}: $%{{y:,.0f}}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 400, f"{m}, {h} month{'s' if h > 1 else ''} ahead, USD per tonne (shaded = shock periods)"))

    st.info("**Bottom line.** In calm months the model is about as good as \"same as this month\", and its ranges "
            "are reliable. In volatile months it is clearly better than naive (about 13% smaller errors), but its "
            "ranges are too narrow: roughly 4 in 10 actual values fell outside the 80% interval.")

# ======================================================================================
with tab_shock:
    st.subheader("Shock Lab: what if a driver moves?")
    st.markdown("Add a one-off move to a driver in its latest month and see how the forecast changes. "
                "This shows what **past relationships** imply; a real shock can change those relationships.")
    h = st.radio("Horizon", [1, 3], index=1, format_func=lambda v: f"{v} month{'s' if v > 1 else ''} ahead",
                 horizontal=True, key="shock_h")
    cols = st.columns(len(S.SCENARIO_DRIVERS))
    shocks = {}
    for col, (k, label) in zip(cols, S.SCENARIO_DRIVERS.items()):
        shocks[k] = col.slider(label, -30, 30, 0, 5, format="%d%%", key=f"sl_{k}")

    fit = fitted(h)
    base = S.predict_with_shocks(fit, {})
    new = S.predict_with_shocks(fit, shocks)
    target_month = fit["origin"] + pd.DateOffset(months=h)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Base forecast, {target_month:%b %Y}", usd(base), border=True)
    m2.metric("With your shocks", usd(new), f"{new - base:+,.0f} $/t" if round(new - base) else None, border=True)
    m3.metric("Change", f"{(new / base - 1) * 100:+.1f}%", border=True)

    contrib = {S.SCENARIO_DRIVERS[k]: S.predict_with_shocks(fit, {k: v}) - base for k, v in shocks.items() if v}
    if contrib:
        cdf = pd.Series(contrib).sort_values()
        fig = go.Figure(go.Bar(x=cdf.values, y=cdf.index, orientation="h",
                               marker_color=[BLUE if v >= 0 else ORANGE for v in cdf.values],
                               text=[f"{v:+,.0f}" for v in cdf.values], textposition="outside",
                               hovertemplate="%{y}: %{x:+,.1f} $/t<extra></extra>", showlegend=False))
        st.plotly_chart(style(fig, 80 + 50 * len(cdf), "Effect of each shock on its own, $/t"))
    else:
        st.caption("Move a slider to see each driver's effect. Example: Korean hot-rolled export price +10% "
                   "moves the 3-month forecast about +4.5%, but the 1-month forecast only about +0.7%: "
                   "input costs reach export prices with a lag.")

    st.markdown("**What actually happened around past events** (unit value, month before the event = 100)")
    paths = S.event_paths(panel)
    ev_tab = paths.loc[[1, 3, 6]].T.round(1)
    ev_tab.columns = ["+1 month", "+3 months", "+6 months"]
    ev_tab.index.name = "Event"
    st.dataframe(ev_tab.iloc[::-1].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"))
    st.caption("These are changes around events, not causal effects: other things moved at the same time. "
               "In 2026 the Iran war (from late February) and Türkiye's anti-dumping duty (June) overlap, so "
               "their effects cannot be separated with this data. Blank = not yet observed.")

# ======================================================================================
with tab_about:
    st.subheader("About this project")
    st.markdown("""
**Question.** Can public data forecast the monthly export price of Korean cold-rolled and coated steel sold to
Türkiye 1 and 3 months ahead, and how far can those forecasts be trusted, especially during shocks?

**Target.** FOB unit value (export value ÷ weight, USD/t) from Korea Customs Service data for HS 7209
(cold-rolled, non-alloy) and HS 7210.30/41/49/61/69 (zinc- and aluminium-coated). Tinplate and painted steel
are excluded. It is an average over all shipments in a month, not a transaction price.

**Data (all public)**

| Source | Series |
|---|---|
| Korea Customs Service (data.go.kr) | Monthly exports to Türkiye by HS code, 2010–2026 |
| Bank of Korea ECOS | Export price indices: hot-rolled sheet, cold-rolled, primary steel |
| CBRT EVDS / TURKSTAT | Iron & steel producer price index (converted to USD), USD/TRY |
| FRED / IMF | Iron ore, coal, Brent, EU natural gas, KRW/USD |
| New York Fed | Global Supply Chain Pressure Index |

**Method**
- Direct forecasts from each month using the target's recent changes and lagged drivers; every input is
  restricted to what was published by the forecast date (automated leakage tests check this).
- Models compared: naive, 3-month average, ARIMA, ARIMAX, ridge regression (with and without freight/FX), ensemble.
- Rolling-origin backtest 2018–2026; 80% intervals from each model's own past errors.

**Limitations**
- Unit value mixes price and product-mix changes; the coated share is controlled for but grade mix is not.
- About 200 monthly observations: enough for simple models only.
- The 2026 anti-dumping duty may have changed the market; only a few months of data exist after it.
- Freight data with long free history is limited; the Baltic Dry Index was tested locally but is not redistributed.

**AI use.** Built with assistance from Claude and Claude Code. Design decisions, data checks and
interpretation were reviewed and run by the author.
""")
