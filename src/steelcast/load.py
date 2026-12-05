"""Readers for each raw source. Every reader returns a DataFrame indexed by month start
(pd.Timestamp, freq 'MS') with clearly named numeric columns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CFG, ROOT

RAW = ROOT / CFG["paths"]["raw"]
RAW_PRIVATE = ROOT / CFG["paths"]["raw_private"]


def _month_index(s: pd.Series, fmt: str | None = None) -> pd.DatetimeIndex:
    """Parse dates and snap them to the first day of the month."""
    return pd.DatetimeIndex(pd.to_datetime(s, format=fmt)).to_period("M").to_timestamp()


def _read_excel(path: Path, **kw) -> pd.DataFrame:
    # calamine reads ECOS files whose style sheets break openpyxl
    return pd.read_excel(path, engine="calamine", **kw)


# --- Korea customs ------------------------------------------------------------
def load_customs_long() -> pd.DataFrame:
    """Raw customs rows (10-digit HS) with an added 6-digit code and month column."""
    df = pd.read_csv(RAW / "customs_kr_to_tr_hs6_monthly.csv", dtype={"hs_code": str, "query_hs6": str})
    df["hs6"] = df["hs_code"].str[:6]
    df["month"] = _month_index(df["period"], "%Y-%m")
    return df


def customs_by_group(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly export kg and USD per product group defined in config.yaml (wide)."""
    df = load_customs_long() if df is None else df
    code_to_group = {code: g for g, codes in CFG["hs_groups"].items() for code in codes}
    df = df.assign(grp=df["hs6"].map(code_to_group))
    unmapped = df.loc[df["grp"].isna(), "hs6"].unique()
    if len(unmapped):
        raise ValueError(f"HS6 codes not mapped to any group: {unmapped}")
    wide = df.pivot_table(index="month", columns="grp", values=["export_kg", "export_usd"], aggfunc="sum")
    wide.columns = [f"{grp}_{'kg' if v == 'export_kg' else 'usd'}" for v, grp in wide.columns]
    return wide.sort_index()


# --- FRED ---------------------------------------------------------------------
def load_fred() -> pd.DataFrame:
    df = pd.read_csv(RAW / "fred_monthly.csv")
    df.index = _month_index(df.pop("date"))
    return df


# --- Freight ------------------------------------------------------------------
def load_gscpi() -> pd.DataFrame:
    df = _read_excel(RAW / "gscpi.xlsx", header=None, names=["date", "gscpi"])
    df = df[pd.to_datetime(df["date"], format="%d-%b-%Y", errors="coerce").notna()]
    df.index = _month_index(df.pop("date"), "%d-%b-%Y")
    return df.astype(float)


def load_bdi() -> pd.DataFrame:
    """BDI from Investing.com (monthly bars). 'Price' is the month-end close.
    ohlc4 = (open+high+low+close)/4 is a rough proxy for the monthly average."""
    path = RAW_PRIVATE / "bdi_monthly.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, thousands=",")
    df.index = _month_index(df["Date"], "%m/%d/%Y")
    out = pd.DataFrame(index=df.index)
    out["bdi_close"] = df["Price"].astype(float)
    out["bdi_ohlc4"] = df[["Open", "High", "Low", "Price"]].astype(float).mean(axis=1)
    return out.sort_index()


# --- Turkiye (EVDS) -------------------------------------------------------------
def _read_evds(path: Path) -> pd.DataFrame:
    df = _read_excel(path)
    df = df[df["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")]
    df.index = _month_index(df.pop("Date"), "%Y-%m")
    return df.dropna(axis=1, how="all").astype(float)


def load_evds_ppi() -> pd.DataFrame:
    df = _read_evds(RAW / "evds_turkey_ppi.xlsx")
    return df.rename(columns=CFG["evds_ppi_series"])[list(CFG["evds_ppi_series"].values())]


def load_evds_usdtry() -> pd.DataFrame:
    df = _read_evds(RAW / "evds_usdtry.xlsx")
    return df.rename(columns={"TP_DK_USD_A": "try_per_usd"})[["try_per_usd"]]


# --- Korea export price index (ECOS) ---------------------------------------------
def load_ecos() -> pd.DataFrame:
    raw = _read_excel(RAW / "ecos_export_price_steel.xlsx", sheet_name=0, header=None)
    # month headers look like '2010/01'; the latest may carry a provisional mark, e.g. '2026/10 p)'
    header = raw.iloc[0].astype(str).str.strip()
    header = header.where(~header.str.match(r"^\d{4}/\d{2}"), header.str[:7])
    body = raw.iloc[1:].copy()
    body.columns = header
    body = body.drop_duplicates(subset="코드(계정코드)")
    month_cols = [c for c in header if c[:4].isdigit()]
    out = body.set_index("코드(계정코드)")[month_cols].T
    out.index = _month_index(pd.Series(out.index), "%Y/%m")
    items = CFG["ecos_items"]
    return out[list(items)].rename(columns=items).astype(float)
