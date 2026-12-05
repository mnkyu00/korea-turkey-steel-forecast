"""
fetch_public_data.py
Korea -> Turkiye steel price project: download the two scriptable public datasets.

  1) Korea Customs Service (관세청) monthly exports to Turkiye by HS code
     - data.go.kr Open API "관세청_품목별 국가별 수출입실적(GW)" (dataset 15100475)
     - needs a free service key (development account = auto approval)
  2) FRED monthly series (iron ore, coal, Brent, natural gas, KRW/USD)
     - public CSV endpoint, no key needed

How to run (on your own PC, not a company PC):
    pip install requests pandas python-dotenv
    # put a .env file next to this script with one line:
    #   DATA_GO_KR_KEY=<your 'Decoding' service key from data.go.kr>
    python fetch_public_data.py                 # customs + FRED
    python fetch_public_data.py --only fred     # FRED only (no key needed)
    python fetch_public_data.py --only customs --start-year 2010 --end-ym 202610

Outputs (folder ./data/raw/):
    customs_kr_to_tr_hs6_monthly.csv
    fred_monthly.csv
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional if the key is already in the environment
    load_dotenv = None

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CUSTOMS_URL = "https://apis.data.go.kr/1220000/nitemtrade/getNitemtradeList"
COUNTRY_CODE = "TR"  # Turkiye (ISO 3166-1 alpha-2)

# HS 6-digit codes to download. Everything is kept in the raw file;
# which codes form the target series is decided later in build_dataset.py.
HS6_GROUPS: dict[str, list[str]] = {
    # Hot-rolled coil (comparison series / upstream material). Coils only, plates excluded.
    "HRC_7208": ["720810", "720825", "720826", "720827",
                 "720836", "720837", "720838", "720839"],
    # Cold-rolled, non-alloy, width >= 600 mm
    "CR_7209": ["720915", "720916", "720917", "720918",
                "720925", "720926", "720927", "720928", "720990"],
    # Plated / coated, non-alloy, width >= 600 mm (tin, painted etc. are filtered out later)
    "COATED_7210": ["721011", "721012", "721020", "721030", "721041", "721049",
                    "721050", "721061", "721069", "721070", "721090"],
    # Alloy flat-rolled (some automotive high-strength grades may be classified here) - check volumes
    "ALLOY_7225": ["722530", "722550", "722591", "722592", "722599"],
}

FRED_SERIES: dict[str, str] = {
    "PIORECRUSDM": "iron_ore_usd_t",      # Global price of Iron Ore, USD/metric ton
    "PCOALAUUSDM": "coal_aus_usd_t",      # Global price of Coal, Australia, USD/metric ton (thermal, proxy)
    "POILBREUSDM": "brent_usd_bbl",       # Global price of Brent Crude, USD/barrel
    "PNGASEUUSDM": "natgas_eu_usd_mmbtu", # Global price of Natural gas, EU, USD/MMBtu
    "EXKOUS": "krw_per_usd",              # South Korean Won to U.S. Dollar, monthly average
}
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"

OUT_DIR = Path(__file__).resolve().parent / "data" / "raw"
PERIOD_RE = re.compile(r"^\d{4}\.\d{2}$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def default_end_ym(today: date | None = None) -> str:
    """Latest month that should be published. Customs data for month M appears ~15th of M+1."""
    today = today or date.today()
    months_back = 1 if today.day >= 16 else 2
    y, m = today.year, today.month - months_back
    while m <= 0:
        y, m = y - 1, m + 12
    return f"{y}{m:02d}"


def year_windows(start_year: int, end_ym: str) -> list[tuple[str, str]]:
    """The API only accepts ranges within one year, so split by calendar year."""
    end_year, end_month = int(end_ym[:4]), int(end_ym[4:])
    windows = []
    for y in range(start_year, end_year + 1):
        last = end_month if y == end_year else 12
        windows.append((f"{y}01", f"{y}{last:02d}"))
    return windows


def get_with_retry(url: str, params: dict, tries: int = 3, timeout: int = 30) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            return r
        except (requests.RequestException, requests.HTTPError) as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Request failed after {tries} tries: {last_err}")


def parse_customs_xml(xml_text: str) -> tuple[list[dict], str | None]:
    """Return (rows, error_message). Handles both normal and gateway-error XML shapes."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], f"Not XML (first 200 chars): {xml_text[:200]!r}"

    # Gateway error shape: <OpenAPI_ServiceResponse><cmmMsgHeader>...<returnAuthMsg>
    auth_msg = root.findtext(".//returnAuthMsg")
    if auth_msg:
        return [], f"Gateway error: {auth_msg} ({root.findtext('.//errMsg')})"

    code = root.findtext(".//resultCode")
    if code is not None and code.strip() not in ("00", "0", "000"):
        return [], f"API error {code}: {root.findtext('.//resultMsg')}"

    rows = []
    for item in root.iter("item"):
        rec = {child.tag: (child.text or "").strip() for child in item}
        rows.append(rec)
    return rows, None


def to_number(s: str | None) -> float | None:
    if s is None or s == "":
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 1) Customs
# ---------------------------------------------------------------------------
def fetch_customs(start_year: int, end_ym: str) -> pd.DataFrame:
    if load_dotenv:
        load_dotenv(Path(__file__).resolve().parent / ".env")
    key = os.getenv("DATA_GO_KR_KEY", "").strip()
    if not key:
        sys.exit("DATA_GO_KR_KEY is missing. Put it in a .env file next to this script.")
    key = urllib.parse.unquote(key)  # accept either the Encoding or the Decoding key

    windows = year_windows(start_year, end_ym)
    jobs = [(g, hs, w) for g, codes in HS6_GROUPS.items() for hs in codes for w in windows]
    print(f"[customs] {len(jobs)} API calls ({start_year}-01 .. {end_ym[:4]}-{end_ym[4:]}), country={COUNTRY_CODE}")

    records, errors = [], []
    for i, (group, hs6, (s, e)) in enumerate(jobs, 1):
        params = {"serviceKey": key, "strtYymm": s, "endYymm": e, "hsSgn": hs6, "cntyCd": COUNTRY_CODE}
        resp = get_with_retry(CUSTOMS_URL, params)
        rows, err = parse_customs_xml(resp.text)
        if err:
            errors.append((group, hs6, s, e, err))
            if "SERVICE_KEY" in err or "PERMISSION" in err or "ACCESS_DENIED" in err:
                sys.exit(f"Stopping: key problem -> {err}\n"
                         "Check: (1) 활용신청 approved for dataset 15100475, "
                         "(2) you pasted the key correctly, (3) wait ~1 hour after approval.")
        for r in rows:
            period = r.get("year", "")
            if not PERIOD_RE.match(period):  # drop subtotal rows such as '총계'
                continue
            records.append({
                "group": group,
                "query_hs6": hs6,
                "hs_code": r.get("hsCd", ""),
                "item_name_kr": r.get("statKor", ""),
                "period": period.replace(".", "-"),
                "export_kg": to_number(r.get("expWgt")),
                "export_usd": to_number(r.get("expDlr")),
            })
        if i % 50 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)} calls done, {len(records)} rows so far")
        time.sleep(0.15)  # be polite to the gateway

    df = pd.DataFrame(records)
    df["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    if errors:
        err_df = pd.DataFrame(errors, columns=["group", "hs6", "start", "end", "error"])
        err_path = OUT_DIR / "customs_fetch_errors.csv"
        err_df.to_csv(err_path, index=False, encoding="utf-8-sig")
        print(f"[customs] {len(errors)} calls returned errors -> {err_path.name}")
    return df


def summarize_customs(df: pd.DataFrame) -> None:
    if df.empty:
        print("[customs] no rows returned - check the error file.")
        return
    df = df.copy()
    df["hs_len"] = df["hs_code"].str.len()
    print("\n[customs] HS code lengths returned (to check aggregation level):")
    print(df["hs_len"].value_counts().sort_index().to_string())
    summary = (df.groupby("group")
                 .agg(months=("period", "nunique"), first=("period", "min"), last=("period", "max"),
                      tonnes=("export_kg", lambda s: round(s.sum() / 1000)))
                 .reset_index())
    print("\n[customs] coverage by group:")
    print(summary.to_string(index=False))


# ---------------------------------------------------------------------------
# 2) FRED
# ---------------------------------------------------------------------------
def fetch_fred(start_year: int) -> pd.DataFrame:
    frames = []
    for sid, name in FRED_SERIES.items():
        url = FRED_CSV.format(sid=sid, start=f"{start_year}-01-01")
        try:
            r = get_with_retry(url, params={})
            r.raise_for_status()
            s = pd.read_csv(StringIO(r.text))
            date_col = "observation_date" if "observation_date" in s.columns else s.columns[0]
            s = s.rename(columns={date_col: "date", sid: name})
            s[name] = pd.to_numeric(s[name], errors="coerce")  # FRED uses '.' for missing
            s["date"] = pd.to_datetime(s["date"]).dt.to_period("M").dt.to_timestamp()
            frames.append(s[["date", name]].set_index("date"))
            print(f"[fred] {sid:12s} -> {name:22s} {s['date'].min():%Y-%m} .. {s['date'].max():%Y-%m}")
        except Exception as e:  # keep going if one series fails
            print(f"[fred] WARNING {sid} failed: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index().reset_index()


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["customs", "fred"], help="run only one source")
    ap.add_argument("--start-year", type=int, default=2010)
    ap.add_argument("--end-ym", default=default_end_ym(), help="last month, YYYYMM (default: latest published)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "customs"):
        cdf = fetch_customs(args.start_year, args.end_ym)
        path = OUT_DIR / "customs_kr_to_tr_hs6_monthly.csv"
        cdf.to_csv(path, index=False, encoding="utf-8-sig")
        summarize_customs(cdf)
        print(f"[customs] saved {len(cdf)} rows -> {path}")

    if args.only in (None, "fred"):
        fdf = fetch_fred(args.start_year)
        path = OUT_DIR / "fred_monthly.csv"
        fdf.to_csv(path, index=False)
        print(f"[fred] saved {len(fdf)} rows -> {path}")


if __name__ == "__main__":
    main()
