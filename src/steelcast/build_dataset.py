"""Merge all sources into one monthly panel: data/processed/panel.csv

Run:  python -m steelcast.build_dataset
"""

from __future__ import annotations

import pandas as pd

from . import load
from .config import CFG, ROOT


def unit_value(usd: pd.Series, kg: pd.Series) -> pd.Series:
    """FOB unit value in USD per tonne. Months with no shipments become NaN."""
    return (usd / kg * 1000).where(kg > 0)


def add_customs_features(customs: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=customs.index)
    for g in CFG["hs_groups"]:
        kg = customs.get(f"{g}_kg", pd.Series(0.0, index=customs.index)).fillna(0)
        usd = customs.get(f"{g}_usd", pd.Series(0.0, index=customs.index)).fillna(0)
        out[f"{g}_t"] = kg / 1000
        out[f"uv_{g}"] = unit_value(usd, kg)

    for name, groups in CFG["targets"].items():
        kg = sum(customs[f"{g}_kg"].fillna(0) for g in groups)
        usd = sum(customs[f"{g}_usd"].fillna(0) for g in groups)
        out[f"{name}_t"] = kg / 1000
        out[f"uv_{name}"] = unit_value(usd, kg)
        out[f"lowvol_{name}"] = (kg / 1000 < CFG["low_volume_tonnes"]).astype(int)

    # product-mix controls (weight shares)
    base_a = out["cr_t"] + out["coated_t"]
    out["share_coated_in_A"] = out["coated_t"] / base_a
    base_b = base_a + out["alloy_cold_coated_t"]
    out["share_alloy_in_B"] = out["alloy_cold_coated_t"] / base_b
    return out


def build_panel() -> pd.DataFrame:
    start, end = CFG["period"]["start"], CFG["period"]["end"]
    idx = pd.date_range(start, end, freq="MS")

    customs = add_customs_features(load.customs_by_group())
    parts = [
        customs,
        load.load_fred(),
        load.load_gscpi(),
        load.load_bdi(),
        load.load_evds_ppi(),
        load.load_evds_usdtry(),
        load.load_ecos(),
    ]
    panel = pd.concat([p.reindex(idx) for p in parts if not p.empty], axis=1)
    panel.index.name = "month"

    # Turkish PPI is in lira: convert to a USD-based index so lira inflation
    # does not masquerade as a steel price rise. Rebased to 2020 average = 100.
    for col in ["tr_ppi_basic_metals_try", "tr_ppi_iron_steel_try", "tr_ppi_all_try"]:
        usd = panel[col] / panel["try_per_usd"]
        panel[col.replace("_try", "_usd")] = usd / usd.loc["2020"].mean() * 100

    # event dummies: 1 from the event month onward is a 'step'; here we keep the
    # event month only (pulse) and leave step/decay choices to features.py
    for ev in CFG["events"]:
        key = "ev_" + ev["date"].replace("-", "")
        panel[key] = (panel.index == pd.Timestamp(ev["date"])).astype(int)
    return panel


def main() -> None:
    panel = build_panel()
    out = ROOT / CFG["paths"]["processed"] / "panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, float_format="%.6g")
    print(f"panel: {panel.shape[0]} months x {panel.shape[1]} columns -> {out.relative_to(ROOT)}")
    # Public copy without Investing.com BDI columns (not redistributable). Models never use BDI.
    public = panel.drop(columns=[c for c in panel.columns if c.startswith("bdi_")])
    public.to_csv(out.with_name("panel_public.csv"), float_format="%.6g")
    print(f"public panel (no BDI): {public.shape[1]} columns -> data/processed/panel_public.csv")
    missing = panel.isna().sum()
    print("columns with missing months:\n", missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
