import pandas as pd

from steelcast.build_dataset import build_panel, unit_value
from steelcast.config import CFG


def test_unit_value_usd_per_tonne():
    usd = pd.Series([700_000.0, 0.0])
    kg = pd.Series([1_000_000.0, 0.0])
    out = unit_value(usd, kg)
    assert out.iloc[0] == 700.0          # 700k USD / 1,000 t
    assert pd.isna(out.iloc[1])          # no shipments -> no price


def test_panel_covers_config_period_without_gaps():
    p = build_panel()
    expected = pd.date_range(CFG["period"]["start"], CFG["period"]["end"], freq="MS")
    assert p.index.equals(expected)
    assert p["uv_A_cr_coated"].notna().all()


def test_hs_groups_do_not_overlap():
    codes = [c for group in CFG["hs_groups"].values() for c in group]
    assert len(codes) == len(set(codes))
