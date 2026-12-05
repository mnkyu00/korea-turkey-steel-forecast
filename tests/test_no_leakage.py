"""If data after the forecast origin changes, nothing computed at the origin may change."""

import numpy as np
import pandas as pd
import pytest

from steelcast import features as F
from steelcast import models as M
from steelcast.backtest import load_panel

ORIGIN = pd.Timestamp("2021-06-01")


def scramble_future(panel: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Replace every value after the origin with random numbers of similar size."""
    rng = np.random.default_rng(0)
    p = panel.astype({c: float for c in panel.select_dtypes("number").columns})
    num = p.select_dtypes("number").columns
    future = p.index > origin
    p.loc[future, num] = p.loc[future, num] * rng.uniform(0.5, 1.5, size=(future.sum(), len(num)))
    return p


@pytest.fixture(scope="module")
def panels():
    p = load_panel()
    return p, scramble_future(p, ORIGIN)


@pytest.mark.parametrize("fs", ["core", "core+extra"])
def test_origin_features_ignore_the_future(panels, fs):
    p, q = panels
    a = F.origin_features(p, fs).loc[:ORIGIN]
    b = F.origin_features(q, fs).loc[:ORIGIN]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("h", [1, 3])
def test_arimax_exog_for_forecast_months_is_known_at_origin(panels, h):
    p, q = panels
    end = ORIGIN + pd.DateOffset(months=h)
    a = F.arimax_exog(p, h, end).loc[:end]
    b = F.arimax_exog(q, h, end).loc[:end]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("h", [1, 3])
@pytest.mark.parametrize("model", ["ma3", "ridge", "arimax"])
def test_forecasts_ignore_the_future(panels, h, model):
    p, q = panels
    kw = {"train_start": "2010-01", "feature_set": "core", "order": (1, 0, 0)}
    a = M.MODELS[model](M.Context(p, h), ORIGIN, **kw)
    b = M.MODELS[model](M.Context(q, h), ORIGIN, **kw)
    assert a == pytest.approx(b, abs=1e-10)
