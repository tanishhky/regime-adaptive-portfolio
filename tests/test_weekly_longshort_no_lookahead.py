"""The weekly long-short rules may only read data up to their decision date.

Each rule is called at a fixed as_of on two datasets that agree up to as_of and
differ wildly afterwards. The weights must be identical.
"""
import numpy as np
import pandas as pd
import pytest

from research.weekly_longshort import RULES, simulate

TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLP", "XLY"]


def _rets(n=600, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    common = 0.01 * rng.standard_normal(n)
    data = {t: common + 0.006 * rng.standard_normal(n) for t in TICKERS}
    return pd.DataFrame(data, index=idx)


@pytest.mark.parametrize("name", list(RULES))
def test_weights_ignore_data_after_as_of(name):
    rets = _rets()
    as_of = rets.index[400]
    future = rets.copy()
    future.loc[future.index > as_of] = -5 * future.loc[future.index > as_of] + 0.03
    a = RULES[name](rets, as_of)
    b = RULES[name](future, as_of)
    pd.testing.assert_series_equal(a, b)


def test_past_returns_ignore_data_after_a_date():
    rets = _rets()
    rf = pd.Series(0.0001, index=rets.index)
    cut = rets.index[450]
    future = rets.copy()
    future.loc[future.index > cut] = 0.2
    start, end = rets.index[300], rets.index[-1]
    a = simulate(rets, rf, RULES["gmv_ls"], start, end)
    b = simulate(future, rf, RULES["gmv_ls"], start, end)
    pd.testing.assert_series_equal(a.loc[:cut, "r"], b.loc[:cut, "r"])
