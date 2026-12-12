"""Execution timing: day t's return must be earned by weights set before day t.

The engine's detectors read day t's return. If the weights they set also earn
day t's return, the backtest trades on information it could not have had at
the open. Until December 2026 the engine did exactly that and earned a Sharpe
near 1 even on shuffled, demeaned returns. This test changes only the last
day's prices: every earlier return, and the weights that earn the last day,
must be identical between the two runs.
"""
import numpy as np
import pandas as pd

from src.backtest.walk_forward import WalkForwardEngine

TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLU"]


def _prices(n=700, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    common = 0.01 * rng.standard_normal(n)
    cols = {"SPY": common + 0.003 * rng.standard_normal(n)}
    for t in TICKERS:
        cols[t] = common + 0.008 * rng.standard_normal(n)
    return pd.DataFrame({k: 100 * np.exp(np.cumsum(v)) for k, v in cols.items()}, index=idx)


def test_last_day_shock_does_not_move_the_weights_that_earn_it():
    base = _prices()
    shocked = base.copy()
    shocked.iloc[-1] = shocked.iloc[-2] * 0.80          # a 20% crash on the final day only

    a = WalkForwardEngine().run(base, sector_tickers=TICKERS)
    b = WalkForwardEngine().run(shocked, sector_tickers=TICKERS)
    ra, rb = a["strategy_returns"], b["strategy_returns"]

    assert ra.index.equals(rb.index) and len(ra) > 50
    np.testing.assert_allclose(ra.iloc[:-1].to_numpy(), rb.iloc[:-1].to_numpy(), atol=1e-12)
    wa, wb = a["daily_weights"][-1], b["daily_weights"][-1]
    assert wa.keys() == wb.keys()
    for k in wa:
        assert abs(wa[k] - wb[k]) < 1e-12, f"weight on {k} for the last day used the last day's return"
