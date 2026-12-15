"""Portfolio returns must compound simple returns across holdings.

A portfolio's log return is log(1 + sum_i w_i R_i + cash * R_f - cost), not
the weighted sum of its holdings' log returns. The weighted sum understates
any diversified or part-cash portfolio by about half the gap between its
holdings' average variance and its own. Until December 2026 the engine used
the weighted sum. This test rebuilds the engine's daily returns from the
weights it reports and requires the two to agree.
"""
import numpy as np
import pandas as pd

import config
from src.backtest.walk_forward import WalkForwardEngine
from tests.test_execution_timing import TICKERS, _prices


def test_daily_return_is_the_log_of_the_weighted_simple_return():
    px = _prices()
    eng = WalkForwardEngine()
    res = eng.run(px, sector_tickers=TICKERS)
    r = res["strategy_returns"]
    w = pd.DataFrame(res["daily_weights"], index=r.index).fillna(0.0)[TICKERS]
    simple = px[TICKERS].pct_change().reindex(r.index)
    turnover = res["turnover"].reindex(r.index).fillna(0.0)
    cost = turnover * eng.execution.cost_frac
    rf = config.RISK_FREE_RATE_ANNUAL / 252  # no Fama-French data: the engine default
    cash = (1 - w.sum(axis=1)).clip(lower=0)
    rebuilt = np.log1p((w * simple).sum(axis=1) + cash * rf - cost)
    np.testing.assert_allclose(r.to_numpy(), rebuilt.to_numpy(), atol=1e-10)
