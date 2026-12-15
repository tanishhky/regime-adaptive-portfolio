"""Score the walk-forward overlay with corrected execution timing.

Day t now earns the weights set at the close of day t - 1. Compares the
overlay with a constant SPY + cash mix at the overlay's average equity
exposure, and with SPY. Prices end 2025-12-31 so the numbers reproduce.
Sharpe is on daily simple returns in excess of the Fama-French risk-free
rate; the mix compounds simple returns, rebalanced daily; drawdowns are on
wealth, not cumulative log returns. The numbers match Table 2 of the paper.

    python run_timing_check.py
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src.backtest.walk_forward import WalkForwardEngine          # noqa: E402
from src.data.fetcher import fetch_etf_prices, fetch_fama_french  # noqa: E402

prices = fetch_etf_prices().loc[:"2025-12-31"]
ff = fetch_fama_french()
res = WalkForwardEngine().run(prices, ff_data=ff)
x = res["strategy_returns"]
rf = ff["RF"].reindex(x.index).fillna(0.05 / 252)
if rf.abs().mean() > 0.01:            # percent -> decimal
    rf = rf / 100


def show(name, r):
    r = r.reindex(x.index).fillna(0.0)
    wealth, ex = np.exp(r.cumsum()), np.expm1(r) - rf
    print(f"{name:40s} Sharpe {ex.mean() / ex.std() * 252 ** .5:5.2f}  "
          f"mean log return {252 * r.mean():6.2%}  vol {r.std() * 252 ** .5:6.2%}  "
          f"worst drawdown {(wealth / wealth.cummax() - 1).min():7.1%}")


exposure = pd.DataFrame(res["daily_weights"], index=x.index).sum(axis=1).mean()
spy = np.log(prices["SPY"] / prices["SPY"].shift(1)).reindex(x.index).fillna(0.0)
print(f"evaluation {x.index[0].date()} to {x.index[-1].date()}, mean equity exposure {exposure:.0%}")
show("regime-adaptive overlay", x)
show(f"constant {exposure:.0%} SPY + cash", np.log1p(exposure * np.expm1(spy) + (1 - exposure) * rf))
show("SPY", spy)
