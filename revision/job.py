"""Run one walk-forward backtest and save its daily series as CSV.

Called by run_revision.py, one process per backtest. --code-dir points at a
checkout of this repository, so the placebo can run the same prices through
the current engine and through the engine as it stood before the timing fix
(the parent of commit ec8f8a9).
"""
import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--ff", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tickers", default="", help="comma list; default: sector ETFs")
ap.add_argument("--benchmark", default="SPY")
ap.add_argument("--cost-bps", type=int, default=None)
ap.add_argument("--arm", default="", help="ablation arm from ABLATION_CONFIGS")
args = ap.parse_args()

sys.path.insert(0, str(Path(args.code_dir).resolve()))
warnings.filterwarnings("ignore")

from src.backtest.walk_forward import WalkForwardEngine  # noqa: E402
from src.portfolio.execution import ExecutionModel       # noqa: E402

prices = pd.read_csv(args.prices, index_col=0, parse_dates=True)
ff = pd.read_csv(args.ff, index_col=0, parse_dates=True)
tickers = args.tickers.split(",") if args.tickers else None

if args.arm and args.arm != "full_ensemble":
    from src.robustness.ablation import ABLATION_CONFIGS, _make_engine
    engine = _make_engine(dict(ABLATION_CONFIGS)[args.arm])
else:
    engine = WalkForwardEngine()
if args.cost_bps is not None:
    engine.execution = ExecutionModel(cost_bps=args.cost_bps)

res = engine.run(prices, benchmark_ticker=args.benchmark,
                 sector_tickers=tickers, ff_data=ff)
x = res["strategy_returns"]
weights = pd.DataFrame(res["daily_weights"], index=x.index).fillna(0.0)
out = pd.DataFrame({
    "strategy": x,
    "benchmark": res["benchmark_returns"].reindex(x.index),
    "stress": res["stress_signals"].reindex(x.index),
    "turnover": res["turnover"].reindex(x.index),
    "exposure": weights.sum(axis=1),
})
det = res["detector_signals"].reindex(x.index)
out = out.join(det.add_prefix("det_"))
out = out.join(weights.add_prefix("w_"))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(args.out, float_format="%.10g")
print(f"saved {args.out}: {len(out)} days, {x.index[0].date()} to {x.index[-1].date()}")
