"""Rerun every experiment in the paper with corrected execution timing.

    python revision/run.py --old-code-dir /path/to/pre-fix/checkout

Downloads prices once (2007-01-01 to 2025-12-31, the paper's sample), writes
the shuffled-return placebo price paths, then runs each walk-forward backtest
as its own process (revision/job.py) and saves its daily series under
output/revision/runs/. A run whose output already exists is skipped, so an
interrupted batch resumes. revision/report.py turns the series into the
paper's tables and figures.

The pre-fix engine is only needed for the placebo comparison. Make it with
    git worktree add /tmp/pre-fix ec8f8a9^
"""
import argparse
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import config  # noqa: E402
from src.data.fetcher import fetch_etf_prices, fetch_fama_french  # noqa: E402
from src.robustness.ablation import ABLATION_CONFIGS              # noqa: E402
from src.robustness.cross_asset import UNIVERSES, _download_universe  # noqa: E402

END = "2025-12-31"
DATA = ROOT / "data" / "raw" / "revision"
RUNS = ROOT / "output" / "revision" / "runs"
LOGS = ROOT / "output" / "revision" / "logs"
SEEDS = [1, 2, 3, 4, 5]


def prepare_data() -> dict[str, str]:
    """Download (or reuse) every price file the runs need; return name -> path."""
    DATA.mkdir(parents=True, exist_ok=True)
    paths = {"ff": DATA / "ff5_daily.csv", "sectors": DATA / "sectors.csv"}
    if not paths["ff"].exists():
        fetch_fama_french(save=False).to_csv(paths["ff"])
    if not paths["sectors"].exists():
        fetch_etf_prices(end="2026-01-01").loc[:END].to_csv(paths["sectors"])
    # Dividend-adjusted closes, for the total-return scoring in report.py only;
    # the engine always trades on the unadjusted closes above.
    tr = DATA / "sectors_total_return.csv"
    if not tr.exists():
        import yfinance as yf
        cols = [c for c in pd.read_csv(paths["sectors"], index_col=0, nrows=1).columns
                if not c.startswith("^")]
        yf.download(cols, start="2007-01-01", end="2026-01-01", auto_adjust=True,
                    progress=False)["Close"].loc[:END].to_csv(tr)
    for name, tickers, _, bench in UNIVERSES:
        p = DATA / f"universe_{name.lower().replace('-', '_')}.csv"
        if not p.exists():
            _download_universe(tickers, bench, end="2026-01-01").loc[:END].to_csv(p)
        paths[f"universe:{name}"] = p

    # Placebo: demean each series' log returns and shuffle whole days, so the
    # cross-section survives but nothing about tomorrow is predictable. Only
    # tickers with a full history, so shuffling does not scatter missing data.
    sectors = pd.read_csv(paths["sectors"], index_col=0, parse_dates=True)
    full = sectors.dropna(axis=1, how="any")
    r = np.log(full / full.shift(1)).iloc[1:]
    r = r - r.mean()
    for seed in SEEDS:
        p = DATA / f"placebo_seed{seed}.csv"
        if not p.exists():
            perm = np.random.default_rng(seed).permutation(len(r))
            shuffled = pd.DataFrame(r.values[perm], index=r.index, columns=r.columns)
            path = 100 * np.exp(shuffled.cumsum())
            first = pd.DataFrame(100.0, index=full.index[:1], columns=full.columns)
            pd.concat([first, path]).to_csv(p)
        paths[f"placebo:{seed}"] = p
    paths["placebo_tickers"] = ",".join(
        t for t in config.SECTOR_ETFS if t in full.columns)
    return {k: str(v) for k, v in paths.items()}


def jobs(paths: dict[str, str], old_code: str | None) -> list[tuple[str, list[str]]]:
    here = str(ROOT)
    base = ["--ff", paths["ff"]]
    out = [("main", ["--code-dir", here, "--prices", paths["sectors"]]),
           ("cost0", ["--code-dir", here, "--prices", paths["sectors"], "--cost-bps", "0"])]
    for arm, _ in ABLATION_CONFIGS:
        if arm != "full_ensemble":
            out.append((f"ablation_{arm}",
                        ["--code-dir", here, "--prices", paths["sectors"], "--arm", arm]))
    for name, tickers, _, bench in UNIVERSES:
        out.append((f"universe_{name.lower().replace('-', '_')}",
                    ["--code-dir", here, "--prices", paths[f"universe:{name}"],
                     "--tickers", ",".join(tickers), "--benchmark", bench]))
    for seed in SEEDS:
        common = ["--prices", paths[f"placebo:{seed}"], "--tickers", paths["placebo_tickers"]]
        out.append((f"placebo_fixed_seed{seed}", ["--code-dir", here] + common))
        if old_code:
            out.append((f"placebo_prefix_seed{seed}", ["--code-dir", old_code] + common))
    return [(name, args + base) for name, args in out]


def run_one(name: str, args: list[str]) -> str:
    dest = RUNS / f"{name}.csv"
    if dest.exists():
        return f"{name}: kept"
    t0 = time.time()
    with open(LOGS / f"{name}.log", "w") as log:
        rc = subprocess.call([sys.executable, str(ROOT / "revision" / "job.py"),
                              *args, "--out", str(dest)],
                             stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return f"{name}: {'ok' if rc == 0 else f'FAILED rc={rc}'} in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-code-dir", default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    todo = jobs(prepare_data(), a.old_code_dir)
    print(f"{len(todo)} backtests, {a.workers} at a time", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for msg in pool.map(lambda j: run_one(*j), todo):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
