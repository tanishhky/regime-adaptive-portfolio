"""Tables for research/everything.md from output/everything/ (run research/everything.py first).

    python research/everything_report.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "everything"
FAM = {"A": "Long-only risk", "B": "Long-short risk", "C": "Pairs", "D": "Cross-section L/S",
       "E": "Timing", "F": "Overlay repairs"}


def f2(x):
    return "" if pd.isna(x) else f"{x:.2f}"


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def verdict(c) -> str:
    ok = c.p_spa_holm < 0.05 and c.oos_p < 0.05 and c.oos_diff > 0
    if not pd.isna(c.get("pre_p", np.nan)):
        ok = ok and c.pre_p < 0.05 and c.pre_diff > 0
    return "passes" if ok else "fails"


def main() -> None:
    cells = pd.read_csv(OUT / "cells.csv")
    var = pd.read_csv(OUT / "variants.csv")
    lines = [f"{len(var)} variants in {len(cells)} cells.", ""]

    main_c = cells[cells.window == "full"]
    lines += ["| Universe | Family | Variants | Best, 2009-2025 | Best minus bench | SPA p (Holm) |"
              " 2009-2017 pick | 2018-2025 pick vs bench | p | 2001-2008 pick vs bench | p | Verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, c in main_c.iterrows():
        pre_s = c.get("pre_sharpe", np.nan)
        pre = f"{f2(pre_s)} vs {f2(c.get('pre_bench', np.nan))}" if not pd.isna(pre_s) else ""
        lines.append(
            f"| {c.universe} | {FAM[c.family]} | {c.n} | `{c.best_full}` | {c.best_full_diff:+.2f} | "
            f"{f3(c.p_spa)} ({f3(c.p_spa_holm)}) | `{c.is_pick}` | {f2(c.oos_sharpe)} vs {f2(c.oos_bench)} | "
            f"{f3(c.oos_p)} | {pre} | {f3(c.get('pre_p', np.nan))} | {verdict(c)} |")
    pre_c = cells[cells.window == "pre"]
    if len(pre_c):
        lines += ["", "2001-2008, nine sectors (whole grid on years no study here used):", "",
                  "| Family | Variants | Best | Best minus bench | SPA p |", "|---|---|---|---|---|"]
        for c in pre_c.itertuples():
            lines.append(f"| {FAM[c.family]} | {c.n} | `{c.best_full}` | {c.best_full_diff:+.2f} | {f3(c.p_spa)} |")

    real = var[var.universe == "sectors"]
    pl_path = OUT / "placebo" / "variants_sectors.csv"
    if pl_path.exists():
        pl = pd.read_csv(pl_path)
        spy_real = cells[(cells.universe == "sectors") & (cells.family == "A")].bench_sharpe.iloc[0]
        lines += ["", "Sectors grid, real against time-shuffled returns (Sharpe, 2009-2025):", "",
                  "| Family | Real best | Real median | Shuffled best | Shuffled median |", "|---|---|---|---|---|"]
        for fam in "ABCDE":
            r, p = real[real.family == fam].full_sharpe, pl[pl.family == fam].full_sharpe
            lines.append(f"| {FAM[fam]} | {r.max():.2f} | {r.median():.2f} | {p.max():.2f} | {p.median():.2f} |")
        lines.append(f"\nSPY: {spy_real:.2f} on both (shuffling keeps its mean and volatility).")

    lines += ["", "The user's two books inside the grid:", ""]
    for v in ("B|mv_ls|G2.0|lw252|W", "C|corr|F252|K5|r20|rev|cont|beta|corr"):
        r = real[real.variant == v]
        if len(r):
            r = r.iloc[0]
            rank = (real[real.family == r.family].full_sharpe > r.full_sharpe).sum() + 1
            lines.append(f"- `{v}`: Sharpe {r.full_sharpe:.2f}, rank {rank} of {(real.family == r.family).sum()}")

    for fam in "ABCDEF":
        top = var[(var.universe == "sectors") & (var.family == fam)].nlargest(5, "full_sharpe")
        if len(top):
            lines += ["", f"Sectors, {FAM[fam]}, top five (2009-2025):", "",
                      "| Variant | Sharpe | Mean | Vol | Max DD | Beta | Cost a year |", "|---|---|---|---|---|---|---|"]
            for r in top.itertuples():
                lines.append(f"| `{r.variant}` | {r.full_sharpe:.2f} | {r.full_mean:.2%} | {r.full_vol:.2%} | "
                             f"{r.full_maxdd:.1%} | {r.full_beta:.2f} | {r.cost_yr:.2%} |")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
