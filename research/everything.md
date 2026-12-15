# Try everything: results (2026-12-15)

No rule out of 18,259 beats holding SPY, or zero for the market-neutral books, once the
size of the search is accounted for. Every number below comes from the grid registered
in `research/everything_plan.md`. That plan was committed in 3f8a53c, pushed at 08:19 ET
on 2026-12-15, before any real-data run.

Code: `research/everything.py`. Data: `research/everything_data.py` (CRSP stays local).
Tables: `output/everything/tables.md` (`python research/everything_report.py`). Tests:
`tests/test_everything_no_lookahead.py`.

## The grid

- **Universes:** six. Sector, multi-asset, international and factor ETFs, and S&P 500
  stocks (CRSP, point-in-time membership), all on 2009 to 2025; plus the nine original
  sectors on 2001 to 2008.
- **Families:** six. Long-only and long-short risk-based books (variance, semivariance,
  CVaR, risk parity, maximum diversification, HRP); correlation, distance and
  cointegration pairs (plus the classic Gatev rule); cross-sectional long-short; trend and
  volatility timing; and repairs to the regime overlay.
- **Common rules:** total returns, 10 bp per unit traded, 25 bp a year to borrow, and
  decisions read data up to their own close only.

## Results

**1. Corrected for the search.**
- In the 26 universe-family cells on 2009 to 2025, the smallest Hansen SPA p-value is
  0.36. After Holm adjustment every cell is at 1.00.
- On 2001 to 2008, the smallest SPA p is 0.16.

**2. Picked on 2009 to 2017, scored on 2018 to 2025.**
- 24 of the 26 picks fall short of their benchmark.
- The two that beat it do so by 0.22 and 0.24 Sharpe, with p = 0.25 and 0.24: the
  multi-asset pairs book and the factor low-beta long-short.
- The sector and stock picks scored on 2001 to 2008 beat their benchmark in none of the
  ten cells at p < 0.05. The closest is the stock trend pick at p = 0.12.
- The in-sample winners shrink sharply. The long-only sectors pick goes from 1.12 to
  0.40 (SPY 0.64), and the long-short pick from 1.20 to 0.23.

**3. The same search on shuffled data.** The sector grid was rerun with the days in
random order. That keeps every asset's mean and volatility, and leaves nothing to time.
The best Sharpe a search this size finds there is about what it finds on real data.

| Family | Real best | Shuffled best |
|---|---|---|
| Long-only risk | 0.74 | 0.77 |
| Long-short risk | 0.73 | 0.80 |
| Pairs | 0.58 | 0.39 |
| Cross-section long-short | 0.29 | 0.27 |
| Timing | 0.85 | 0.75 |

SPY scores 0.78 on both.

**4. The allocation books.**
- 11 of 1,032 allocation variants have a higher 2009 to 2025 Sharpe than SPY.
- Eight of the 11 are volatility targeting on SPY. The best (15% target, 21-day estimate,
  daily) scores 0.85 against 0.78, with a -18.9% worst drawdown against -33.7%.
- Its family's SPA p is 0.55. The timing variant picked on 2009 to 2017 scores 0.58
  against SPY's 0.64 on 2018 to 2025.
- This matches the Equity-Factor-Volatility-Analysis letter: volatility management does
  not reliably improve the market portfolio.

**5. The market-neutral books.**
- 794 of the 13,654 pairs and cross-sectional variants on 2009 to 2025 have a positive
  Sharpe after costs.
- The best is 0.58 (sector cointegration pairs, 3.5% a year at 3.9% volatility). Its
  family's SPA p is 0.99.
- The deflated Sharpe ratio is near zero for every pairs family too, but it is harsh
  here: costs spread the variants' Sharpe ratios widely, which raises its bar
  (1.72 for the sector pairs).

**6. Your two books inside the grid.**
- Long-short minimum variance (gross 2, Ledoit-Wolf 252 days, weekly): Sharpe 0.67,
  29th of 84.
- Correlation pairs (top 5, 20-day reversal, beta hedged, correlation weighted):
  Sharpe -0.47, 1,242nd of 3,243.

**7. Where the overlay loses, tested directly.**
- The grid rebuilds the overlay at 0.47; the paper reports 0.48 with dividends.
- Moving its exposure from its own sector mix to SPY: 0.54.
- Then trading weekly and rounding exposure to quarters: 0.62.
- The best repair, one minus the stress probability applied to SPY weekly: 0.74.
- That is close to SPY's 0.78 but not above it. The sector mix and the trading cost
  explain most of the loss, and the timing adds nothing on top of holding SPY.

## Changes after registration (bug fixes only)

1. The sample covariance of a single asset came back as a scalar. The factor universe
   crashed in 2009, when only USMV had a full window. Fixed with `np.atleast_2d`.
   Universes finished before the crash always had two or more assets, so their numbers
   did not change.
2. A book that never trades in a window has zero excess-return variance. The 2009 to 2017
   pick then compared 0/0 values, and `argmax` returned the first NaN. Such a book now
   scores Sharpe 0. Only the sectors pairs pick changed: four of its variants never traded
   before 2018.
