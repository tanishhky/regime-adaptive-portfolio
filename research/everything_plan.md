# Try everything: pre-registered plan (written 2026-12-15, before any run)

This file and `research/everything.py` are committed and pushed before the grid is run
on real data. The commit is the registration: nothing below changes after results exist.
Only a bug fix may change the code, and any such change is listed at the end of the
write-up.

Already seen before this plan: the paper's results (regime overlay) and the five books in
`research/weekly_longshort.md` (two minimum-variance books, one pairs book, equal weight,
SPY). The pipeline was smoke-tested only on time-shuffled data.

## Question

Can any weekly or monthly rule built from risk minimization (moves in either direction,
or only down), correlation-paired long-short trading, cross-sectional long-short, or
market timing beat simply holding SPY, after costs, once the search itself is accounted for?

## Rules common to every variant

- A decision at the close of day t reads data up to t only and is held from t+1.
  Holdings drift with prices between decisions.
- Costs are 10 bp per unit of weight traded. Shorts pay a 25 bp a year borrow fee. Cash
  (one minus net weight) earns the Fama-French risk-free rate, and borrowing pays it.
- Returns are total returns: adjusted closes for ETFs, CRSP holding-period returns for stocks.
- An asset is eligible once it has a full lookback window. A stock must also be an
  S&P 500 member on the decision day (CRSP point-in-time membership). A stock that later
  delists earns zero until the next decision.
- Sharpe ratios use daily simple returns in excess of the risk-free rate.

## Universes

| Name | Assets | Window |
|---|---|---|
| sectors | 11 sector SPDRs | 2009 to 2025 |
| multi_asset | DBC EEM EFA GLD IEF SPY TLT VNQ | 2009 to 2025 |
| international | EEM EFA EWG EWJ EWU EWY EWZ FXI | 2009 to 2025 |
| factor | MTUM QUAL SIZE USMV VLUE | 2009 to 2025 |
| stocks | S&P 500 members (CRSP) | 2001 to 2025 |
| sectors_pre | 9 original sector SPDRs | 2001 to 2008 |

## Families

**A. Long-only risk-based**, weights sum to one.
- Methods: inverse volatility, equal risk contribution, minimum variance, maximum
  diversification, hierarchical risk parity.
- Covariance: sample or Ledoit-Wolf over 63, 126, 252 or 500 days, or EWMA with a
  half-life of 21 or 63 days over 500 days.
- Also: minimum semivariance (only down moves count) and minimum CVaR at 95%, over
  63, 126, 252 or 500 days.
- Plus equal weight.
- Rebalanced weekly or monthly.
- Stocks: the 100 largest members by market cap; Ledoit-Wolf 126 or 252 days, or
  EWMA with a 63-day half-life; no semivariance or CVaR.

**B. Long-short risk-based**, weights sum to one, each in [-1, 1], gross capped at
1.3, 1.6 or 2.0.
- Minimum variance (all ten covariance estimates).
- Minimum semivariance (four windows).
- Rebalanced weekly or monthly.
- Stocks: minimum variance only, caps 1.3 and 2.0.

**C. Pairs long-short**, self-financing, scaled to gross one, rebalanced weekly.
- Pair selection:
  - highest return correlation;
  - smallest distance between normalized price paths;
  - strongest Engle-Granger cointegration (ADF t-statistic, ETFs only);
  - highest correlation within the same two-digit SIC industry (stocks only).
- Formation window: 126, 252 or 500 days (stocks: 252).
- Number of pairs: 1, 3, 5, 10 or all (stocks: 5, 20, 50, 100).
- Signal: z-score of the spread level over the formation window, or of the last 5 or
  20 days of spread returns.
- Direction: reversal or momentum.
- Position rule: continuous clip(z, -2, 2); trade only when |z| > 1; or only when |z| > 2.
- Hedge ratio: return beta, or one to one.
- Pair weights: equal or correlation weighted (stocks: equal).
- Also the classic Gatev, Goetzmann and Rouwenhorst rule, monitored daily:
  - 252-day formation, 126-day trading;
  - the K closest pairs by distance (ETFs 1, 3, 5; stocks 5, 20);
  - open at 2 formation standard deviations, close when the spread crosses zero.

**D. Cross-sectional long-short**, dollar neutral, gross one.
- Signals: momentum 12-1, 6-1 and 3-1 months; 1-month and 1-week returns; low 63-day
  volatility; low 252-day beta to SPY.
- Either sign.
- Long the top n, short the bottom n: n = 1 or 3 for ETFs, 50 for stocks; or
  rank-weighted across all assets.
- Rebalanced weekly or monthly.

**E. Market timing**, on SPY and on the equal-weight book of each universe.
- Trend: hold when price is above its 50, 100 or 200-day average, else cash.
- Volatility targeting: 10% or 15% target, 21 or 63-day estimate, leverage cap 1 or 1.5.
- Decisions daily or weekly.

**F. Overlay repairs** (sectors only), aimed at the overlay's three losses:
- Exposure: the overlay's own, one minus its stress probability, or the overlay's own
  floored at 50%.
- Applied to: the overlay's own sector mix, SPY, equal-weight sectors, or the
  Ledoit-Wolf 252-day minimum-variance book.
- Traded daily or weekly.
- Exposure exact or rounded to quarters (fewer small trades).

## Tests, fixed now

1. **Search-adjusted test, 2009 to 2025.** For every universe and family, Hansen's SPA
   test and White's Reality Check on Sharpe differences. Settings: stationary bootstrap,
   21-day blocks, 2,000 draws. Benchmarks: SPY for A, B, E and F; zero for C and D.
   Holm adjustment across all universe-family cells. The sectors_pre cells are tested
   on 2001 to 2008 and reported separately. For C and D, the deflated Sharpe
   ratio of the best variant.
2. **Holdout.** In each cell, the variant with the best Sharpe ratio over 2009 to 2017 is
   scored once on 2018 to 2025 against the same benchmark (one-sided bootstrap p).
   Sectors and stocks variants are also scored on 2001 to 2008, which no study in this
   repo has used.
3. **Search on noise.** The sectors grid (families A to E) is run on time-shuffled
   returns, with one permutation of days applied to every asset and SPY. Family F is left
   out: shuffling would keep each overlay decision paired with the return it was made
   for, and the overlay's own placebo is in the paper. The best Sharpe
   found there shows how much a search this size produces by luck. Shuffling keeps the
   mean and covariance of returns, so a gain from static diversification survives;
   timing and pairs edges do not.

**What counts as a real improvement:** all three of the following.
- The family's Holm-adjusted SPA p is below 0.05.
- The variant picked on 2009 to 2017 beats its benchmark on 2018 to 2025 with p below 0.05.
- Where 2001 to 2008 exists, it beats its benchmark there too.

The user's two books from `weekly_longshort.py` are members of the grid:
- `B|mv_ls|G2.0|lw252|W`;
- `C|corr|F252|K5|r20|rev|cont|beta|corr`.
