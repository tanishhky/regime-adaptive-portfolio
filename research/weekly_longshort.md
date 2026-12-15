# Weekly minimum-risk and correlation-pairs books (2026-12-15)

Question: the regime overlay trails a constant mix at its own exposure. Where does it
lose, and what would a weekly rebalance that minimizes risk (moves in either
direction, so variance), plus a correlation-weighted pairs long-short book, have earned?

Script: `research/weekly_longshort.py` (settings fixed before the first run, listed in
its docstring). Numbers: `output/longshort/summary.json`. No-lookahead test:
`tests/test_weekly_longshort_no_lookahead.py`. Universe: the eleven sector ETFs, the
paper's universe, not single stocks. 2009-01-05 to 2025-12-31, total returns,
10 bp per unit traded, 25 bp a year to borrow shorts.

## Where the overlay loses

The overlay trails 39% SPY plus cash by 42.4 log points over 17 years. It is behind
in 13 of 17 years. The worst year is 2019, the rebound after the 2018 trough
(-10.4 points), followed by 2021 (-6.8) and 2023 (-6.5).

The paper's decomposition (log points): holding sectors instead of SPY -20.5, the
regime response -11.1 (+9.7 in crashes, -11.4 in the 126 days after each trough,
-9.5 on calm days), trading costs -10.8.

## The weekly books

| Book | Sharpe | Mean | Vol | Worst drawdown | Beta | Cost a year |
|---|---|---|---|---|---|---|
| Minimum variance, long only | 0.72 | 10.12% | 13.63% | -32.0% | 0.64 | 0.27% |
| Minimum variance, shorts allowed | 0.67 | 9.11% | 13.04% | -31.6% | 0.52 | 0.57% |
| Correlation pairs, long-short | -0.56 | -1.46% | 4.75% | -33.7% | 0.03 | 3.87% |
| Minimum variance + 0.5x pairs | 0.60 | 8.73% | | -33.2% | | |
| Minimum variance + 1.0x pairs | 0.48 | 7.29% | | -34.4% | | |
| Equal-weight sectors, weekly | 0.72 | 12.29% | 17.36% | -36.4% | 0.95 | 0.06% |
| SPY | 0.78 | 13.58% | 17.92% | -33.7% | 1.00 | |
| SPY at 76% plus cash (same vol as min variance) | 0.78 | | | -26.4% | | |
| Regime overlay | 0.48 | | | | | |

On price returns the order is the same: minimum variance 0.53, with shorts 0.46,
pairs -0.57, equal weight 0.59, SPY 0.67.

Stationary bootstrap (block 21, 5,000 draws), Sharpe differences:

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| Min variance minus SPY | -0.06 | -0.31 to +0.20 | 0.65 |
| Min variance minus equal weight | -0.01 | -0.22 to +0.22 | 0.96 |
| Shorts allowed minus long only | -0.05 | -0.19 to +0.08 | 0.45 |
| Min variance minus the regime overlay | +0.24 | -0.15 to +0.65 | 0.25 |
| Pairs, against zero | -0.56 | -0.99 to -0.13 | 0.01 |

## What this says

1. Minimum variance cuts volatility, not crash losses. It fell 31.7% in the 2020 crash
   against 33.7% for SPY, and SPY scaled to the same volatility fell 26.4%. It does
   help in slow selloffs: -10.7% in 2022 against -24.5%, -4.1% in 2011 against -18.6%.
2. Allowing shorts lowers the estimated risk but not the realized Sharpe: the short
   legs add estimation noise and double the trading cost.
3. The pairs book is market neutral (beta 0.03) but has no edge. Before costs it
   scores 0.26, inside the range the same rule earns on shuffled, demeaned returns
   where nothing is predictable (-0.17 to 0.41 over five seeds, mean 0.19). It turns
   over 38.7 times a year, so 10 bp per trade costs 3.9% a year.
4. Adding the pairs book to minimum variance lowers the Sharpe ratio in proportion to
   its size.
5. Minimum variance beats the regime overlay by 0.24 (p = 0.25). It does not beat
   holding SPY, at full size or scaled to its volatility.
