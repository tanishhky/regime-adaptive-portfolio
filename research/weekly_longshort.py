"""Weekly risk-minimizing and correlation-pairs long-short books on the sector ETFs.

Question (Tanishk, 2026-12-15): instead of the regime overlay, rebalance weekly to
minimize risk, counting moves in either direction, and trade correlated pairs of
sectors long-short with weights. What does that earn?

Every setting below was fixed before the first run.

  universe    the eleven sector SPDR ETFs; an ETF enters once it has 252 daily returns
  timing      decide at the close of the last trading day of each week, from data up
              to that close (as_of); the weights earn returns from the next trading
              day; holdings drift with prices until the next decision
  costs       10 bp per unit of weight traded; shorts pay a 25 bp a year borrow fee;
              cash (one minus net exposure) earns the Fama-French risk-free rate
  covariance  Ledoit-Wolf shrinkage on the trailing 252 daily simple returns
  gmv_long    minimum variance, weights sum to one, no shorts
  gmv_ls      minimum variance, weights sum to one, each weight in [-1, 1], gross <= 2
  pairs       the 5 most correlated pairs over 252 days; hedge ratio b = cov/var over
              252 days; spread s = r_i - b r_j; z = 20-day sum of s / (sd(s) sqrt 20);
              each pair gets corr * clip(-z, -2, 2) in its spread (long the sector that
              fell behind, short its partner), and the book is scaled to gross 1
  benchmarks  SPY; equal-weight sectors rebalanced weekly through the same simulator
  scoring     2009-01-05 to 2025-12-31, the paper's out-of-sample window; Sharpe on
              daily simple returns in excess of the risk-free rate; drawdowns on wealth;
              total returns (adjusted closes) as the main case, price returns as a check

    python research/weekly_longshort.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

DATA = ROOT / "data" / "raw" / "revision"
OUT = ROOT / "output" / "longshort"
START, END = pd.Timestamp("2009-01-05"), pd.Timestamp("2025-12-31")
LOOKBACK, PAIRS_K, SPREAD_DAYS = 252, 5, 20
COST, BORROW = 10 / 1e4, 25 / 1e4
SECTORS = list(config.SECTOR_ETFS)


# ------------------------------------------------------------------ decisions
def _window(rets: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Trailing LOOKBACK days ending at as_of, assets with a full window only."""
    w = rets.loc[:as_of].tail(LOOKBACK)
    assert w.index.max() <= as_of
    if len(w) < LOOKBACK:
        return w.iloc[:, :0]
    return w.loc[:, w.notna().all()]


def gmv_weights(rets: pd.DataFrame, as_of: pd.Timestamp, long_only: bool) -> pd.Series:
    w = _window(rets, as_of)
    n = w.shape[1]
    if n == 0:
        return pd.Series(dtype=float)
    S = LedoitWolf().fit(w.to_numpy()).covariance_ * 1e4
    if long_only:
        res = minimize(lambda x: x @ S @ x, np.full(n, 1 / n), jac=lambda x: 2 * S @ x,
                       bounds=[(0, 1)] * n, method="SLSQP",
                       constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                       options={"maxiter": 500, "ftol": 1e-12})
        x = res.x
    else:
        # w = u - v with u, v >= 0: sum w = 1, sum(u + v) <= 2, each |w| <= 1
        def f(z):
            x = z[:n] - z[n:]
            return x @ S @ x

        def g(z):
            x = z[:n] - z[n:]
            gx = 2 * S @ x
            return np.concatenate([gx, -gx])

        z0 = np.concatenate([np.full(n, 1 / n), np.zeros(n)])
        res = minimize(f, z0, jac=g, bounds=[(0, 1)] * (2 * n), method="SLSQP",
                       constraints=[{"type": "eq", "fun": lambda z: (z[:n] - z[n:]).sum() - 1},
                                    {"type": "ineq", "fun": lambda z: 2 - z.sum()}],
                       options={"maxiter": 500, "ftol": 1e-12})
        x = res.x[:n] - res.x[n:]
    x[np.abs(x) < 1e-6] = 0.0
    return pd.Series(x, index=w.columns)


def pairs_weights(rets: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    w = _window(rets, as_of)
    cols = list(w.columns)
    if len(cols) < 2:
        return pd.Series(dtype=float)
    C = w.corr()
    cand = sorted(((C.iloc[a, b], cols[a], cols[b]) for a in range(len(cols))
                   for b in range(a + 1, len(cols))), reverse=True)[:PAIRS_K]
    pos = pd.Series(0.0, index=cols)
    for rho, i, j in cand:
        b = w[i].cov(w[j]) / w[j].var()
        s = w[i] - b * w[j]
        z = s.tail(SPREAD_DAYS).sum() / (s.std() * np.sqrt(SPREAD_DAYS))
        a = rho * float(np.clip(-z, -2, 2))
        pos[i] += a
        pos[j] -= a * b
    gross = pos.abs().sum()
    return pos / gross if gross > 0 else pos


def equal_weights(rets: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    w = _window(rets, as_of)
    return pd.Series(1 / w.shape[1], index=w.columns) if w.shape[1] else pd.Series(dtype=float)


# ----------------------------------------------------------------- simulation
def decision_days(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar week."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W-FRI")).max().to_numpy())


def simulate(rets: pd.DataFrame, rf: pd.Series, rule, start=START, end=END) -> pd.DataFrame:
    """Daily log returns of a book rebalanced weekly by `rule(rets, as_of)`.

    Weights decided at the close of day d are traded at that close (cost paid on d)
    and earn returns from the next day; between decisions they drift with prices.
    """
    idx = rets.index[(rets.index >= start) & (rets.index <= end)]
    days = set(decision_days(rets.index))
    first = rets.index[rets.index < start][-1]          # decide on the close before START
    h = rule(rets, first).reindex(rets.columns).fillna(0.0)
    out = []
    for t in idx:
        R = rets.loc[t].fillna(0.0)
        net = h.sum()
        short = -h[h < 0].sum()
        Rp = float((h * R).sum() + (1 - net) * rf.loc[t] - short * BORROW / 252)
        h = h * (1 + R) / (1 + Rp)                       # drift to the close of t
        cost = 0.0
        if t in days and t < idx[-1]:
            new = rule(rets, t).reindex(rets.columns).fillna(0.0)
            cost = COST * float((new - h).abs().sum())
            h = new
        out.append((t, np.log1p(Rp - cost), cost, float(h.sum()), float(h.abs().sum())))
    return pd.DataFrame(out, columns=["date", "r", "cost", "net", "gross"]).set_index("date")


# -------------------------------------------------------------------- scoring
def sharpe(r: pd.Series, rf: pd.Series) -> float:
    ex = np.expm1(r) - rf.reindex(r.index)
    return float(ex.mean() / ex.std() * np.sqrt(252))


def max_dd(r: pd.Series) -> float:
    w = np.exp(np.concatenate([[0.0], r.cumsum().to_numpy()]))
    return float((w / np.maximum.accumulate(w) - 1).min())


def boot(a: pd.Series, b: pd.Series | None, rf: pd.Series, reps=5000, block=21, seed=7) -> dict:
    """Stationary bootstrap of Sharpe(a) - Sharpe(b), or of Sharpe(a) when b is None."""
    xa = (np.expm1(a) - rf.reindex(a.index)).to_numpy()
    xb = None if b is None else (np.expm1(b) - rf.reindex(b.index)).to_numpy()
    n, rng = len(xa), np.random.default_rng(seed)
    stat = lambda i: (xa[i].mean() / xa[i].std() - (0 if xb is None else xb[i].mean() / xb[i].std())) * np.sqrt(252)
    ar = np.arange(n)
    d = np.empty(reps)
    for k in range(reps):
        new = rng.random(n) < 1 / block
        new[0] = True
        blk = np.cumsum(new) - 1
        st = rng.integers(n, size=blk[-1] + 1)
        first = np.flatnonzero(new)
        d[k] = stat((st[blk] + ar - first[blk]) % n)
    pt = stat(ar)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(pt), "lo": float(lo), "hi": float(hi),
            "p": float(np.mean(np.abs(d - d.mean()) >= abs(pt)))}


def score(sim: pd.DataFrame, rf: pd.Series, spy: pd.Series) -> dict:
    r = sim["r"]
    yrs = len(r) / 252
    beta = float(np.cov(np.expm1(r), np.expm1(spy.reindex(r.index)))[0, 1] / np.expm1(spy.reindex(r.index)).var())
    return {"sharpe": sharpe(r, rf), "mean": float(252 * r.mean()), "vol": float(r.std() * np.sqrt(252)),
            "maxdd": max_dd(r), "beta": beta, "net": float(sim["net"].mean()),
            "gross": float(sim["gross"].mean()), "cost_yr": float(sim["cost"].sum() / yrs)}


EPISODES = [("2011", "2011-04-29", "2011-10-03"), ("2015-16", "2015-05-21", "2016-02-11"),
            ("2018 Q4", "2018-09-20", "2018-12-24"), ("2020", "2020-02-19", "2020-03-23"),
            ("2022", "2022-01-03", "2022-10-12")]


def episodes(r: pd.Series) -> dict:
    return {lab: float(np.expm1(r[(r.index > a) & (r.index <= b)].sum())) for lab, a, b in EPISODES}


# ---------------------------------------------------------------------- main
RULES = {"gmv_long": lambda R, t: gmv_weights(R, t, True),
         "gmv_ls": lambda R, t: gmv_weights(R, t, False),
         "pairs": pairs_weights,
         "ew_weekly": equal_weights}


def run_all(px: pd.DataFrame, rf: pd.Series) -> tuple[dict, dict]:
    rets = px[[c for c in SECTORS if c in px.columns]].pct_change()
    spy = np.log(px["SPY"]).diff()
    sims = {k: simulate(rets, rf, f) for k, f in RULES.items()}
    idx = sims["gmv_long"].index
    sims["spy"] = pd.DataFrame({"r": spy.reindex(idx).fillna(0.0), "cost": 0.0, "net": 1.0, "gross": 1.0})
    return sims, {k: score(v, rf, spy) for k, v in sims.items()}


def overlay_by_year() -> dict:
    """Where the regime overlay loses: its yearly log return minus the matched SPY mix's."""
    d = pd.read_csv(ROOT / "output" / "revision" / "runs" / "main.csv", index_col=0, parse_dates=True)
    px = pd.read_csv(DATA / "sectors.csv", index_col=0, parse_dates=True)
    ff = pd.read_csv(DATA / "ff5_daily.csv", index_col=0, parse_dates=True)
    rf = ff["RF"].reindex(d.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252)
    W = d[[c for c in d.columns if c.startswith("w_")]]
    W.columns = [c[2:] for c in W.columns]
    R = px[W.columns].pct_change().reindex(d.index).fillna(0.0)
    cash = (1 - W.sum(axis=1)).clip(lower=0)
    ov = np.log1p((W * R).sum(axis=1) + cash * rf - d["turnover"] * COST)
    e = float(W.sum(axis=1).mean())
    mix = np.log1p(e * px["SPY"].pct_change().reindex(d.index).fillna(0.0) + (1 - e) * rf)
    gap = (ov - mix).groupby(d.index.year).sum()
    return {int(y): round(100 * float(v), 1) for y, v in gap.items()}


def overlay_total_return(tr: pd.DataFrame, ff: pd.DataFrame) -> pd.Series:
    """The regime overlay's saved weights scored on total returns, 10 bp cost."""
    d = pd.read_csv(ROOT / "output" / "revision" / "runs" / "main.csv", index_col=0, parse_dates=True)
    W = d[[c for c in d.columns if c.startswith("w_")]]
    W.columns = [c[2:] for c in W.columns]
    R = tr[W.columns].pct_change().reindex(d.index).fillna(0.0)
    rf = ff["RF"].reindex(d.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252)
    cash = (1 - W.sum(axis=1)).clip(lower=0)
    return np.log1p((W * R).sum(axis=1) + cash * rf - d["turnover"] * COST)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ff = pd.read_csv(DATA / "ff5_daily.csv", index_col=0, parse_dates=True)
    tr = pd.read_csv(DATA / "sectors_total_return.csv", index_col=0, parse_dates=True)
    pr = pd.read_csv(DATA / "sectors.csv", index_col=0, parse_dates=True)
    rf_tr = ff["RF"].reindex(tr.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252)
    rf_pr = ff["RF"].reindex(pr.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252)

    S = {"settings": {"lookback": LOOKBACK, "pairs": PAIRS_K, "spread_days": SPREAD_DAYS,
                      "cost_bp": 10, "borrow_bp_yr": 25}}
    sims, S["total_return"] = run_all(tr, rf_tr)
    _, S["price_return"] = run_all(pr, rf_pr)
    for k, v in sims.items():
        v.to_csv(OUT / f"{k}.csv", float_format="%.10g")

    r = {k: v["r"] for k, v in sims.items()}
    S["boot"] = {
        "gmv_long_vs_ew": boot(r["gmv_long"], r["ew_weekly"], rf_tr),
        "gmv_long_vs_spy": boot(r["gmv_long"], r["spy"], rf_tr),
        "gmv_ls_vs_gmv_long": boot(r["gmv_ls"], r["gmv_long"], rf_tr),
        "gmv_ls_vs_spy": boot(r["gmv_ls"], r["spy"], rf_tr),
        "pairs_vs_zero": boot(r["pairs"], None, rf_tr),
    }
    # pairs before costs; turnover; the minimum-variance book with the pairs book on top
    gross_pairs = np.log1p(np.expm1(r["pairs"]) + sims["pairs"]["cost"])
    S["pairs_gross_sharpe"] = sharpe(gross_pairs, rf_tr)
    S["pairs_corr_spy"] = float(np.corrcoef(np.expm1(r["pairs"]), np.expm1(r["spy"]))[0, 1])
    S["pairs_turnover_yr"] = float(sims["pairs"]["cost"].sum() / COST / (len(r["pairs"]) / 252))
    S["combo"] = {}
    for lam in (0.5, 1.0):
        c = np.log1p(np.expm1(r["gmv_long"]) + lam * (np.expm1(r["pairs"]) - rf_tr.reindex(r["pairs"].index)))
        S["combo"][str(lam)] = {"sharpe": sharpe(c, rf_tr), "mean": float(252 * c.mean()), "maxdd": max_dd(c)}
    # SPY scaled to each minimum-variance book's volatility, the rest in cash
    S["spy_same_vol"] = {}
    for k in ("gmv_long", "gmv_ls"):
        e = float(r[k].std() / r["spy"].std())
        m = np.log1p(e * np.expm1(r["spy"]) + (1 - e) * rf_tr.reindex(r["spy"].index))
        S["spy_same_vol"][k] = {"exposure": e, "sharpe": sharpe(m, rf_tr), "maxdd": max_dd(m),
                                "covid": episodes(m)["2020"]}
    tr_ov = overlay_total_return(tr, ff)
    S["overlay_tr_sharpe"] = sharpe(tr_ov, rf_tr)
    S["boot"]["gmv_long_vs_overlay"] = boot(r["gmv_long"].reindex(tr_ov.index), tr_ov, rf_tr)
    S["episodes"] = {k: episodes(v) for k, v in r.items()}
    S["by_year"] = {k: {int(y): round(100 * float(x), 1) for y, x in v.groupby(v.index.year).sum().items()}
                    for k, v in r.items()}
    S["overlay_minus_mix_by_year"] = overlay_by_year()

    # Placebo: shuffled, demeaned returns (nine full-history sectors). Nothing can be forecast.
    pl = {}
    for seed in range(1, 6):
        ppx = pd.read_csv(DATA / f"placebo_seed{seed}.csv", index_col=0, parse_dates=True)
        prf = ff["RF"].reindex(ppx.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252)
        psims, sc = run_all(ppx, prf)
        pl[seed] = {k: v["sharpe"] for k, v in sc.items()}
        ps = psims["pairs"]
        pl[seed]["pairs_gross"] = sharpe(np.log1p(np.expm1(ps["r"]) + ps["cost"]), prf)
    S["placebo"] = pl
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))

    def line(k, m):
        return (f"{k:10s} Sharpe {m['sharpe']:5.2f}  mean {m['mean']:6.2%}  vol {m['vol']:6.2%}  "
                f"maxDD {m['maxdd']:7.1%}  beta {m['beta']:5.2f}  net {m['net']:5.2f}  gross {m['gross']:4.2f}  "
                f"cost/yr {m['cost_yr']:6.2%}")
    print("total returns, 2009 to 2025")
    for k, m in S["total_return"].items():
        print(line(k, m))
    print("price returns")
    for k, m in S["price_return"].items():
        print(line(k, m))
    for k, v in S["boot"].items():
        print(f"{k:22s} diff {v['diff']:+.2f}  95% [{v['lo']:+.2f}, {v['hi']:+.2f}]  p {v['p']:.3f}")
    print("pairs gross Sharpe", round(S["pairs_gross_sharpe"], 2), " corr with SPY", round(S["pairs_corr_spy"], 2),
          " turnover/yr", round(S["pairs_turnover_yr"], 1))
    print("combo", json.dumps(S["combo"]))
    print("SPY at the same vol", json.dumps(S["spy_same_vol"]))
    print("overlay TR Sharpe", round(S["overlay_tr_sharpe"], 2))
    print("placebo pairs gross by seed", [round(pl[s]["pairs_gross"], 2) for s in pl])
    print("placebo mean Sharpe", {k: round(np.mean([pl[s][k] for s in pl]), 2) for k in pl[1]})
    print("episodes", json.dumps({k: {e: round(100 * x, 1) for e, x in v.items()} for k, v in S["episodes"].items()}))
    print("overlay minus mix by year", S["overlay_minus_mix_by_year"])


if __name__ == "__main__":
    main()
