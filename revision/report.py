"""Turn the revision runs into the paper's tables, figures and numbers.

    python revision/report.py

Reads output/revision/runs/*.csv (written by revision/run.py) and the price
files under data/raw/revision/. Writes paper/tables/*.tex, paper/fig/rev_*.pdf
and output/revision/summary.json. One scoring rule throughout:
  returns  rebuilt from the weights that earned each day: the log of the
           weighted simple return plus cash at the risk-free rate, less the
           engine's own trading cost (see run())
  Sharpe   annualized mean over standard deviation of daily simple returns
           in excess of the Fama-French risk-free rate
  drawdown worst peak-to-trough fall in wealth, exp(cumulative log return)
  mixes    e * risky + (1 - e) * risk-free in simple returns, rebalanced
           daily, with e the overlay's own average equity exposure
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import config  # noqa: E402
from src.robustness import baselines as bl  # noqa: E402
from src.robustness.cross_asset import UNIVERSES  # noqa: E402

DATA = ROOT / "data" / "raw" / "revision"
RUNS = ROOT / "output" / "revision" / "runs"
TABLES = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "fig"
SEEDS = [1, 2, 3, 4, 5]
BOOT_REPS, BOOT_BLOCK = 5000, 21

GOLD, INK, BLUE, GREY = "#B07D1F", "#222222", "#3A6EA5", "#9A9A9A"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "figure.dpi": 150,
})

# --------------------------------------------------------------------- data
ff = pd.read_csv(DATA / "ff5_daily.csv", index_col=0, parse_dates=True)
RF_ALL = ff["RF"] / 100 if ff["RF"].abs().mean() > 0.01 else ff["RF"]
sectors = pd.read_csv(DATA / "sectors.csv", index_col=0, parse_dates=True)
SECTOR_TICKERS = [t for t in config.SECTOR_ETFS if t in sectors.columns]
LOGRET = np.log(sectors / sectors.shift(1))


def rf_on(idx) -> pd.Series:
    return RF_ALL.reindex(idx).fillna(config.RISK_FREE_RATE_ANNUAL / 252)


def prices_for(name: str) -> pd.DataFrame:
    if name.startswith("universe_"):
        return pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True)
    if name.startswith("placebo_"):
        seed = name.rsplit("seed", 1)[1]
        return pd.read_csv(DATA / f"placebo_seed{seed}.csv", index_col=0, parse_dates=True)
    return sectors


def weights_of(d: pd.DataFrame) -> pd.DataFrame:
    W = d[[c for c in d.columns if c.startswith("w_")]].copy()
    W.columns = [c[2:] for c in W.columns]
    return W


def run(name: str) -> pd.DataFrame:
    """Load a run and rebuild its returns from the weights that earned each day.

    The engine that produced the published runs added up weighted log returns,
    which understates any diversified or part-cash portfolio; the corrected
    engine compounds simple returns. The weights do not depend on realized
    portfolio returns, so either kind of run is rebuilt the same way: the log
    of the weighted simple return, less the day's trading cost (turnover times
    the cost rate). The engine's own returns must match one of the two
    accountings, which checks that the weights are the ones that earned each day.
    """
    d = pd.read_csv(RUNS / f"{name}.csv", index_col=0, parse_dates=True)
    W = weights_of(d)
    lr = np.log(prices_for(name)).diff().reindex(d.index)[W.columns]
    rf = rf_on(d.index)
    cash = (1 - W.sum(axis=1)).clip(lower=0)
    bps = 0 if name == "cost0" else config.TRANSACTION_COST_BPS
    cost = d["turnover"] * bps / 1e4
    gross = (W * np.expm1(lr).fillna(0)).sum(axis=1) + cash * rf
    old = (W * lr.fillna(0)).sum(axis=1) + cash * rf - cost
    dev = min(float((np.log1p(gross - cost) - d["strategy"]).abs().max()),
              float((old - d["strategy"]).abs().max()))
    assert dev < 1e-8, f"{name}: returns do not match the weights ({dev:.2e})"
    d["strategy_engine"] = d["strategy"]
    d["cost"] = cost
    d["gross"] = np.log1p(gross)
    d["strategy"] = np.log1p(gross - cost)
    return d


# ------------------------------------------------------------------ scoring
def sharpe(r: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """Annualized Sharpe ratio of daily simple returns in excess of the
    risk-free rate. On simple returns a constant mix of an asset and cash has
    the asset's Sharpe ratio, which makes the matched mixes exact benchmarks.
    `r` is a daily log return."""
    ex = np.expm1(r) - rf
    return float(ex.mean() / ex.std() * np.sqrt(252))


def max_dd(r: pd.Series) -> float:
    w = np.exp(r.cumsum())
    w = pd.concat([pd.Series([1.0]), w.reset_index(drop=True)])
    return float((w / w.cummax() - 1).min())


def score(r: pd.Series, rf: pd.Series, exposure=None, turnover=None) -> dict:
    yrs = len(r) / 252
    out = {"sharpe": sharpe(r, rf), "mean": float(252 * r.mean()),
           "vol": float(r.std() * np.sqrt(252)), "maxdd": max_dd(r)}
    if exposure is not None:
        out["exposure"] = float(exposure.mean())
    if turnover is not None:
        out["turnover"] = float(turnover.sum() / yrs)
    return out


def mix(risky: pd.Series, e: float, rf: pd.Series) -> pd.Series:
    """Constant share e in an asset with log return `risky`, rest in cash,
    rebalanced daily without cost."""
    return np.log1p(e * np.expm1(risky) + (1 - e) * rf)


def ew_log(lr: pd.DataFrame) -> pd.Series:
    """Log return of an equal-weight portfolio rebalanced daily."""
    return np.log1p(np.expm1(lr).mean(axis=1))


def boot_sharpe_diff(a: pd.Series, b: pd.Series, rf: pd.Series, seed=7) -> dict:
    """Stationary bootstrap (Politis-Romano) of Sharpe(a) - Sharpe(b), paired days."""
    xa, xb = (np.expm1(a) - rf).to_numpy(), (np.expm1(b) - rf).to_numpy()
    n = len(xa)
    rng = np.random.default_rng(seed)
    p = 1.0 / BOOT_BLOCK
    diffs = np.empty(BOOT_REPS)
    ar = np.arange(n)
    for k in range(BOOT_REPS):
        new = rng.random(n) < p
        new[0] = True
        block = np.cumsum(new) - 1
        starts = rng.integers(n, size=block[-1] + 1)
        first = np.flatnonzero(new)
        idx = (starts[block] + ar - first[block]) % n
        sa, sb = xa[idx], xb[idx]
        diffs[k] = (sa.mean() / sa.std() - sb.mean() / sb.std()) * np.sqrt(252)
    point = (xa.mean() / xa.std() - xb.mean() / xb.std()) * np.sqrt(252)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided p from the bootstrap distribution centered on zero
    pval = float(np.mean(np.abs(diffs - diffs.mean()) >= abs(point)))
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "p": pval}


# ---------------------------------------------------------------- formatting
def f2(x):
    return f"{x:.2f}".replace("-", "$-$")


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%".replace("-", "$-$")


def write_table(name: str, body: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body)


# =================================================================== results
S = {}
main = run("main")
idx = main.index
rf = rf_on(idx)
e = float(main["exposure"].mean())
spy = LOGRET["SPY"].reindex(idx).fillna(0.0)
ew = ew_log(LOGRET[SECTOR_TICKERS].reindex(idx)).fillna(0.0)
W_MAIN = weights_of(main)
R_MAIN = np.expm1(LOGRET.reindex(idx)[W_MAIN.columns]).fillna(0.0)

base_kw = dict(prices=sectors, sector_tickers=SECTOR_TICKERS, ff_data=ff)
rp = bl.risk_parity_strategy(**base_kw).reindex(idx).fillna(0.0)
baselines = {
    "Volatility targeting (12\\%)": bl.vol_targeting_strategy(**base_kw),
    "200-day moving average": bl.ma_timing_strategy(**base_kw),
    "Drawdown control": bl.drawdown_control_strategy(**base_kw),
    "Inverse-volatility sectors (always invested)": rp,
}

rows = {
    "overlay": (main["strategy"], main["exposure"], main["turnover"]),
    "mix_spy": (mix(spy, e, rf), None, None),
    "mix_rp": (mix(rp, e, rf), None, None),
    "spy": (spy, None, None),
    "ew": (ew, None, None),
}
S["window"] = [str(idx[0].date()), str(idx[-1].date()), len(idx)]
S["exposure"] = e
S["headline"] = {k: score(r, rf, x, t) for k, (r, x, t) in rows.items()}
c0 = run("cost0")
S["headline"]["overlay_cost0"] = score(c0["strategy"], rf_on(c0.index),
                                       c0["exposure"], c0["turnover"])
S["boot_vs_mix_spy"] = boot_sharpe_diff(main["strategy"], rows["mix_spy"][0], rf)
S["boot_vs_mix_rp"] = boot_sharpe_diff(main["strategy"], rows["mix_rp"][0], rf)
S["boot_vs_spy"] = boot_sharpe_diff(main["strategy"], spy, rf)
S["baselines"] = {k: score(v.reindex(idx).fillna(0.0), rf) for k, v in baselines.items()}

# Dividends. The engine trades on price data, as in every version of the
# paper; here the same decisions are paid total returns (adjusted closes),
# with the same daily trading cost, and every benchmark is rebuilt the same way.
TRLOG = np.log(pd.read_csv(DATA / "sectors_total_return.csv", index_col=0, parse_dates=True)).diff()
_W = weights_of(main)
_TR = np.expm1(TRLOG.reindex(idx)[_W.columns]).fillna(0.0)
_cash = (1 - _W.sum(axis=1)).clip(lower=0)
ov_tr = np.log1p((_W * _TR).sum(axis=1) + _cash * rf - main["cost"])
ov0_tr = np.log1p((_W * _TR).sum(axis=1) + _cash * rf)
spy_tr = TRLOG["SPY"].reindex(idx).fillna(0.0)
ew_tr = ew_log(TRLOG[SECTOR_TICKERS].reindex(idx)).fillna(0.0)
_adj = pd.read_csv(DATA / "sectors_total_return.csv", index_col=0, parse_dates=True)
rp_tr = bl.risk_parity_strategy(prices=_adj, sector_tickers=SECTOR_TICKERS, ff_data=ff).reindex(idx).fillna(0.0)
TRROWS = {"overlay": ov_tr, "overlay_cost0": ov0_tr, "mix_spy": mix(spy_tr, e, rf),
          "mix_rp": mix(rp_tr, e, rf), "spy": spy_tr, "ew": ew_tr}
S["total_return"] = {k: score(v, rf) for k, v in TRROWS.items()}
S["boot_tr_vs_mix_spy"] = boot_sharpe_diff(ov_tr, TRROWS["mix_spy"], rf)
S["boot_tr_vs_mix_rp"] = boot_sharpe_diff(ov_tr, TRROWS["mix_rp"], rf)
# Mechanism: the exposure chosen at the close of day t (the column holds the
# exposure that EARNED each day, set at the previous close, so shift it back)
# against that same day's SPY return, which the July engine was paid, and
# against the next day's, which the corrected engine earns.
# Same decisions, July timing: pay the weights chosen at each close the return
# of that same day (no costs, as in the cost-free run it is compared with).
W, R = W_MAIN, R_MAIN
chosen = W.shift(-1).fillna(W)
gross = np.log1p((W * R).sum(axis=1) + (1 - W.sum(axis=1)) * rf)
sameday = np.log1p((chosen * R).sum(axis=1) + (1 - chosen.sum(axis=1)) * rf)
S["rebuilt_gross"] = score(gross, rf)
S["same_day_pay"] = score(sameday, rf)

H = S["headline"]
E = pct(e, 0)
TRS = S["total_return"]
lines = [
    ("Overlay, 10 bp cost", H["overlay"], pct(H["overlay"]["exposure"], 0), TRS["overlay"]),
    ("Overlay, no cost", H["overlay_cost0"], pct(H["overlay_cost0"]["exposure"], 0), TRS["overlay_cost0"]),
    (f"{E} SPY, rest cash", H["mix_spy"], E, TRS["mix_spy"]),
    (f"{E} inverse-vol. sectors, rest cash", H["mix_rp"], E, TRS["mix_rp"]),
    ("SPY", H["spy"], "100\\%", TRS["spy"]),
    ("Equal-weight sectors", H["ew"], "100\\%", TRS["ew"]),
]
body = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
        "& \\multicolumn{5}{c}{Price returns} & With dividends \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-7}",
        "& Sharpe & Mean & Volatility & Worst & Average & Sharpe \\\\",
        "& & log return & & drawdown & exposure & \\\\", "\\midrule"]
for label, m, x, mt in lines:
    body.append(f"{label} & {f2(m['sharpe'])} & {pct(m['mean'], 2)} & {pct(m['vol'], 2)} & {pct(m['maxdd'])} & {x} & {f2(mt['sharpe'])} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("headline", "\n".join(body) + "\n")

body = ["\\begin{tabular}{lrrrr}", "\\toprule",
        "& Sharpe & Mean log return & Volatility & Worst drawdown \\\\", "\\midrule",
        f"Regime-adaptive overlay & {f2(H['overlay']['sharpe'])} & {pct(H['overlay']['mean'], 2)} & {pct(H['overlay']['vol'], 2)} & {pct(H['overlay']['maxdd'])} \\\\",
        "\\midrule"]
for k, m in S["baselines"].items():
    body.append(f"{k} & {f2(m['sharpe'])} & {pct(m['mean'], 2)} & {pct(m['vol'], 2)} & {pct(m['maxdd'])} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("baselines", "\n".join(body) + "\n")

# ------------------------------------------------------------------ placebo
pl = {}
for s in SEEDS:
    for eng in ("prefix", "fixed"):
        f = RUNS / f"placebo_{eng}_seed{s}.csv"
        if f.exists():
            d = run(f"placebo_{eng}_seed{s}")
            r, rfp = d["strategy"], rf_on(d.index)
            sh = sharpe(r, rfp)
            pl.setdefault(eng, {})[s] = {"sharpe": sh, "t": sh * np.sqrt(len(r) / 252),
                                        "maxdd": max_dd(r), "exposure": float(d["exposure"].mean())}
            if eng == "fixed":
                ppx = prices_for(f"placebo_fixed_seed{s}")
                plr = np.log(ppx[[c for c in SECTOR_TICKERS if c in ppx.columns]]).diff().reindex(d.index)
                pl[eng][s]["mix"] = sharpe(mix(ew_log(plr).fillna(0.0), float(d["exposure"].mean()), rfp), rfp)
S["placebo"] = pl
body = ["\\begin{tabular}{lrrrrr}", "\\toprule",
        "& \\multicolumn{2}{c}{Engine before the fix} & \\multicolumn{2}{c}{Engine after the fix} & \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Shuffled path & Sharpe & $t$ & Sharpe & $t$ & Matched mix \\\\", "\\midrule"]
for s in SEEDS:
    a, b = pl.get("prefix", {}).get(s), pl.get("fixed", {}).get(s)
    if a and b:
        body.append(f"Seed {s} & {f2(a['sharpe'])} & {f2(a['t'])} & {f2(b['sharpe'])} & {f2(b['t'])} & {f2(b['mix'])} \\\\")
if pl.get("prefix") and pl.get("fixed"):
    ma = np.mean([v["sharpe"] for v in pl["prefix"].values()])
    mb = np.mean([v["sharpe"] for v in pl["fixed"].values()])
    mm = np.mean([v["mix"] for v in pl["fixed"].values()])
    S["placebo_mean"] = {"prefix": float(ma), "fixed": float(mb), "mix": float(mm)}
    body += ["\\midrule", f"Mean & {f2(ma)} & & {f2(mb)} & & {f2(mm)} \\\\"]
body += ["\\bottomrule", "\\end{tabular}"]
write_table("placebo", "\n".join(body) + "\n")

# ----------------------------------------------------------------- ablation
from src.robustness.ablation import ABLATION_CONFIGS  # noqa: E402
LABEL = {"full_ensemble": "All four (2-of-4)", "cusum_only": "CUSUM only",
         "correlation_only": "Correlation only", "breadth_only": "Breadth only",
         "skewness_only": "Skewness only", "no_cusum": "Without CUSUM",
         "no_correlation": "Without correlation", "no_breadth": "Without breadth",
         "no_skewness": "Without skewness"}
ab = {}
for arm, active in ABLATION_CONFIGS:
    d = main if arm == "full_ensemble" else run(f"ablation_{arm}")
    r_, x_ = d["strategy"], d["exposure"]
    ei = float(x_.mean())
    m = score(r_, rf_on(d.index), x_, d["turnover"])
    # A constant mix has the risky asset's Sharpe ratio (its excess return is the
    # asset's, scaled), so the mix is the benchmark for risk, not for Sharpe.
    m["mix_sharpe"] = sharpe(mix(spy.reindex(d.index).fillna(0), ei, rf_on(d.index)), rf_on(d.index))
    m["mix_maxdd"] = max_dd(mix(spy.reindex(d.index).fillna(0), ei, rf_on(d.index)))
    m["stressed"] = float((d["stress"] > 0.5).mean())
    m["rule"] = f"top-{min(2, len(active))}"
    ab[arm] = m
S["ablation"] = ab
body = ["\\begin{tabular}{llrrrrr}", "\\toprule",
        "Detectors & Rule & Sharpe & Worst & Average & Days with & Matched SPY mix: \\\\",
        "& & & drawdown & exposure & $P(\\text{stress})>0.5$ & worst drawdown \\\\", "\\midrule"]
for i, (arm, _) in enumerate(ABLATION_CONFIGS):
    m = ab[arm]
    if i in (1, 5):
        body.append("\\midrule")
    body.append(f"{LABEL[arm]} & {m['rule']} & {f2(m['sharpe'])} & {pct(m['maxdd'])} & {pct(m['exposure'], 0)} & {pct(m['stressed'], 0)} & {pct(m['mix_maxdd'])} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("ablation", "\n".join(body) + "\n")

# -------------------------------------------------------------- cross-asset
ca = {}
for name, tickers, _, bench in UNIVERSES:
    key = name.lower().replace("-", "_")
    f = RUNS / f"universe_{key}.csv"
    if not f.exists():
        continue
    d = run(f"universe_{key}")
    px = pd.read_csv(DATA / f"universe_{key}.csv", index_col=0, parse_dates=True)
    lr = np.log(px / px.shift(1))
    held = [t for t in tickers if t in px.columns]
    # Score only days on which every asset in the universe has a price, so the
    # strategy and its benchmarks see the same opportunity set.
    full = lr[held].reindex(d.index).notna().all(axis=1)
    dd_ = d[full]
    ridx = dd_.index
    rfi = rf_on(ridx)
    ei = float(dd_["exposure"].mean())
    ewi = ew_log(lr[held].reindex(ridx))
    ca[name] = {
        "window": [str(ridx[0].date()), str(ridx[-1].date()), len(ridx)],
        "overlay": score(dd_["strategy"], rfi, dd_["exposure"], dd_["turnover"]),
        "ew": score(ewi, rfi),
        "mix_ew": score(mix(ewi, ei, rfi), rfi),
        "boot_vs_mix_ew": boot_sharpe_diff(dd_["strategy"], mix(ewi, ei, rfi), rfi),
    }
S["cross_asset"] = ca
NAMES = {"Multi-Asset": "Multi-asset", "International": "International",
         "Factor": "US factors"}
body = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
        "Universe & Window & \\multicolumn{3}{c}{Overlay} & \\multicolumn{2}{c}{Equal weight} & Matched mix \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}",
        "& & Sharpe & Worst drawdown & Exposure & Sharpe & Worst drawdown & Worst drawdown \\\\", "\\midrule"]
for name, m in ca.items():
    w0, w1 = m["window"][0][:4], m["window"][1][:4]
    body.append(f"{NAMES.get(name, name)} & {w0} to {w1} & {f2(m['overlay']['sharpe'])} & {pct(m['overlay']['maxdd'])} & {pct(m['overlay']['exposure'], 0)} & {f2(m['ew']['sharpe'])} & {pct(m['ew']['maxdd'])} & {pct(m['mix_ew']['maxdd'])} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("crossasset", "\n".join(body) + "\n")

# ----------------------------------------------------------------- episodes
EPISODES = [("2011 euro crisis", "2011-04-29", "2011-10-03"),
            ("2015 to 2016 oil and China", "2015-05-21", "2016-02-11"),
            ("2018 fourth quarter", "2018-09-20", "2018-12-24"),
            ("2020 Covid crash", "2020-02-19", "2020-03-23"),
            ("2022 rate hikes", "2022-01-03", "2022-10-12")]
ep = {}
mixs = rows["mix_spy"][0]
for label, a, b in EPISODES:
    win = (idx > pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
    ex = main["exposure"][win]
    ep[label] = {
        "overlay": float(np.expm1(main["strategy"][win].sum())),
        "mix": float(np.expm1(mixs[win].sum())),
        "spy": float(np.expm1(spy[win].sum())),
        "exposure_mean": float(ex.mean()),
        "exp_peak": float(ex.iloc[0]),
        "exp_trough": float(ex.iloc[-1]),
        "days": int(win.sum()),
    }
S["episodes"] = ep
body = ["\\begin{tabular}{lrrrrr}", "\\toprule",
        "Episode (SPY peak to trough) & Overlay & Matched & SPY & \\multicolumn{2}{c}{Overlay exposure} \\\\",
        "\\cmidrule(lr){5-6}",
        "& & SPY mix & & at peak & at trough \\\\", "\\midrule"]
for label, m in ep.items():
    body.append(f"{label} & {pct(m['overlay'])} & {pct(m['mix'])} & {pct(m['spy'])} & {pct(m['exp_peak'], 0)} & {pct(m['exp_trough'], 0)} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("episodes", "\n".join(body) + "\n")

crash = pd.Series(False, index=idx)
rebound = pd.Series(False, index=idx)
for _, a_, b_ in EPISODES:
    crash |= (idx > pd.Timestamp(a_)) & (idx <= pd.Timestamp(b_))
    rebound |= pd.Series(idx.isin(idx[idx > pd.Timestamp(b_)][:126]), index=idx)
rebound &= ~crash
calm = ~(crash | rebound)
# Exact decomposition of the overlay minus the matched SPY mix, day by day:
#   timing = gross overlay - inverse-volatility sectors at constant exposure
#            (the same assets and base weighting, with no regime response)
#   cost   = net overlay - gross overlay
#   book   = inverse-volatility sectors - SPY, both at constant exposure
iv_mix = rows["mix_rp"][0]
parts = {"timing": main["gross"] - iv_mix, "cost": main["strategy"] - main["gross"],
         "book": iv_mix - mixs}
split = {}
for lab, msk in [("crash", crash), ("rebound", rebound), ("calm", calm),
                 ("all", pd.Series(True, index=idx))]:
    m = {k: float(v[msk].sum()) for k, v in parts.items()}
    m["total"] = float((main["strategy"] - mixs)[msk].sum())
    m["days"] = int(msk.sum())
    m["exposure"] = float(main["exposure"][msk].mean())
    split[lab] = m
assert abs(split["all"]["total"] - sum(split["all"][k] for k in parts)) < 1e-9
_ivtr, _mxtr = TRROWS["mix_rp"], TRROWS["mix_spy"]
S["split_tr_all"] = {"timing": float((ov0_tr - _ivtr).sum()), "cost": float((ov_tr - ov0_tr).sum()),
                     "book": float((_ivtr - _mxtr).sum()), "total": float((ov_tr - _mxtr).sum())}
S["split"] = split
SPLITLAB = {"crash": "The five episodes", "rebound": "126 days after each trough",
            "calm": "All other days", "all": "Whole sample"}


def sgn(x):
    return f"{100 * x:+.1f}".replace("-", "$-$").replace("+", "$+$")


body = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
        "& Days & Overlay & Regime & Trading & Sectors & Overlay minus \\\\",
        "& & exposure & response & cost & instead of SPY & matched SPY mix \\\\", "\\midrule"]
for lab, m in split.items():
    if lab == "all":
        body.append("\\midrule")
    body.append(f"{SPLITLAB[lab]} & {m['days']:,} & {pct(m['exposure'], 0)} & {sgn(m['timing'])} & {sgn(m['cost'])} & {sgn(m['book'])} & {sgn(m['total'])} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("split", "\n".join(body) + "\n")

# Does exposure anticipate returns, or follow them? Exposure held at the start
# of each month against the SPY excess return of the month before and of that
# month (non-overlapping, so the usual standard error of a correlation holds).
mo = pd.DataFrame({"e": main["exposure"], "x": spy - rf})
g = mo.groupby(mo.index.to_period("M"))
first, ret = g["e"].first(), g["x"].sum()
S["exposure_corr"] = {"prev_month": float(np.corrcoef(first[1:], ret.shift(1)[1:])[0, 1]),
                      "this_month": float(np.corrcoef(first, ret)[0, 1]), "months": int(len(first))}

# -------------------------------------------------------------------- figures
FIGS.mkdir(parents=True, exist_ok=True)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
for r_, lab, col, lw in [(spy, "SPY", GREY, 1.0), (mixs, f"Constant {e:.0%} SPY, rest cash", BLUE, 1.1),
                         (main["strategy"], "Regime-adaptive overlay", GOLD, 1.4)]:
    w = np.exp(r_.cumsum())
    a1.plot(w.index, w, color=col, lw=lw, label=lab)
    a2.plot(w.index, w / w.cummax() - 1, color=col, lw=lw)
a1.set_yscale("log")
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter  # noqa: E402
a1.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 6]))
a1.yaxis.set_minor_locator(NullLocator())
a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
a1.set_ylabel("Wealth (log scale)")
a1.legend(frameon=False, loc="upper left")
a2.set_ylabel("Drawdown")
a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
fig.savefig(FIGS / "rev_wealth.pdf")
plt.close(fig)

if pl.get("prefix") and pl.get("fixed"):
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    for j, (eng, col, lab) in enumerate([("prefix", GOLD, "Engine before the fix"),
                                         ("fixed", BLUE, "Engine after the fix")]):
        ys = [pl[eng][s]["sharpe"] for s in SEEDS if s in pl[eng]]
        ax.scatter(ys, [j] * len(ys), color=col, s=28, zorder=3)
        ax.plot([np.mean(ys)] * 2, [j - 0.25, j + 0.25], color=col, lw=2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks([0, 1], ["Engine before the fix", "Engine after the fix"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Sharpe ratio on shuffled, demeaned returns (five paths; bar = mean)")
    fig.savefig(FIGS / "rev_placebo.pdf")
    plt.close(fig)

win = (idx >= "2020-01-15") & (idx <= "2020-06-30")
fig, (b1, b2) = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True)
spw = np.exp(spy[win].cumsum())
b1.plot(spw.index, spw / spw.cummax() - 1, color=GREY, lw=1.1, label="SPY drawdown")
b1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b1.legend(frameon=False, loc="lower left")
b2.plot(idx[win], main["exposure"][win], color=GOLD, lw=1.4, label="Equity exposure held")
b2.plot(idx[win], main["stress"][win], color=INK, lw=0.9, ls="--", label="$P(\\mathrm{stress})$ at the close")
b2.set_ylim(-0.02, 1.6)
b2.set_yticks([0, 0.5, 1.0])
b2.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.6, columnspacing=1.2)
fig.savefig(FIGS / "rev_covid.pdf")
plt.close(fig)

# ----------------------------------------------------- numbers for the prose
NUM = {}


def num(name, text):
    NUM[name] = text


def tex_pct(x, d=1):
    return f"{100 * x:.{d}f}\\%".replace("-", "$-$")


def tex_f2(x):
    return f"{x:.2f}".replace("-", "$-$")


num("WinStart", pd.Timestamp(S["window"][0]).strftime("%B %Y").replace(" ", "~"))
num("WinEnd", pd.Timestamp(S["window"][1]).strftime("%B %Y").replace(" ", "~"))
num("NDays", f"{S['window'][2]:,}".replace(",", "{,}"))
num("Exposure", tex_pct(e, 0))
for key, tag in [("overlay", "Ov"), ("overlay_cost0", "OvZero"), ("mix_spy", "Mix"),
                 ("mix_rp", "MixRP"), ("spy", "Spy"), ("ew", "Ew")]:
    m = H[key]
    num(f"{tag}Sharpe", tex_f2(m["sharpe"]))
    num(f"{tag}Mean", tex_pct(m["mean"], 2))
    num(f"{tag}Vol", tex_pct(m["vol"], 2))
    num(f"{tag}DD", tex_pct(m["maxdd"]))
num("OvTurnover", f"{H['overlay']['turnover']:.1f}")
num("SameDaySharpe", tex_f2(S["same_day_pay"]["sharpe"]))
num("SameDayDD", tex_pct(S["same_day_pay"]["maxdd"]))
num("RebuiltSharpe", tex_f2(S["rebuilt_gross"]["sharpe"]))
for key, tag in [("boot_vs_mix_spy", "BootMix"), ("boot_vs_mix_rp", "BootRP"), ("boot_vs_spy", "BootSpy")]:
    b = S[key]
    num(f"{tag}Diff", tex_f2(b["diff"]))
    num(f"{tag}Lo", tex_f2(b["lo"]))
    num(f"{tag}Hi", tex_f2(b["hi"]))
    num(f"{tag}P", f"{b['p']:.3f}")
for k, tag in [("Volatility targeting (12\\%)", "VT"), ("200-day moving average", "MA"),
               ("Drawdown control", "DDC"), ("Inverse-volatility sectors (always invested)", "RP")]:
    num(f"{tag}Sharpe", tex_f2(S["baselines"][k]["sharpe"]))
    num(f"{tag}DD", tex_pct(S["baselines"][k]["maxdd"]))
if "placebo_mean" in S:
    pre = [v["sharpe"] for v in pl["prefix"].values()]
    fix = [v["sharpe"] for v in pl["fixed"].values()]
    tpre = [v["t"] for v in pl["prefix"].values()]
    tfix = [v["t"] for v in pl["fixed"].values()]
    num("PlPreMean", tex_f2(np.mean(pre))); num("PlFixMean", tex_f2(np.mean(fix)))
    num("PlMixMean", tex_f2(S["placebo_mean"]["mix"]))
    num("PlPreMin", tex_f2(min(pre))); num("PlPreMax", tex_f2(max(pre)))
    num("PlFixMin", tex_f2(min(fix))); num("PlFixMax", tex_f2(max(fix)))
    num("PlPreTMin", tex_f2(min(tpre))); num("PlFixTMax", tex_f2(max(abs(x) for x in tfix)))
    num("PlN", str(len(pre)))
singles = {k: v for k, v in ab.items() if k.endswith("_only")}
best = max(singles, key=lambda k: singles[k]["sharpe"])
num("AbFull", tex_f2(ab["full_ensemble"]["sharpe"]))
num("AbBestName", LABEL[best].replace(" only", "").lower())
num("AbBestSharpe", tex_f2(singles[best]["sharpe"]))
num("AbBeatMix", str(sum(v["sharpe"] > v["mix_sharpe"] for v in ab.values())))
num("AbN", str(len(ab)))
ARMTAG = {"full_ensemble": "Full", "cusum_only": "Cusum", "correlation_only": "Corr",
          "breadth_only": "Breadth", "skewness_only": "Skew", "no_cusum": "NoCusum",
          "no_correlation": "NoCorr", "no_breadth": "NoBreadth", "no_skewness": "NoSkew"}
for arm, m in ab.items():
    num(f"Ab{ARMTAG[arm]}", tex_f2(m["sharpe"]))
    num(f"Ab{ARMTAG[arm]}DD", tex_pct(m["maxdd"]))
    num(f"Ab{ARMTAG[arm]}Exp", tex_pct(m["exposure"], 0))
    num(f"Ab{ARMTAG[arm]}Mix", tex_f2(m["mix_sharpe"]))
    num(f"Ab{ARMTAG[arm]}MixDD", tex_pct(m["mix_maxdd"]))
num("AbShallower", str(sum(v["maxdd"] > v["mix_maxdd"] for v in ab.values())))
_gaps = [100 * (v["maxdd"] - v["mix_maxdd"]) for v in ab.values() if v["maxdd"] > v["mix_maxdd"]]
num("AbGapMin", f"{min(_gaps):.1f}"); num("AbGapMax", f"{max(_gaps):.1f}")
num("AbMinSharpe", tex_f2(min(v["sharpe"] for v in ab.values())))
num("AbMaxSharpe", tex_f2(max(v["sharpe"] for v in ab.values())))
for name, m in ca.items():
    tag = {"Multi-Asset": "Multi", "International": "Intl", "Factor": "Factor"}[name]
    num(f"{tag}Sharpe", tex_f2(m["overlay"]["sharpe"]))
    num(f"{tag}DD", tex_pct(m["overlay"]["maxdd"]))
    num(f"{tag}EwSharpe", tex_f2(m["ew"]["sharpe"]))
    num(f"{tag}MixSharpe", tex_f2(m["mix_ew"]["sharpe"]))
    num(f"{tag}MixDD", tex_pct(m["mix_ew"]["maxdd"]))
    num(f"{tag}EwDD", tex_pct(m["ew"]["maxdd"]))
    num(f"{tag}BootP", f"{m['boot_vs_mix_ew']['p']:.3f}")
    num(f"{tag}Start", m["window"][0][:4])
EPTAG = {"2011 euro crisis": "Eu", "2015 to 2016 oil and China": "Oil",
         "2018 fourth quarter": "Q", "2020 Covid crash": "Cov", "2022 rate hikes": "Hike"}
for lab, m in ep.items():
    tg = EPTAG[lab]
    num(f"Ep{tg}Ov", tex_pct(m["overlay"])); num(f"Ep{tg}Mix", tex_pct(m["mix"]))
    num(f"Ep{tg}Spy", tex_pct(m["spy"]))
    num(f"Ep{tg}Peak", tex_pct(m["exp_peak"], 0)); num(f"Ep{tg}Trough", tex_pct(m["exp_trough"], 0))
num("EpBeatMix", str(sum(m["overlay"] > m["mix"] for m in ep.values())))
num("EpN", str(len(ep)))
cov = ep["2020 Covid crash"]
num("CovOv", tex_pct(cov["overlay"])); num("CovMix", tex_pct(cov["mix"]))
num("CovSpy", tex_pct(cov["spy"]))
for lab, tg in [("crash", "Crash"), ("rebound", "Reb"), ("calm", "Calm"), ("all", "All")]:
    for k, kt in [("timing", "Timing"), ("cost", "Cost"), ("book", "Book"), ("total", "Total")]:
        num(f"Split{tg}{kt}", f"{abs(100 * split[lab][k]):.1f}")
    num(f"Split{tg}Exp", tex_pct(split[lab]["exposure"], 0))
    num(f"Split{tg}Days", f"{split[lab]['days']:,}".replace(",", "{,}"))
for k, tg in [("overlay", "Ov"), ("overlay_cost0", "OvZero"), ("mix_spy", "Mix"),
              ("mix_rp", "MixRP"), ("spy", "Spy"), ("ew", "Ew")]:
    num(f"{tg}SharpeTR", tex_f2(S["total_return"][k]["sharpe"]))
for k, tg in [("boot_tr_vs_mix_spy", "BootMixTR"), ("boot_tr_vs_mix_rp", "BootRPTR")]:
    num(f"{tg}Diff", tex_f2(S[k]["diff"])); num(f"{tg}P", f"{S[k]['p']:.3f}")
    num(f"{tg}Lo", tex_f2(S[k]["lo"])); num(f"{tg}Hi", tex_f2(S[k]["hi"]))
for k, kt in [("timing", "Timing"), ("cost", "Cost"), ("book", "Book"), ("total", "Total")]:
    num(f"SplitTR{kt}", f"{abs(100 * S['split_tr_all'][k]):.1f}")
# Size of the accounting error: correct compounding minus the earlier
# weighted sum of log returns, per year.
num("AccOv", tex_pct(252 * float((main["strategy"] - main["strategy_engine"]).mean()), 2))
num("AccMix", tex_pct(252 * float((mixs - (e * spy + (1 - e) * rf)).mean()), 2))
num("OvCostYr", tex_pct(252 * float(main["cost"].mean()), 2))
# After the trough of the three sharp crashes: exposure and SPY a month on.
_em, _sm = [], []
for lab_, tro in [("2011 euro crisis", "2011-10-03"), ("2018 fourth quarter", "2018-12-24"), ("2020 Covid crash", "2020-03-23")]:
    k_ = idx.get_indexer([pd.Timestamp(tro)], method="pad")[0]
    _em.append(float(main["exposure"].iloc[k_ + 21])); _sm.append(float(np.expm1(spy.iloc[k_ + 1:k_ + 22].sum())))
num("SharpExpMonthMin", tex_pct(min(_em), 0)); num("SharpExpMonthMax", tex_pct(max(_em), 0))
num("SharpSpyMonthMin", tex_pct(min(_sm), 0)); num("SharpSpyMonthMax", tex_pct(max(_sm), 0))
_m = (spy - rf).groupby(idx.to_period("M")).sum()
num("SpyAutoCorr", tex_f2(_m.autocorr(1)))
num("CorrPrev", tex_f2(S["exposure_corr"]["prev_month"]))
num("CorrThis", tex_f2(S["exposure_corr"]["this_month"]))
num("CorrSE", tex_f2(1 / np.sqrt(S["exposure_corr"]["months"])))
num("CorrMonths", str(S["exposure_corr"]["months"]))
num("StressedPct", tex_pct(ab["full_ensemble"]["stressed"], 0))
num("CovLen", str(cov["days"])); num("CovExp", tex_pct(cov["exposure_mean"], 0))
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / "numbers.tex").write_text(
    "% Written by revision/report.py. Do not edit by hand.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in NUM.items()))

(ROOT / "output" / "revision").mkdir(parents=True, exist_ok=True)
(ROOT / "output" / "revision" / "summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps(S, indent=1, default=float))
