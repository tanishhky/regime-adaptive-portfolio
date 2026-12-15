"""Turn the revision runs into the paper's tables, figures and numbers.

    python revision/report.py

Reads output/revision/runs/*.csv (written by revision/run.py) and the price
files under data/raw/revision/. Writes paper/tables/*.tex, paper/fig/rev_*.pdf
and output/revision/summary.json. One scoring rule throughout:
  Sharpe   annualized mean over standard deviation of daily log returns in
           excess of the Fama-French risk-free rate (placebo: no deduction,
           because shuffled returns are demeaned)
  drawdown worst peak-to-trough fall in wealth, exp(cumulative log return)
  mixes    e * risky + (1 - e) * risk-free, with e the overlay's own average
           equity exposure over the same days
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


def run(name: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / f"{name}.csv", index_col=0, parse_dates=True)


def rf_on(idx) -> pd.Series:
    return RF_ALL.reindex(idx).fillna(config.RISK_FREE_RATE_ANNUAL / 252)


# ------------------------------------------------------------------ scoring
def sharpe(r: pd.Series, rf: pd.Series | float = 0.0) -> float:
    ex = r - rf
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
    return e * risky + (1 - e) * rf


def boot_sharpe_diff(a: pd.Series, b: pd.Series, rf: pd.Series, seed=7) -> dict:
    """Stationary bootstrap (Politis-Romano) of Sharpe(a) - Sharpe(b), paired days."""
    xa, xb = (a - rf).to_numpy(), (b - rf).to_numpy()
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
ew = LOGRET[SECTOR_TICKERS].reindex(idx).mean(axis=1).fillna(0.0)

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
# Mechanism: the exposure chosen at the close of day t (the column holds the
# exposure that EARNED each day, set at the previous close, so shift it back)
# against that same day's SPY return, which the July engine was paid, and
# against the next day's, which the corrected engine earns.
# Same decisions, July timing: pay the weights chosen at each close the return
# of that same day (no costs, as in the cost-free run it is compared with).
W = main[[c for c in main.columns if c.startswith("w_")]]
W.columns = [c[2:] for c in W.columns]
R = LOGRET.reindex(idx)[W.columns].fillna(0.0)
chosen = W.shift(-1).fillna(W)
gross = (W * R).sum(axis=1) + (1 - W.sum(axis=1)) * rf
sameday = (chosen * R).sum(axis=1) + (1 - chosen.sum(axis=1)) * rf
S["rebuilt_gross"] = score(gross, rf)
S["same_day_pay"] = score(sameday, rf)

H = S["headline"]
E = pct(e, 0)
lines = [
    ("Regime-adaptive overlay (10 bp)", H["overlay"], pct(H["overlay"]["exposure"], 0)),
    ("Regime-adaptive overlay (no trading cost)", H["overlay_cost0"], pct(H["overlay_cost0"]["exposure"], 0)),
    (f"Constant {E} SPY, rest cash", H["mix_spy"], E),
    (f"Constant {E} inverse-volatility sectors, rest cash", H["mix_rp"], E),
    ("SPY", H["spy"], "100\\%"),
    ("Equal-weight sectors", H["ew"], "100\\%"),
]
body = ["\\begin{tabular}{lrrrrr}", "\\toprule",
        "& Sharpe & Mean & Volatility & Worst & Average \\\\",
        "& & log return & & drawdown & exposure \\\\", "\\midrule"]
for label, m, x in lines:
    body.append(f"{label} & {f2(m['sharpe'])} & {pct(m['mean'], 2)} & {pct(m['vol'], 2)} & {pct(m['maxdd'])} & {x} \\\\")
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
            r = run(f"placebo_{eng}_seed{s}")["strategy"]
            pl.setdefault(eng, {})[s] = {"sharpe": sharpe(r), "t": sharpe(r) * np.sqrt(len(r) / 252),
                                        "maxdd": max_dd(r)}
S["placebo"] = pl
body = ["\\begin{tabular}{lrrrr}", "\\toprule",
        "& \\multicolumn{2}{c}{Engine before the fix} & \\multicolumn{2}{c}{Engine after the fix} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Shuffled path & Sharpe & $t$ & Sharpe & $t$ \\\\", "\\midrule"]
for s in SEEDS:
    a, b = pl.get("prefix", {}).get(s), pl.get("fixed", {}).get(s)
    if a and b:
        body.append(f"Seed {s} & {f2(a['sharpe'])} & {f2(a['t'])} & {f2(b['sharpe'])} & {f2(b['t'])} \\\\")
if pl.get("prefix") and pl.get("fixed"):
    ma = np.mean([v["sharpe"] for v in pl["prefix"].values()])
    mb = np.mean([v["sharpe"] for v in pl["fixed"].values()])
    S["placebo_mean"] = {"prefix": float(ma), "fixed": float(mb)}
    body += ["\\midrule", f"Mean & {f2(ma)} & & {f2(mb)} & \\\\"]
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
    m["mix_sharpe"] = sharpe(mix(spy.reindex(d.index).fillna(0), ei, rf_on(d.index)), rf_on(d.index))
    m["stressed"] = float((d["stress"] > 0.5).mean())
    m["rule"] = f"top-{min(2, len(active))}"
    ab[arm] = m
S["ablation"] = ab
body = ["\\begin{tabular}{llrrrrr}", "\\toprule",
        "Detectors & Rule & Sharpe & Worst & Average & Days with & Sharpe of the \\\\",
        "& & & drawdown & exposure & $P(\\text{stress})>0.5$ & matched SPY mix \\\\", "\\midrule"]
for i, (arm, _) in enumerate(ABLATION_CONFIGS):
    m = ab[arm]
    if i in (1, 5):
        body.append("\\midrule")
    body.append(f"{LABEL[arm]} & {m['rule']} & {f2(m['sharpe'])} & {pct(m['maxdd'])} & {pct(m['exposure'], 0)} & {pct(m['stressed'], 0)} & {f2(m['mix_sharpe'])} \\\\")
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
    ewi = lr[held].reindex(ridx).mean(axis=1)
    ca[name] = {
        "window": [str(ridx[0].date()), str(ridx[-1].date()), len(ridx)],
        "overlay": score(dd_["strategy"], rfi, dd_["exposure"], dd_["turnover"]),
        "ew": score(ewi, rfi),
        "mix_ew": score(mix(ewi, ei, rfi), rfi),
        "boot_vs_mix_ew": boot_sharpe_diff(dd_["strategy"], mix(ewi, ei, rfi), rfi),
    }
S["cross_asset"] = ca
NAMES = {"Multi-Asset": "Multi-asset", "International": "International equity",
         "Factor": "US equity factors"}
body = ["\\begin{tabular}{llrrrrr}", "\\toprule",
        "Universe & Window & \\multicolumn{2}{c}{Overlay} & Exposure & \\multicolumn{2}{c}{Sharpe} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}",
        "& & Sharpe & Worst drawdown & & Equal weight & Matched mix \\\\", "\\midrule"]
for name, m in ca.items():
    w0, w1 = m["window"][0][:4], m["window"][1][:4]
    body.append(f"{NAMES.get(name, name)} & {w0} to {w1} & {f2(m['overlay']['sharpe'])} & {pct(m['overlay']['maxdd'])} & {pct(m['overlay']['exposure'], 0)} & {f2(m['ew']['sharpe'])} & {f2(m['mix_ew']['sharpe'])} \\\\")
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
    lagged = ex[ex < 0.5]
    ep[label] = {
        "overlay": float(np.expm1(main["strategy"][win].sum())),
        "mix": float(np.expm1(mixs[win].sum())),
        "spy": float(np.expm1(spy[win].sum())),
        "exposure_mean": float(ex.mean()),
        "days_to_half": int((ex.index.get_loc(lagged.index[0]) + 1) if len(lagged) else -1),
        "days": int(win.sum()),
    }
S["episodes"] = ep
body = ["\\begin{tabular}{lrrrrr}", "\\toprule",
        "Episode (SPY peak to trough) & Overlay & Matched SPY mix & SPY & Average & Days until \\\\",
        "& & & & exposure & exposure $<$ 50\\% \\\\", "\\midrule"]
for label, m in ep.items():
    dth = str(m["days_to_half"]) if m["days_to_half"] > 0 else "never"
    body.append(f"{label} & {pct(m['overlay'])} & {pct(m['mix'])} & {pct(m['spy'])} & {pct(m['exposure_mean'], 0)} & {dth} of {m['days']} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
write_table("episodes", "\n".join(body) + "\n")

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
b2.plot(idx[win], main["exposure"][win], color=GOLD, lw=1.4, label="Equity exposure that earned the day")
b2.plot(idx[win], main["stress"][win], color=INK, lw=0.9, ls="--", label="$P(\\mathrm{stress})$ at that day's close")
b2.set_ylim(-0.02, 1.02)
b2.legend(frameon=False, loc="lower left")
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
num("AbMinSharpe", tex_f2(min(v["sharpe"] for v in ab.values())))
num("AbMaxSharpe", tex_f2(max(v["sharpe"] for v in ab.values())))
for name, m in ca.items():
    tag = {"Multi-Asset": "Multi", "International": "Intl", "Factor": "Factor"}[name]
    num(f"{tag}Sharpe", tex_f2(m["overlay"]["sharpe"]))
    num(f"{tag}DD", tex_pct(m["overlay"]["maxdd"]))
    num(f"{tag}EwSharpe", tex_f2(m["ew"]["sharpe"]))
    num(f"{tag}MixSharpe", tex_f2(m["mix_ew"]["sharpe"]))
    num(f"{tag}BootP", f"{m['boot_vs_mix_ew']['p']:.3f}")
    num(f"{tag}Start", m["window"][0][:4])
EPTAG = {"2011 euro crisis": "Eu", "2015 to 2016 oil and China": "Oil",
         "2018 fourth quarter": "Q", "2020 Covid crash": "Cov", "2022 rate hikes": "Hike"}
for lab, m in ep.items():
    tg = EPTAG[lab]
    num(f"Ep{tg}Ov", tex_pct(m["overlay"])); num(f"Ep{tg}Mix", tex_pct(m["mix"]))
    num(f"Ep{tg}Spy", tex_pct(m["spy"])); num(f"Ep{tg}Days", str(m["days_to_half"]))
num("EpBeatMix", str(sum(m["overlay"] > m["mix"] for m in ep.values())))
num("EpN", str(len(ep)))
cov = ep["2020 Covid crash"]
num("CovOv", tex_pct(cov["overlay"])); num("CovMix", tex_pct(cov["mix"]))
num("CovSpy", tex_pct(cov["spy"])); num("CovDays", str(cov["days_to_half"]))
num("CovLen", str(cov["days"])); num("CovExp", tex_pct(cov["exposure_mean"], 0))
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / "numbers.tex").write_text(
    "% Written by revision/report.py. Do not edit by hand.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in NUM.items()))

(ROOT / "output" / "revision").mkdir(parents=True, exist_ok=True)
(ROOT / "output" / "revision" / "summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps(S, indent=1, default=float))
