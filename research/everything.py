"""Try everything: the pre-registered strategy grid in research/everything_plan.md.

    python research/everything.py                 # every universe, real data
    python research/everything.py --placebo       # the sectors grid on time-shuffled data
    python research/everything.py --only sectors  # one universe

Writes output/everything/: variants.csv (one row per variant and window), cells.csv
(one row per universe and family: search-adjusted tests and holdout), summary.json.
Data: research/everything_data.py (CRSP stays local).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize, nnls
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, norm, rankdata, skew
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

REV = ROOT / "data" / "raw" / "revision"
EVR = ROOT / "data" / "raw" / "everything"
OUT = ROOT / "output" / "everything"
T0 = pd.Timestamp
MAIN = (T0("2009-01-05"), T0("2025-12-31"))
IS = (T0("2009-01-05"), T0("2017-12-31"))
OOS = (T0("2018-01-01"), T0("2025-12-31"))
PRE = (T0("2001-01-02"), T0("2008-12-31"))
COST, BORROW = 10 / 1e4, 25 / 1e4
RISK_EST = [(k, L) for k in ("sample", "lw") for L in (63, 126, 252, 500)] + [("ewma21", 500), ("ewma63", 500)]
STOCK_EST = [("lw", 126), ("lw", 252), ("ewma63", 500)]
XS_SIGS = {"mom252_21": (252, 21), "mom126_21": (126, 21), "mom63_21": (63, 21), "mom21": (21, 0),
           "mom5": (5, 0), "lowvol63": (63, None), "lowbeta252": (252, None)}
NEUTRAL = {"C", "D"}


# =================================================================== universe
class Universe:
    """Daily simple returns (NaN where an asset has no price) plus what decisions may read."""

    def __init__(self, name, R: pd.DataFrame, spy: pd.Series, rf: pd.Series, sim: tuple,
                 member: pd.DataFrame | None = None, cap: pd.DataFrame | None = None,
                 sic: pd.DataFrame | None = None, slices: dict | None = None):
        self.name, self.dates, self.cols = name, R.index, list(R.columns)
        self.A = R.to_numpy(float)
        self.N = self.A.shape[1]
        self.spy = spy.reindex(R.index).fillna(0.0).to_numpy(float)
        self.rf = rf.reindex(R.index).fillna(config.RISK_FREE_RATE_ANNUAL / 252).to_numpy(float)
        self.member = None if member is None else member.reindex(R.index).fillna(False).to_numpy(bool)
        self.cap = None if cap is None else cap.reindex(R.index).to_numpy(float)
        self.sic = None if sic is None else sic.reindex(R.index).to_numpy(float)
        # assets plus SPY as the last column, for simulation (missing returns earn zero)
        self.Z = np.nan_to_num(np.hstack([self.A, self.spy[:, None]]))
        self.SPY = self.N
        self.s = int(np.searchsorted(self.dates, sim[0]))
        self.e = int(np.searchsorted(self.dates, sim[1], side="right")) - 1
        self.slices = slices or {}
        avail = ~np.isnan(self.A)
        if self.member is not None:
            avail &= self.member
        cnt = avail.sum(1)
        self.ew = np.where(cnt > 0, np.nansum(np.where(avail, self.A, 0.0), 1) / np.maximum(cnt, 1), 0.0)
        self.avail = avail
        idx = pd.Series(self.dates, index=self.dates)
        self.weekly = np.searchsorted(self.dates, idx.groupby(self.dates.to_period("W-FRI")).max().to_numpy())
        self.monthly = np.searchsorted(self.dates, idx.groupby(self.dates.to_period("M")).max().to_numpy())

    def eligible(self, p: int, L: int) -> np.ndarray:
        """Assets with a full L-day window ending at p (and members at p)."""
        if p - L + 1 < 0:
            return np.array([], dtype=int)
        ok = ~np.isnan(self.A[p - L + 1:p + 1]).any(axis=0)
        if self.member is not None:
            ok &= self.member[p]
        return np.flatnonzero(ok)

    def window(self, p: int, L: int, ids: np.ndarray) -> np.ndarray:
        X = self.A[p - L + 1:p + 1][:, ids]
        assert X.shape[0] == L and p < len(self.dates)
        return X

    def decisions(self, freq: str) -> np.ndarray:
        """Decision positions from the close before the window to the day before its end."""
        if freq == "D":
            d = np.arange(self.s - 1, self.e)
        else:
            base = self.weekly if freq == "W" else self.monthly
            d = base[(base >= self.s - 1) & (base < self.e)]
            d = np.union1d([self.s - 1], d)
        return d.astype(int)


def _rf_series() -> pd.Series:
    ff = pd.read_csv(REV / "ff5_daily.csv", index_col=0, parse_dates=True)
    return ff["RF"]


def load(name: str, placebo_seed: int | None = None) -> Universe:
    rf = _rf_series()
    if name in ("sectors", "sectors_pre"):
        f = REV / "sectors_total_return.csv" if name == "sectors" else EVR / "sectors_tr_long.csv"
        px = pd.read_csv(f, index_col=0, parse_dates=True)
        assets = [c for c in px.columns if c.startswith("XL")]
        R, spy = px[assets].pct_change(fill_method=None), px["SPY"].pct_change(fill_method=None)
        sim = MAIN if name == "sectors" else PRE
        member = cap = sic = None
    elif name in ("multi_asset", "international", "factor"):
        px = pd.read_csv(EVR / "universes_tr.csv", index_col=0, parse_dates=True)
        assets = {"multi_asset": ["DBC", "EEM", "EFA", "GLD", "IEF", "SPY", "TLT", "VNQ"],
                  "international": ["EEM", "EFA", "EWG", "EWJ", "EWU", "EWY", "EWZ", "FXI"],
                  "factor": ["MTUM", "QUAL", "SIZE", "USMV", "VLUE"]}[name]
        R, spy = px[assets].pct_change(fill_method=None), px["SPY"].pct_change(fill_method=None)
        sim, member, cap, sic = MAIN, None, None, None
    elif name == "stocks":
        d = pd.read_csv(EVR / "sp500_daily.csv.gz", parse_dates=["date"])
        R = d.pivot_table(index="date", columns="permno", values="ret", aggfunc="last")
        cap = d.pivot_table(index="date", columns="permno", values="cap", aggfunc="last").reindex_like(R)
        sic = d.pivot_table(index="date", columns="permno", values="sic", aggfunc="last").reindex_like(R)
        mem = pd.read_csv(EVR / "sp500_members.csv", parse_dates=["start", "end"])
        member = pd.DataFrame(False, index=R.index, columns=R.columns)
        for permno, st, en in mem.itertuples(index=False):
            if permno in member.columns:
                member.loc[(member.index >= st) & (member.index <= en), permno] = True
        R = R.loc["1999-01-04":]
        member, cap, sic = member.loc[R.index], cap.loc[R.index], sic.loc[R.index]
        etf = pd.read_csv(EVR / "sectors_tr_long.csv", index_col=0, parse_dates=True)
        spy = etf["SPY"].pct_change(fill_method=None)
        sim = (PRE[0], MAIN[1])
    else:
        raise ValueError(name)
    R = R.loc[: MAIN[1]]
    slices = {"full": MAIN, "is": IS, "oos": OOS}
    if name == "sectors_pre":
        slices = {"pre": PRE}
    if name == "stocks":
        slices["pre"] = PRE
    if placebo_seed is not None:
        rng = np.random.default_rng(placebo_seed)
        perm = rng.permutation(len(R))
        R = pd.DataFrame(R.to_numpy()[perm], index=R.index, columns=R.columns)
        spy = pd.Series(spy.reindex(R.index).to_numpy()[perm], index=R.index)
    return Universe(name, R, spy, rf, sim, member, cap, sic, slices)


# ============================================================ risk weights
def cov_of(X: np.ndarray, kind: str) -> np.ndarray:
    if kind == "sample":
        return np.atleast_2d(np.cov(X, rowvar=False))
    if kind == "lw":
        return LedoitWolf().fit(X).covariance_
    hl = int(kind[4:])
    w = 0.5 ** (np.arange(len(X))[::-1] / hl)
    w /= w.sum()
    D = X - w @ X
    return (D * w[:, None]).T @ D


def w_iv(S):
    w = 1 / np.sqrt(np.diag(S))
    return w / w.sum()


def w_erc(S):
    n = len(S)
    Ss = S * 1e4
    b = np.full(n, 1 / n)
    y0 = w_iv(S)
    r = minimize(lambda y: 0.5 * y @ Ss @ y - b @ np.log(y), y0, jac=lambda y: Ss @ y - b / y,
                 method="L-BFGS-B", bounds=[(1e-10, None)] * n)
    return r.x / r.x.sum()


def _slsqp(f, g, x0, bounds, cons):
    r = minimize(f, x0, jac=g, bounds=bounds, constraints=cons, method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-12})
    return r.x


def _nnls_qp(S, a):
    """min y'Sy subject to a'y = 1, y >= 0, as non-negative least squares with a heavy
    penalty row for the equality (exact to about 1e-8 for these scales)."""
    n = len(S)
    Ss = S * 1e4
    Lc = np.linalg.cholesky(Ss + 1e-10 * np.trace(Ss) / n * np.eye(n))
    M = 1e4
    A = np.vstack([Lc.T, M * a[None, :]])
    b = np.concatenate([np.zeros(n), [M]])
    y, _ = nnls(A, b, maxiter=50 * n)
    return y


def w_mv(S, G=None):
    n = len(S)
    Ss = S * 1e4
    if G is None:
        x = _nnls_qp(S, np.ones(n))
        x = x / x.sum()
    else:
        f = lambda z: (z[:n] - z[n:]) @ Ss @ (z[:n] - z[n:])
        g = lambda z: np.concatenate([2 * Ss @ (z[:n] - z[n:]), -2 * Ss @ (z[:n] - z[n:])])
        z = _slsqp(f, g, np.concatenate([np.full(n, 1 / n), np.zeros(n)]), [(0, 1)] * (2 * n),
                   [{"type": "eq", "fun": lambda z: (z[:n] - z[n:]).sum() - 1},
                    {"type": "ineq", "fun": lambda z: G - z.sum()}])
        x = z[:n] - z[n:]
    x[np.abs(x) < 1e-7] = 0.0
    return x


def w_mdp(S):
    y = _nnls_qp(S, np.sqrt(np.diag(S * 1e4)))
    y[y < 1e-9 * y.max()] = 0.0
    return y / y.sum()


def w_hrp(S):
    n = len(S)
    if n == 1:
        return np.ones(1)
    sd = np.sqrt(np.diag(S))
    C = np.clip(S / np.outer(sd, sd), -1, 1)
    D = np.sqrt(np.clip(0.5 * (1 - C), 0, None))
    np.fill_diagonal(D, 0)
    order = list(leaves_list(linkage(squareform(D, checks=False), "single")))
    w = np.ones(n)

    def cvar(idx):
        s = S[np.ix_(idx, idx)]
        v = 1 / np.diag(s)
        v /= v.sum()
        return v @ s @ v

    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) < 2:
                continue
            a, b = c[: len(c) // 2], c[len(c) // 2:]
            va, vb = cvar(a), cvar(b)
            w[a] *= 1 - va / (va + vb)
            w[b] *= va / (va + vb)
            nxt += [a, b]
        clusters = nxt
    return w / w.sum()


def w_semi(X, G=None):
    T, n = X.shape
    Xs = X * 100
    if G is None:
        f = lambda w: np.mean(np.minimum(Xs @ w, 0) ** 2)
        g = lambda w: 2 / T * Xs.T @ np.minimum(Xs @ w, 0)
        x = _slsqp(f, g, np.full(n, 1 / n), [(0, 1)] * n, [{"type": "eq", "fun": lambda w: w.sum() - 1}])
    else:
        f = lambda z: np.mean(np.minimum(Xs @ (z[:n] - z[n:]), 0) ** 2)

        def g(z):
            gx = 2 / T * Xs.T @ np.minimum(Xs @ (z[:n] - z[n:]), 0)
            return np.concatenate([gx, -gx])
        z = _slsqp(f, g, np.concatenate([np.full(n, 1 / n), np.zeros(n)]), [(0, 1)] * (2 * n),
                   [{"type": "eq", "fun": lambda z: (z[:n] - z[n:]).sum() - 1},
                    {"type": "ineq", "fun": lambda z: G - z.sum()}])
        x = z[:n] - z[n:]
    x[np.abs(x) < 1e-7] = 0.0
    return x


def w_cvar(X, beta=0.95):
    """Rockafellar-Uryasev: min a + mean((-Xw - a)+) / (1 - beta), long only."""
    T, n = X.shape
    c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1 / ((1 - beta) * T))])
    A_ub = np.hstack([-X, -np.ones((T, 1)), -np.eye(T)])
    A_eq = np.concatenate([np.ones(n), [0.0], np.zeros(T)])[None, :]
    bounds = [(0, 1)] * n + [(None, None)] + [(0, None)] * T
    r = linprog(c, A_ub=A_ub, b_ub=np.zeros(T), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    x = r.x[:n] if r.status == 0 else np.full(n, 1 / n)
    x[x < 1e-7] = 0.0
    return x / x.sum()


def risk_ids(U: Universe, p: int, L: int) -> np.ndarray:
    ids = U.eligible(p, L)
    if U.cap is not None and len(ids) > 100:
        c = np.nan_to_num(U.cap[p, ids], nan=-1)
        ids = np.sort(ids[np.argsort(-c)[:100]])
    return ids


def risk_weights_at(U: Universe, p: int, stock: bool) -> dict:
    """Every A and B weight vector decided at the close of p (data up to p only)."""
    out = {}
    est = STOCK_EST if stock else RISK_EST
    for kind, L in est:
        ids = risk_ids(U, p, L)
        if len(ids) == 0:
            continue
        X = U.window(p, L, ids)
        S = cov_of(X, kind)
        tag = f"{kind}{L}" if kind in ("sample", "lw") else kind
        methods = {"iv": w_iv, "erc": w_erc, "mv": w_mv, "mdp": w_mdp, "hrp": w_hrp}
        for m, fn in methods.items():
            out[("A", m, tag)] = (ids, fn(S))
        for G in ((1.3, 2.0) if stock else (1.3, 1.6, 2.0)):
            out[("B", f"mv_ls|G{G}", tag)] = (ids, w_mv(S, G))
    if not stock:
        for L in (63, 126, 252, 500):
            ids = risk_ids(U, p, L)
            if len(ids) == 0:
                continue
            X = U.window(p, L, ids)
            out[("A", "semi", f"L{L}")] = (ids, w_semi(X))
            out[("A", "cvar", f"L{L}")] = (ids, w_cvar(X))
            for G in (1.3, 1.6, 2.0):
                out[("B", f"semi_ls|G{G}", f"L{L}")] = (ids, w_semi(X, G))
    ids = risk_ids(U, p, 63)
    out[("A", "ew", "-")] = (ids, np.full(len(ids), 1 / max(len(ids), 1)))
    return out


# ============================================================ pairs
def _adf_t(logP, I, J):
    """Engle-Granger: ADF t-statistic (one lag, no constant) on the OLS residual of i on j."""
    y, x = logP[:, I], logP[:, J]
    xm, ym = x.mean(0), y.mean(0)
    c = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    e = y - ym - c * (x - xm)
    de = np.diff(e, axis=0)
    dy, z1, z2 = de[1:], e[1:-1], de[:-1]
    a11, a12, a22 = (z1 * z1).sum(0), (z1 * z2).sum(0), (z2 * z2).sum(0)
    b1, b2 = (z1 * dy).sum(0), (z2 * dy).sum(0)
    det = a11 * a22 - a12 ** 2
    g = (a22 * b1 - a12 * b2) / det
    ph = (a11 * b2 - a12 * b1) / det
    res = dy - g * z1 - ph * z2
    s2 = (res ** 2).sum(0) / (len(dy) - 2)
    return g / np.sqrt(s2 * a22 / det)


def pair_stats(U: Universe, p: int, F: int, stock: bool) -> dict | None:
    """Pair statistics at the close of p over the F-day formation window (data up to p only)."""
    ids = U.eligible(p, F)
    n = len(ids)
    if n < 2:
        return None
    X = U.window(p, F, ids)
    Pn = np.cumprod(1 + X, axis=0)
    C = np.corrcoef(X, rowvar=False)
    sq = (Pn ** 2).sum(0)
    Dm = sq[:, None] + sq[None, :] - 2 * Pn.T @ Pn
    iu, ju = np.triu_indices(n, 1)
    order = {}
    if not stock:
        I, J = iu, ju
        corr, dist = C[I, J], Dm[I, J]
        order["corr"] = np.argsort(-corr, kind="stable")
        order["dist"] = np.argsort(dist, kind="stable")
        order["coint"] = np.argsort(_adf_t(np.log(Pn), I, J), kind="stable")
    else:
        top = 100
        cu, du = C[iu, ju], Dm[iu, ju]
        cand = {"corr": np.argpartition(-cu, top)[:top], "dist": np.argpartition(du, top)[:top]}
        s2 = np.floor(np.nan_to_num(U.sic[p, ids]) / 100)
        same = np.flatnonzero((s2[iu] == s2[ju]) & (s2[iu] > 0))
        cand["corrsic"] = same[np.argsort(-cu[same])[:top]]
        allc = np.unique(np.concatenate(list(cand.values())))
        I, J = iu[allc], ju[allc]
        corr = C[I, J]
        pos = {k: v for v, k in enumerate(allc)}
        order["corr"] = np.array([pos[k] for k in cand["corr"][np.argsort(-cu[cand["corr"]])]])
        order["dist"] = np.array([pos[k] for k in cand["dist"][np.argsort(du[cand["dist"]])]])
        order["corrsic"] = np.array([pos[k] for k in cand["corrsic"]], dtype=int)
    var = X.var(0, ddof=1)
    covij = ((X[:, I] - X[:, I].mean(0)) * (X[:, J] - X[:, J].mean(0))).sum(0) / (F - 1)
    out = {"ids": ids, "I": I, "J": J, "corr": corr, "order": order}
    for hedge, b in (("beta", covij / var[J]), ("one", np.ones(len(I)))):
        s = X[:, I] - X[:, J] * b
        sd = s.std(0, ddof=1)
        S = np.cumsum(s, 0)
        out[hedge] = {"b": b,
                      "lvl": (S[-1] - S.mean(0)) / S.std(0, ddof=1),
                      "r5": s[-5:].sum(0) / (sd * np.sqrt(5)),
                      "r20": s[-20:].sum(0) / (sd * np.sqrt(20))}
    return out


def assemble_pairs(st: dict | None, N: int, sel, K, sig, direction, rule, hedge, wt) -> np.ndarray:
    w = np.zeros(N)
    if st is None or sel not in st["order"]:
        return w
    o = st["order"][sel]
    o = o if K == "all" else o[:K]
    if len(o) == 0:
        return w
    z = st[hedge][sig][o]
    b = st[hedge]["b"][o]
    x = -z if direction == "rev" else z
    if rule == "cont":
        a = np.clip(x, -2, 2)
    else:
        a = np.sign(x) * (np.abs(x) > (1 if rule == "t1" else 2))
    if wt == "corr":
        a = a * st["corr"][o]
    np.add.at(w, st["ids"][st["I"][o]], a)
    np.add.at(w, st["ids"][st["J"][o]], -a * b)
    g = np.abs(w).sum()
    return w / g if g > 0 else w


_GATEV_CACHE: dict = {}


def gatev_weights(U: Universe, p: int, K: int, a0: int, F: int = 252, H: int = 126) -> np.ndarray:
    """Gatev, Goetzmann and Rouwenhorst: weights held after the close of p (data up to p only)."""
    w = np.zeros(U.N)
    if p < a0:
        return w
    start = a0 + H * ((p - a0) // H)
    key = (U.name, id(U.A), start, K)
    if key not in _GATEV_CACHE:
        ids = U.eligible(start, F)
        if len(ids) < 2:
            _GATEV_CACHE[key] = None
        else:
            X = U.window(start, F, ids)
            Pn = np.cumprod(1 + X, axis=0)
            sq = (Pn ** 2).sum(0)
            Dm = sq[:, None] + sq[None, :] - 2 * Pn.T @ Pn
            iu, ju = np.triu_indices(len(ids), 1)
            d = Dm[iu, ju]
            o = np.argsort(d, kind="stable")[:K]
            I, J = ids[iu[o]], ids[ju[o]]
            sig = (Pn[:, iu[o]] - Pn[:, ju[o]]).std(0, ddof=1)
            _GATEV_CACHE[key] = (I, J, sig)
    sel = _GATEV_CACHE[key]
    if sel is None or p == start:
        return w
    I, J, sig = sel
    Y = np.nan_to_num(U.A[start + 1:p + 1])
    P = np.cumprod(1 + Y, axis=0)
    D = P[:, I] - P[:, J]
    for k in range(len(I)):
        state = 0
        for v in D[:, k]:
            if state == 0 and abs(v) > 2 * sig[k]:
                state = 1 if v > 0 else -1
            elif state != 0 and v * state <= 0:
                state = 0
        if state:
            w[I[k]] -= state * 0.5 / K
            w[J[k]] += state * 0.5 / K
    return w


# ============================================================ cross-section, timing, overlay
def xsec_weights(U: Universe, p: int, sig: str, direction: str, n) -> np.ndarray:
    w = np.zeros(U.N)
    L, b = XS_SIGS[sig]
    ids = U.eligible(p, L)
    m = len(ids)
    if m < 2:
        return w
    X = U.window(p, L, ids)
    if sig.startswith("mom"):
        score = np.prod(1 + X[: L - b], axis=0) - 1
    elif sig == "lowvol63":
        score = -X.std(0)
    else:
        s = U.spy[p - L + 1:p + 1]
        score = -(((X - X.mean(0)) * (s - s.mean())[:, None]).sum(0) / ((s - s.mean()) ** 2).sum())
    if direction == "-":
        score = -score
    if n == "rank":
        r = rankdata(score) - (m + 1) / 2
        w[ids] = r / np.abs(r).sum()
    else:
        k = min(n, m // 2)
        o = np.argsort(score, kind="stable")
        w[ids[o[-k:]]] = 0.5 / k
        w[ids[o[:k]]] = -0.5 / k
    return w


def _ew_now(U: Universe, p: int) -> np.ndarray:
    ids = np.flatnonzero(U.avail[p])
    w = np.zeros(U.N + 1)
    if len(ids):
        w[ids] = 1 / len(ids)
    return w


def timing_weights(U: Universe, p: int, base: str, kind: str, prm: tuple) -> np.ndarray:
    """Weights over assets plus SPY (last column), decided at the close of p."""
    r = U.spy if base == "spy" else U.ew
    if kind == "trend":
        (L,) = prm
        if p < L:
            e = 0.0
        else:
            lvl = np.cumprod(1 + r[p - L + 1:p + 1])
            e = 1.0 if lvl[-1] > lvl.mean() else 0.0
    else:
        tgt, L, cap = prm
        sd = r[p - L + 1:p + 1].std(ddof=1) * np.sqrt(252) if p >= L else np.inf
        e = float(min(cap, tgt / sd)) if sd > 0 else 0.0
    if base == "spy":
        w = np.zeros(U.N + 1)
        w[U.SPY] = e
        return w
    return e * _ew_now(U, p)


def load_overlay(U: Universe, shuffle_perm=None) -> dict:
    d = pd.read_csv(ROOT / "output" / "revision" / "runs" / "main.csv", index_col=0, parse_dates=True)
    W = d[[f"w_{c}" for c in U.cols]].reindex(U.dates).to_numpy(float)
    st = d["stress"].reindex(U.dates).to_numpy(float)
    return {"W": np.nan_to_num(W), "stress": np.nan_to_num(st, nan=1.0)}


def overlay_weights(U: Universe, p: int, ov: dict, ekind: str, base: str, q: float, mv_at) -> np.ndarray:
    """The overlay's decision at the close of p is the weight row it holds on p + 1."""
    nxt = ov["W"][min(p + 1, len(U.dates) - 1)]
    e1 = nxt.sum()
    e = {"ov": e1, "inv": 1 - ov["stress"][p], "floor": max(e1, 0.5)}[ekind]
    e = float(np.clip(e, 0, 1))
    if q:
        e = round(e / q) * q
    w = np.zeros(U.N + 1)
    if base == "own":
        w[: U.N] = nxt / e1 if e1 > 1e-9 else _ew_now(U, p)[: U.N]
    elif base == "spy":
        w[U.SPY] = 1.0
    elif base == "ew":
        w = _ew_now(U, p)
    else:
        w[: U.N] = mv_at(p)
    return e * w


# =================================================================== simulation
def simulate(U: Universe, dec: np.ndarray, Wt: np.ndarray) -> tuple:
    """Daily log returns from s to e. Wt[k] (over assets plus SPY) is decided at the close of
    dec[k] and held from dec[k] + 1; holdings drift between decisions."""
    T = len(U.dates)
    kmap = np.full(T, -1)
    kmap[dec] = np.arange(len(dec))
    k0 = np.searchsorted(dec, U.s - 1, side="right") - 1
    h = Wt[k0].copy() if k0 >= 0 else np.zeros(Wt.shape[1])
    n = U.e - U.s + 1
    r, cost, net, gross = np.empty(n), np.zeros(n), np.empty(n), np.empty(n)
    Z, rf = U.Z, U.rf
    for t in range(U.s, U.e + 1):
        R = Z[t]
        nt = h.sum()
        sh = -h[h < 0].sum()
        Rp = h @ R + (1 - nt) * rf[t] - sh * BORROW / 252
        h = h * (1 + R) / (1 + Rp)
        c = 0.0
        k = kmap[t]
        if k >= 0 and t < U.e:
            new = Wt[k]
            c = COST * np.abs(new - h).sum()
            h = new.copy()
        i = t - U.s
        r[i], cost[i], net[i], gross[i] = np.log1p(Rp - c), c, h.sum(), np.abs(h).sum()
    return r, cost, net, gross


def build_and_sim(U: Universe, freq: str, fn) -> tuple:
    dec = U.decisions(freq)
    Wt = np.zeros((len(dec), U.N + 1))
    for k, p in enumerate(dec):
        w = fn(p)
        Wt[k, : len(w)] = w
    return simulate(U, dec, Wt)


# =================================================================== scoring
def _mask(U: Universe, win: tuple) -> np.ndarray:
    d = U.dates[U.s:U.e + 1]
    return np.asarray((d >= win[0]) & (d <= win[1]))


def metrics(r, rf, spy) -> dict:
    x = np.expm1(r) - rf
    sd = x.std(ddof=1)
    wealth = np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    sx = np.expm1(spy)
    return {"sharpe": float(x.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
            "mean": float(252 * r.mean()), "vol": float(np.std(r, ddof=1) * np.sqrt(252)),
            "maxdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            "beta": float(np.cov(np.expm1(r), sx)[0, 1] / sx.var(ddof=1))}


def _blocks(T, block, rng):
    L = rng.geometric(1 / block, size=4 * T // block + 50)
    L = L[: np.searchsorted(np.cumsum(L), T) + 1]
    L[-1] -= L.sum() - T
    return rng.integers(T, size=len(L)), L


def spa_rc(X: np.ndarray, b: np.ndarray | None, reps=2000, block=21, seed=11) -> dict:
    """Hansen's SPA (consistent) and White's Reality Check on annualized Sharpe differences.
    X: T x K daily excess simple returns; b: benchmark excess returns, or None for zero."""
    T, K = X.shape
    Y = X if b is None else np.hstack([X, b[:, None]])
    Y2 = np.vstack([Y, Y])
    C1 = np.vstack([np.zeros(Y.shape[1]), np.cumsum(Y2, 0)])
    C2 = np.vstack([np.zeros(Y.shape[1]), np.cumsum(Y2 ** 2, 0)])

    def sr(m1, m2):
        sd = np.sqrt(np.maximum(m2 - m1 ** 2, 1e-30) * T / (T - 1))
        return m1 / sd * np.sqrt(252)

    def diff(m1, m2):
        s = sr(m1, m2)
        return s[:K] - (0 if b is None else s[K])

    d = diff(Y.mean(0), (Y ** 2).mean(0))
    rng = np.random.default_rng(seed)
    D = np.empty((reps, K))
    for i in range(reps):
        st, L = _blocks(T, block, rng)
        D[i] = diff((C1[st + L] - C1[st]).sum(0) / T, (C2[st + L] - C2[st]).sum(0) / T)
    p_rc = float(np.mean((D - d).max(1) >= d.max()))
    om = D.std(0, ddof=1)
    om[om <= 0] = np.inf
    t = d / om
    mu = np.where(t <= -np.sqrt(2 * np.log(np.log(T))), d, 0.0)
    stat = max(t.max(), 0.0)
    p_spa = float(np.mean(np.maximum(((D - d + mu) / om).max(1), 0) >= stat)) if stat > 0 else 1.0
    lo, hi = np.percentile(D[:, int(np.argmax(d))], [2.5, 97.5]) if K == 1 else (np.nan, np.nan)
    return {"best": int(np.argmax(d)), "d_best": float(d.max()), "p_rc": p_rc, "p_spa": p_spa,
            "lo": float(lo), "hi": float(hi)}


def deflated_sharpe(x_best: np.ndarray, srs_daily: np.ndarray) -> float:
    """Bailey and Lopez de Prado (2014): P(true Sharpe > 0) after N trials."""
    N, T = len(srs_daily), len(x_best)
    sr = x_best.mean() / x_best.std(ddof=1)
    V = srs_daily.var(ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(V) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    den = np.sqrt(1 - skew(x_best) * sr + (kurtosis(x_best, fisher=False) - 1) / 4 * sr ** 2)
    return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / den))


# =================================================================== the grid
def variants(U: Universe, families: str, stock: bool, placebo: bool):
    """Yield (family, name, freq, weight function)."""
    N = U.N
    if "A" in families or "B" in families or "F" in families:
        cache = {}
        dec = np.union1d(U.decisions("W"), U.decisions("M"))
        t = time.time()
        for p in dec:
            cache[int(p)] = risk_weights_at(U, int(p), stock)
        print(f"  risk weights: {len(dec)} dates, {time.time() - t:.0f}s", flush=True)

        def risk_fn(key):
            def f(p):
                w = np.zeros(N)
                if key in cache[p]:
                    ids, x = cache[p][key]
                    w[ids] = x
                return w
            return f
        keys = sorted({k for v in cache.values() for k in v})
        for fam, m, tag in keys:
            if fam in families:
                for freq in ("W", "M"):
                    yield fam, f"{fam}|{m}|{tag}|{freq}", freq, risk_fn((fam, m, tag))
    if "C" in families:
        Fs = (252,) if stock else (126, 252, 500)
        Ks = (5, 20, 50, 100) if stock else (1, 3, 5, 10, "all")
        sels = ("corr", "dist", "corrsic") if stock else ("corr", "dist", "coint")
        wts = ("eq",) if stock else ("eq", "corr")
        dec = U.decisions("W")
        t = time.time()
        stats = {F: {int(p): pair_stats(U, int(p), F, stock) for p in dec} for F in Fs}
        print(f"  pair stats: {len(dec)} dates, {time.time() - t:.0f}s", flush=True)
        for sel, F, K, sig, dr, rule, hedge, wt in product(sels, Fs, Ks, ("lvl", "r5", "r20"), ("rev", "mom"),
                                                          ("cont", "t1", "t2"), ("beta", "one"), wts):
            if stock and rule == "t1":
                continue
            yield ("C", f"C|{sel}|F{F}|K{K}|{sig}|{dr}|{rule}|{hedge}|{wt}", "W",
                   (lambda st, a: (lambda p: assemble_pairs(st[p], N, *a)))(stats[F], (sel, K, sig, dr, rule, hedge, wt)))
        a0 = U.s - 1
        for K in ((5, 20) if stock else (1, 3, 5)):
            yield "C", f"C|gatev|F252|K{K}", "D", (lambda K: (lambda p: gatev_weights(U, p, K, a0)))(K)
    if "D" in families:
        for sig, dr, n, freq in product(XS_SIGS, ("+", "-"), ((50, "rank") if stock else (1, 3, "rank")), ("W", "M")):
            yield "D", f"D|{sig}|{dr}|n{n}|{freq}", freq, (lambda a: (lambda p: xsec_weights(U, p, *a)))((sig, dr, n))
    if "E" in families:
        bases = ("ew",) if (stock or U.name not in ("sectors", "sectors_pre")) else ("spy", "ew")
        specs = [("trend", (L,)) for L in (50, 100, 200)] + \
                [("vt", (tg, L, cap)) for tg in (0.10, 0.15) for L in (21, 63) for cap in (1.0, 1.5)]
        for base, (kind, prm), freq in product(bases, specs, ("D", "W")):
            tag = f"trend{prm[0]}" if kind == "trend" else f"vt{prm[0]}_{prm[1]}_cap{prm[2]}"
            yield "E", f"E|{base}|{tag}|{freq}", freq, (lambda a: (lambda p: timing_weights(U, p, *a)))((base, kind, prm))
    if "F" in families and U.name == "sectors" and not placebo:
        ov = load_overlay(U)
        wk = U.decisions("W")

        def mv_at(p):
            q = int(wk[np.searchsorted(wk, p, side="right") - 1])
            w = np.zeros(N)
            if ("A", "mv", "lw252") in cache[q]:
                ids, x = cache[q][("A", "mv", "lw252")]
                w[ids] = x
            return w
        for ek, base, freq, q in product(("ov", "inv", "floor"), ("own", "spy", "ew", "mv"), ("D", "W"), (0.0, 0.25)):
            yield ("F", f"F|{ek}|{base}|{freq}|q{q}", freq,
                   (lambda a: (lambda p: overlay_weights(U, p, ov, *a, mv_at)))((ek, base, q)))


def _sr(X: np.ndarray) -> np.ndarray:
    """Annualized Sharpe per column; a book that never trades (zero variance) scores 0."""
    X = np.atleast_2d(X.T).T
    sd = X.std(0, ddof=1)
    ok = sd > 1e-12
    return np.where(ok, X.mean(0) / np.where(ok, sd, 1.0), 0.0) * np.sqrt(252)


def run_universe(U: Universe, families: str, stock: bool, placebo: bool, want=()) -> tuple[list, list, dict]:
    rows, cells, keep = [], [], {"pre_tests": {}}
    sl = {k: _mask(U, w) for k, w in U.slices.items()}
    rf, spy = U.rf[U.s:U.e + 1], np.log1p(U.spy[U.s:U.e + 1])
    test_win = "pre" if U.name == "sectors_pre" else "full"
    by_fam: dict = {}
    t = time.time()
    for fam, name, freq, fn in variants(U, families, stock, placebo):
        r, cost, net, gross = build_and_sim(U, freq, fn)
        row = {"universe": U.name, "family": fam, "variant": name,
               "cost_yr": float(cost.sum() / (len(r) / 252)), "net": float(net.mean()), "gross": float(gross.mean())}
        for k, m in sl.items():
            for mk, v in metrics(r[m], rf[m], spy[m]).items():
                row[f"{k}_{mk}"] = v
        rows.append(row)
        by_fam.setdefault(fam, []).append((name, r))
        if name in want:
            m = sl["pre"]
            x, bx_ = np.expm1(r[m]) - rf[m], np.expm1(spy[m]) - rf[m]
            hp = spa_rc(x[:, None], None if fam in NEUTRAL else bx_, reps=5000)
            keep["pre_tests"][name] = {"pre_sharpe": float(_sr(x)[0]),
                                       "pre_bench": 0.0 if fam in NEUTRAL else float(bx_.mean() / bx_.std(ddof=1) * np.sqrt(252)),
                                       "pre_diff": hp["d_best"], "pre_p": hp["p_rc"]}
        if len(rows) % 200 == 0:
            print(f"  {len(rows)} variants, {time.time() - t:.0f}s", flush=True)
    m = sl[test_win]
    bx = np.expm1(spy[m]) - rf[m]
    for fam, lst in by_fam.items():
        names = [n for n, _ in lst]
        X = np.column_stack([np.expm1(r[m]) - rf[m] for _, r in lst])
        neutral = fam in NEUTRAL
        res = spa_rc(X, None if neutral else bx)
        cell = {"universe": U.name, "family": fam, "n": len(lst), "window": test_win,
                "bench": "zero" if neutral else "SPY", "bench_sharpe": 0.0 if neutral else float(bx.mean() / bx.std(ddof=1) * np.sqrt(252)),
                "best_full": names[res["best"]], "best_full_diff": res["d_best"],
                "p_rc": res["p_rc"], "p_spa": res["p_spa"],
                "median_sharpe": float(np.median(_sr(X)))}
        if neutral:
            srs = _sr(X) / np.sqrt(252)
            cell["dsr_best"] = deflated_sharpe(X[:, res["best"]], srs)
        if "is" in sl:
            mi, mo = sl["is"], sl["oos"]
            Xi = np.column_stack([np.expm1(r[mi]) - rf[mi] for _, r in lst])
            sri = _sr(Xi)
            pick = int(np.argmax(sri))
            cell["is_pick"] = names[pick]
            cell["is_sharpe"] = float(sri[pick])
            xo = np.expm1(lst[pick][1][mo]) - rf[mo]
            bo = np.expm1(spy[mo]) - rf[mo]
            ho = spa_rc(xo[:, None], None if neutral else bo, reps=5000)
            cell["oos_sharpe"] = float(_sr(xo)[0])
            cell["oos_bench"] = 0.0 if neutral else float(bo.mean() / bo.std(ddof=1) * np.sqrt(252))
            cell["oos_diff"], cell["oos_lo"], cell["oos_hi"], cell["oos_p"] = ho["d_best"], ho["lo"], ho["hi"], ho["p_rc"]
            if "pre" in sl:
                mp = sl["pre"]
                xp = np.expm1(lst[pick][1][mp]) - rf[mp]
                bp = np.expm1(spy[mp]) - rf[mp]
                hp = spa_rc(xp[:, None], None if neutral else bp, reps=5000)
                cell["pre_sharpe"] = float(_sr(xp)[0])
                cell["pre_bench"] = 0.0 if neutral else float(bp.mean() / bp.std(ddof=1) * np.sqrt(252))
                cell["pre_diff"], cell["pre_p"] = hp["d_best"], hp["p_rc"]
            keep[f"{U.name}|{names[pick]}"] = lst[pick][1]
        cells.append(cell)
        print(f"  {fam}: n={len(lst)} best {cell['best_full']} diff {res['d_best']:+.2f} "
              f"p_spa {res['p_spa']:.3f}", flush=True)
    keep[f"{U.name}|dates"] = U.dates[U.s:U.e + 1]
    return rows, cells, keep


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    o = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


UNIVERSES = {"sectors": "ABCDEF", "multi_asset": "ABCDE", "international": "ABCDE", "factor": "ABCDE",
             "stocks": "ABCDE", "sectors_pre": "ABCDE"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--resume", action="store_true", help="reuse universes already written")
    a = ap.parse_args()
    out = OUT / ("placebo" if a.placebo else "")
    out.mkdir(parents=True, exist_ok=True)
    unis = ["sectors"] if a.placebo else ([a.only] if a.only else list(UNIVERSES))
    allrows, allcells, want = [], [], ()
    for name in unis:
        t = time.time()
        if a.resume and (out / f"cells_{name}.csv").exists():
            allrows += pd.read_csv(out / f"variants_{name}.csv").to_dict("records")
            allcells += pd.read_csv(out / f"cells_{name}.csv").to_dict("records")
            print(f"{name}: reused", flush=True)
            continue
        U = load(name, placebo_seed=1 if a.placebo else None)
        print(f"{name}: {U.N} assets, {U.dates[U.s].date()} to {U.dates[U.e].date()}", flush=True)
        if name == "sectors_pre":
            want = {c["is_pick"] for c in allcells if c["universe"] == "sectors" and isinstance(c.get("is_pick"), str)}
        rows, cells, keep = run_universe(U, UNIVERSES[name], name == "stocks", a.placebo, want)
        for c in allcells:
            if c["universe"] == "sectors" and c.get("is_pick") in keep["pre_tests"]:
                c.update(keep["pre_tests"][c["is_pick"]])
        keep.pop("pre_tests")
        allrows += rows
        allcells += cells
        pd.DataFrame(rows).to_csv(out / f"variants_{name}.csv", index=False, float_format="%.6g")
        pd.DataFrame(cells).to_csv(out / f"cells_{name}.csv", index=False, float_format="%.6g")
        dates = keep.pop(f"{name}|dates")
        pd.DataFrame(keep, index=dates).to_csv(out / f"picks_{name}.csv", float_format="%.8g")
        print(f"{name} done in {time.time() - t:.0f}s", flush=True)
    if a.only is None:
        cells = pd.DataFrame(allcells)
        main_cells = cells[cells.window == "full"].copy()
        main_cells["p_spa_holm"] = holm(main_cells.p_spa.tolist())
        cells = cells.merge(main_cells[["universe", "family", "p_spa_holm"]], how="left", on=["universe", "family"])
        cells.to_csv(out / "cells.csv", index=False, float_format="%.6g")
        pd.DataFrame(allrows).to_csv(out / "variants.csv", index=False, float_format="%.6g")
        (out / "summary.json").write_text(json.dumps({"n_variants": len(allrows), "n_cells": len(cells)}, indent=1))


if __name__ == "__main__":
    main()
