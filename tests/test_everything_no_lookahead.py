"""Every weight builder in research/everything.py reads data up to its decision day only.

Each builder runs at a fixed decision position p on two universes that agree up to p
and differ wildly afterwards. The weights must be identical.
"""
import numpy as np
import pandas as pd
import pytest

from research import everything as E

P = 560


def _universe(n=8, days=800, seed=3, alter=False, stock=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=days)
    f = 0.01 * rng.standard_normal(days)
    R = pd.DataFrame(f[:, None] * rng.uniform(0.5, 1.5, n) + 0.008 * rng.standard_normal((days, n)),
                     index=idx, columns=[f"A{i}" for i in range(n)])
    spy = pd.Series(f + 0.002 * rng.standard_normal(days), index=idx)
    member = cap = sic = None
    if stock:
        member = pd.DataFrame(True, index=idx, columns=R.columns)
        member.iloc[: 300, : 5] = False
        cap = pd.DataFrame(rng.uniform(1, 100, (days, n)), index=idx, columns=R.columns)
        sic = pd.DataFrame(np.repeat(rng.integers(10, 15, n)[None, :] * 100, days, 0), index=idx, columns=R.columns)
    if alter:
        R.iloc[P + 1:] = -4 * R.iloc[P + 1:] + 0.02
        spy.iloc[P + 1:] = 0.05
        if stock:
            cap.iloc[P + 1:] = cap.iloc[P + 1:].to_numpy()[:, ::-1]
    rf = pd.Series(0.0001, index=idx)
    sim = (idx[520], idx[-1])
    return E.Universe("syn_stock" if stock else "syn", R, spy, rf, sim, member, cap, sic,
                      {"full": (idx[520], idx[-1])})


def _same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_risk_weights():
    a = E.risk_weights_at(_universe(), P, stock=False)
    b = E.risk_weights_at(_universe(alter=True), P, stock=False)
    assert a.keys() == b.keys() and len(a) > 50
    for k in a:
        _same(a[k][0], b[k][0])
        _same(a[k][1], b[k][1])


@pytest.mark.parametrize("stock", [False, True])
def test_pair_weights(stock):
    n = 30 if stock else 8
    U1, U2 = _universe(n=n, stock=stock), _universe(n=n, stock=stock, alter=True)
    for F in (126, 252):
        s1, s2 = E.pair_stats(U1, P, F, stock), E.pair_stats(U2, P, F, stock)
        for sel in s1["order"]:
            for args in [(sel, 5, "lvl", "rev", "cont", "beta", "eq"), (sel, 3, "r20", "mom", "t2", "one", "corr")]:
                _same(E.assemble_pairs(s1, U1.N, *args), E.assemble_pairs(s2, U2.N, *args))


def test_gatev():
    U1, U2 = _universe(), _universe(alter=True)
    for K in (1, 3):
        _same(E.gatev_weights(U1, P, K, a0=519), E.gatev_weights(U2, P, K, a0=519))


@pytest.mark.parametrize("sig", list(E.XS_SIGS))
def test_cross_section(sig):
    U1, U2 = _universe(), _universe(alter=True)
    for dr, n in [("+", 1), ("-", 3), ("+", "rank")]:
        _same(E.xsec_weights(U1, P, sig, dr, n), E.xsec_weights(U2, P, sig, dr, n))


def test_timing():
    U1, U2 = _universe(), _universe(alter=True)
    for base in ("spy", "ew"):
        for kind, prm in [("trend", (200,)), ("vt", (0.1, 21, 1.5))]:
            _same(E.timing_weights(U1, P, base, kind, prm), E.timing_weights(U2, P, base, kind, prm))


def test_simulated_returns_before_a_date_ignore_later_data():
    U1, U2 = _universe(), _universe(alter=True)
    f1 = lambda p: E.xsec_weights(U1, p, "mom21", "+", 1)
    f2 = lambda p: E.xsec_weights(U2, p, "mom21", "+", 1)
    r1 = E.build_and_sim(U1, "W", f1)[0]
    r2 = E.build_and_sim(U2, "W", f2)[0]
    k = P - U1.s + 1
    _same(r1[:k], r2[:k])
    assert not np.allclose(r1[k:], r2[k:])
