"""Unit tests for geometry, baselines and metrics (numpy only)."""
import numpy as np
import pytest

from sdjepa2 import baselines as BL
from sdjepa2 import episodes as E
from sdjepa2 import metrics as M
from sdjepa2.common import DMAX, NBIN, NCLASS


def test_assign_roles_fractions_and_determinism():
    pid = np.repeat(np.array([f'P{i:04d}' for i in range(1000)]), 3)
    r1, r2 = E.assign_roles(pid, 7), E.assign_roles(pid, 7)
    assert (r1 == r2).all()
    per_project = r1[::3]
    frac = np.bincount(per_project, minlength=4) / 1000
    assert np.allclose(frac, [0.84, 0.08, 0.04, 0.04], atol=0.002)
    assert all(len(set(r1[i * 3:(i + 1) * 3])) == 1 for i in range(1000))


def test_select_queries_bracketing_on_a_line():
    xy = np.array([[0, 0], [100, 0], [200, 0], [700, 0]], float)
    pid = np.array(['A'] * 4)
    q, brk, ax, ay = E.select_queries(xy, pid, np.ones(4, bool))
    got = dict(zip(q.tolist(), brk.tolist()))
    assert got == {0: False, 1: True, 2: False, 3: False}


def test_neighbours_admissibility():
    xy = np.array([[0, 0], [0.5, 0], [10, 0], [20, 0], [30, 0], [2000, 0]], float)
    pid = np.array([0, 1, 1, 2, 3, 0])
    role = np.array([1, 0, 0, 1, 0, 1], np.int8)       # query 0 is a validation hole
    idx, dist = E.neighbours(xy, pid, role, np.array([0]), k=8)
    got = idx[0][idx[0] >= 0].tolist()
    # hole 1 is too close (<1 m), hole 3 is another validation project, hole 5 is own project but >1 km
    assert got == [2, 4]
    ti, td = E.thin(idx, dist, 15.0, k=4)
    assert ti[0].tolist() == [4, -1, -1, -1]


def test_thin_keeps_order():
    idx = np.array([[5, 6, 7, 8]])
    dist = np.array([[2.0, 30.0, 60.0, 120.0]], np.float32)
    ti, td = E.thin(idx, dist, 50.0, k=2)
    assert ti.tolist() == [[7, 8]] and np.allclose(td, [[60, 120]])


def test_brier_and_log_score():
    cls = np.array([[0, 1, -1] + [-1] * (NBIN - 3)])
    perfect = np.zeros((1, NBIN, NCLASS), np.float32)
    perfect[0, 0, 0] = perfect[0, 1, 1] = 1
    perfect[0, 2:, 0] = 1
    assert M.brier(perfect, cls)[0] == 0
    uniform = np.full((1, NBIN, NCLASS), 1 / NCLASS, np.float32)
    assert np.isclose(M.brier(uniform, cls)[0], 1 - 1 / NCLASS)
    assert np.isclose(M.log_score(uniform, cls)[0], np.log(NCLASS), atol=1e-5)


def test_idw_and_nearest_single_neighbour():
    ctx = np.full((1, 2, NBIN), -1, np.int8)
    ctx[0, 0, :10] = 3
    dist = np.array([[10.0, np.inf]])
    prior = np.full((NBIN, NCLASS), 1 / NCLASS, np.float32)
    p = BL.idw_classes(ctx, dist, prior, 2, 16, 0.0)
    assert np.allclose(p[0, :10, 3], 1) and np.allclose(p[0, 10:], prior[10:])
    p2 = BL.nearest(ctx, prior, 0.0)
    assert np.allclose(p2, p)


def test_indicator_kriging_reproduces_identical_neighbours():
    K = 3
    ctx = np.full((1, K, NBIN), -1, np.int8)
    ctx[0, :, :20] = 5
    xy = np.array([[[10, 0], [0, 15], [-20, 0]]], float)
    v = dict(nugget=0.05, psill=0.2, range=200.0)
    vg = {(b, c): v for b in range(4) for c in range(NCLASS)}
    prior = np.full((NBIN, NCLASS), 1 / NCLASS, np.float32)
    p = BL.indicator_kriging(ctx, xy, np.zeros((1, 2)), prior, vg, 0.0)
    assert np.allclose(p[0, :20, 5], 1, atol=1e-6)
    assert np.allclose(p[0, 20:], prior[20:])


def test_ok_weights_sum_to_one():
    H = BL._pairwise(np.array([[[0, 0], [50, 0], [0, 80]]], float))
    v = dict(nugget=0.1, psill=1.0, range=300.0)
    lam, _ = BL.ok_weights(BL._cov(H, v), BL._cov(np.array([[30.0, 40.0, 60.0]]), v), np.ones((1, 3), bool))
    assert np.isclose(lam.sum(), 1)


def test_variogram_fit_recovers_range():
    h = np.array([5, 17.5, 37.5, 62.5, 87.5, 125, 175, 250, 350, 450, 600, 850.0])
    g = 0.1 + 0.5 * (1 - np.exp(-3 * h / 300))
    v = BL.fit_exponential(h, g, np.full(len(h), 100), 0.6)
    assert abs(v['range'] - 300) < 5 and abs(v['nugget'] - 0.1) < 0.01


def test_layer_correlation_interpolates_contacts():
    a = np.full(NBIN, -1, np.int64)
    b = np.full(NBIN, -1, np.int64)
    a[:40], b[:40] = 1, 1
    a[40:], b[40:] = 5, 5
    a[:20] = 1
    b[:60] = 1
    col = BL.correlate(a, b, 0.5)                 # contact at bin 40 in A and 60 in B -> 50
    assert (col[:50] == 1).all() and (col[50:] == 5).all()
    ctx = np.stack([a, b])[None].astype(np.int8)
    oh, rock, two = BL.layer_correlation(ctx, np.array([[10.0, 10.0]]), np.array([[-10.0, 10.0]]),
                                         np.array([[20.0, 30.0]]), np.array([[True, True]]))
    assert two[0] and np.isclose(rock[0], 25.0)
    assert oh[0, 49, 1] == 1 and oh[0, 50, 5] == 1


def test_rock40_semantics():
    y, k = M.rock40(np.array([12.0, 55.0, 30.0, 41.0]), np.array([True, True, False, False]),
                    np.array([20.0, 60.0, 30.0, 41.0]))
    assert y.tolist() == [12.0, DMAX, DMAX, DMAX] and k.tolist() == [True, True, False, True]


def test_conformal_and_skill():
    assert M.conformal_halfwidth(np.arange(1, 20, dtype=float), 0.9) == 18.0
    rng = np.random.default_rng(0)
    proj = np.repeat(np.arange(50), 4)
    b = rng.uniform(0.2, 0.4, 200)
    res = M.paired_skill(b * 0.8, b, proj, reps=200)
    assert np.isclose(res['skill'], 0.2) and res['lo'] > 0.19


def test_spt_profile_window():
    ctx = np.full((1, 1, NBIN), np.nan)
    ctx[0, 0, 10] = 2.0
    out = BL.spt_profile(ctx, np.array([[5.0]]), 2, 4, np.zeros(NBIN))
    assert out[0, 8:13].tolist() == [2.0] * 5 and out[0, 7] == 0
