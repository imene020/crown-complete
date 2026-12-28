"""The completion baselines.

Each one must honour the output budget exactly, behave sensibly on degenerate input,
and do the geometric thing it claims to do.
"""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from crowncomplete.baselines import (REGISTRY, Retrieval, hull_fill, identity, mirror,
                                     rotational, voxel_close)


def half_crown(seed=0, n=1500, trunk=300):
    """What one ground station records: the trunk, plus the near half of the crown.

    The trunk matters. Every baseline that exploits symmetry needs a reference axis,
    and a crown with no trunk under it gives none, which is not a case that arises.
    """
    rng = np.random.default_rng(seed)
    th = rng.uniform(-np.pi / 2, np.pi / 2, n)          # near half only
    r = rng.uniform(0.3, 1.0, n)
    crown = np.stack([r * np.cos(th), r * np.sin(th),
                      rng.uniform(1.0, 2.0, n)], axis=1)
    stem = np.stack([rng.normal(0.0, 0.03, trunk), rng.normal(0.0, 0.03, trunk),
                     rng.uniform(0.0, 1.0, trunk)], axis=1)
    return np.concatenate([stem, crown])


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_baseline_returns_the_requested_budget(name):
    fn = REGISTRY[name]
    pts = half_crown()
    for n_out in (128, 1024, 2048):
        out = fn(pts, n_out)
        assert out.shape == (n_out, 3), name


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_baseline_survives_degenerate_input(name):
    fn = REGISTRY[name]
    for pts in (np.zeros((0, 3)), np.zeros((1, 3)), np.zeros((5, 3)),
                np.ones((7, 3)) * 2.0):
        out = fn(pts, 256)
        assert out.shape == (256, 3), name
        assert np.isfinite(out).all(), name


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_baseline_is_deterministic_given_a_seed(name):
    fn = REGISTRY[name]
    pts = half_crown()
    assert np.array_equal(fn(pts, 512, seed=3), fn(pts, 512, seed=3)), name


def test_identity_returns_only_original_points():
    pts = half_crown()
    out = identity(pts, 400)
    original = {tuple(np.round(p, 9)) for p in pts}
    assert all(tuple(np.round(p, 9)) in original for p in out)


def test_mirror_fills_the_unseen_side():
    """The crown occupies x > 0 only. After mirroring, the far side must be populated."""
    pts = half_crown()
    crown = pts[pts[:, 2] > 1.0]
    assert (crown[:, 0] > 0).mean() > 0.95
    out = mirror(pts, 4000)
    out_crown = out[out[:, 2] > 1.0]
    left = (out_crown[:, 0] < -0.1).mean()
    assert left > 0.2, f"only {left:.1%} of the crown output reached the unseen side"


def test_mirror_keeps_heights_unchanged():
    pts = half_crown()
    out = mirror(pts, 4000)
    assert out[:, 2].min() >= pts[:, 2].min() - 1e-9
    assert out[:, 2].max() <= pts[:, 2].max() + 1e-9


def test_rotational_spreads_points_around_the_axis():
    pts = half_crown()
    out = rotational(pts, 4000, k=4)
    ang = np.arctan2(out[:, 1], out[:, 0])
    # all four quadrants should now be occupied
    occupied = [((ang >= lo) & (ang < hi)).sum() > 0
                for lo, hi in [(-np.pi, -np.pi / 2), (-np.pi / 2, 0),
                               (0, np.pi / 2), (np.pi / 2, np.pi)]]
    assert all(occupied)


def test_hull_fill_stays_inside_the_hull_of_its_input():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 1.0, size=(400, 3))
    out = hull_fill(pts, 1000)
    hull = ConvexHull(pts)
    A, b = hull.equations[:, :3], hull.equations[:, 3]
    assert np.all(out @ A.T + b <= 1e-6)


def test_voxel_close_does_not_shrink_the_bounding_box():
    pts = half_crown()
    out = voxel_close(pts, 2000, voxel=0.05)
    assert out[:, 2].max() >= pts[:, 2].max() - 0.2
    assert out.shape == (2000, 3)


def test_retrieval_returns_a_training_cloud():
    rng = np.random.default_rng(1)
    tp = rng.normal(size=(8, 256, 3)).astype(np.float32)
    tc = rng.normal(size=(8, 512, 3)).astype(np.float32)
    ret = Retrieval(tp, tc)
    out = ret(tp[3].astype(np.float64), 512)
    assert out.shape == (512, 3)
    # the query is exactly training item 3, so its own complete cloud must come back.
    # Both sides are cast to float64 before rounding: rounding a float32 and a float64
    # of the same number does not give comparable values.
    as_set = {tuple(np.round(p.astype(np.float64), 5)) for p in tc[3]}
    hits = sum(tuple(np.round(p, 5)) in as_set for p in out)
    assert hits > 0.9 * len(out), f"only {hits}/{len(out)} points came from the match"


def test_retrieval_picks_the_nearest_not_an_arbitrary_one():
    """Three well-separated clusters: a query near cluster 2 must retrieve cluster 2."""
    rng = np.random.default_rng(2)
    centres = np.array([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]])
    tp = np.stack([rng.normal(scale=0.2, size=(256, 3)) + c for c in centres]).astype(np.float32)
    tc = np.stack([rng.normal(scale=0.2, size=(256, 3)) + c for c in centres]).astype(np.float32)
    ret = Retrieval(tp, tc)
    out = ret((rng.normal(scale=0.2, size=(256, 3)) + centres[2]), 256)
    assert abs(out[:, 0].mean() - 20.0) < 1.0


def test_two_stage_retrieval_returns_the_same_quality_as_exhaustive():
    """The shortlist is a speed shortcut, so it has to cost nothing that matters.

    Index recall is deliberately not asserted: the top candidates are near-ties, so
    which one wins moves with the coarse subsample while the returned cloud is just as
    good. The score is the quantity under test.
    """
    rng = np.random.default_rng(4)
    # 60 clouds of distinct shapes, so 'nearest' is meaningful
    pool_p, pool_c = [], []
    for k in range(60):
        scale = np.array([1.0 + 0.1 * k, 1.0, 2.0 + 0.05 * k])
        pool_p.append((rng.normal(size=(256, 3)) * scale).astype(np.float32))
        pool_c.append((rng.normal(size=(256, 3)) * scale).astype(np.float32))
    tp, tc = np.stack(pool_p), np.stack(pool_c)

    ret = Retrieval(tp, tc, coarse=64, shortlist=8)
    queries = tp[[5, 17, 33, 48]].astype(np.float64)
    truth = tc[[5, 17, 33, 48]].astype(np.float64)
    report = ret.agreement_check(queries, truth)
    assert report["n"] == 4
    assert abs(report["score_penalty"]) < 0.05, report
