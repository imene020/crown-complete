"""The occlusion model and the structural metrics.

Both are tested against synthetic geometry whose answer is known in advance, because a
sensor model that is only checked on real trees can be wrong in a way nobody notices.
"""
import numpy as np
import pytest

from crowncomplete.geometry import (Sensor, als, median_spacing, observe,
                                    profile_distance, structure, tls)


def grid_plane(x, n=60, extent=2.0, seed=0):
    """A dense square of points in the plane X = x, facing the +x direction."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-extent, extent, n * n)
    z = rng.uniform(0.1, 2 * extent, n * n)
    return np.stack([np.full(n * n, float(x)), y, z], axis=1)


# ------------------------------------------------------------------ the core claim

def test_a_near_plane_hides_the_one_behind_it():
    """The decisive test of the mechanism. Two parallel sheets, a scanner on one side:
    almost everything recorded must come from the near sheet."""
    near, far = grid_plane(0.0, seed=1), grid_plane(1.5, seed=2)
    cloud = np.concatenate([near, far])
    sensor = Sensor("probe", [(-10.0, 0.0, 2.0)], res_mult=4.0, extinction=None)
    mask = observe(cloud, sensor, spacing=median_spacing(near), return_mask=True)

    seen_near = mask[:len(near)].sum()
    seen_far = mask[len(near):].sum()
    assert seen_near > 0
    assert seen_far < 0.15 * seen_near, (
        f"the far sheet should be shadowed: near {seen_near}, far {seen_far}")


def test_observe_returns_a_subset_of_its_input():
    rng = np.random.default_rng(0)
    cloud = rng.normal(size=(3000, 3))
    cloud[:, 2] = np.abs(cloud[:, 2]) * 4
    out = observe(cloud, tls(1))
    assert len(out) <= len(cloud)
    # every returned point is one of the originals
    as_set = {tuple(p) for p in cloud}
    assert all(tuple(p) in as_set for p in out[:200])


def test_more_stations_see_more():
    rng = np.random.default_rng(3)
    cloud = rng.normal(scale=[1.0, 1.0, 3.0], size=(6000, 3))
    cloud[:, 2] = np.abs(cloud[:, 2])
    sp = median_spacing(cloud)
    n1 = len(observe(cloud, tls(1), spacing=sp))
    n2 = len(observe(cloud, tls(2), spacing=sp))
    n4 = len(observe(cloud, tls(4), spacing=sp))
    assert n1 < n2 < n4 <= len(cloud)


def _shell(n=8000, seed=5):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * 2.0 + np.array([0.0, 0.0, 6.0])


def test_an_opaque_shell_hides_its_far_side():
    """With extinction off the surface is opaque, so a scanner outside a closed shell
    must record almost nothing from the hidden hemisphere."""
    shell = _shell()
    mask = observe(shell, Sensor("probe", [(-12.0, 0.0, 6.0)], res_mult=4.0,
                                 extinction=None),
                   spacing=median_spacing(shell), return_mask=True)
    assert mask.sum() > 100
    leakage = (shell[mask][:, 0] >= 0.0).mean()
    assert leakage < 0.10, f"far-side leakage {leakage:.1%} is too high"


def test_shadowing_does_not_depend_on_point_density():
    """The angular bin is sized as spacing/range, so the same geometry must give the
    same occlusion whether the cloud is sparse or dense. If this drifts, the sparse
    airborne and dense terrestrial regimes are not comparable."""
    leaks, kept = [], []
    for n in (2000, 8000, 32000):
        shell = _shell(n)
        mask = observe(shell, Sensor("probe", [(-12.0, 0.0, 6.0)], res_mult=4.0,
                                     extinction=None),
                       spacing=median_spacing(shell), return_mask=True)
        leaks.append((shell[mask][:, 0] >= 0.0).mean())
        kept.append(mask.mean())
    assert max(leaks) < 0.10
    assert max(kept) - min(kept) < 0.05, f"retention drifted with density: {kept}"


def test_extinction_lets_a_beam_through_a_porous_crown():
    """Foliage is not a wall. Raising extinction must monotonically reduce how much is
    recorded, between the two limits."""
    shell = _shell()
    sp = median_spacing(shell)
    fracs = [len(observe(shell, Sensor("probe", [(-12.0, 0.0, 6.0)], res_mult=4.0,
                                       extinction=e), spacing=sp)) / len(shell)
             for e in (0.3, 1.5, 6.0)]
    assert fracs[0] > fracs[1] > fracs[2]
    opaque = len(observe(shell, Sensor("probe", [(-12.0, 0.0, 6.0)], res_mult=4.0,
                                       extinction=None), spacing=sp)) / len(shell)
    assert fracs[2] > opaque


def test_airborne_view_is_biased_to_the_top():
    rng = np.random.default_rng(7)
    cloud = rng.uniform([-2, -2, 0], [2, 2, 10], size=(8000, 3))
    sp = median_spacing(cloud)
    seen = observe(cloud, als(density=None), spacing=sp)
    assert len(seen) > 20
    assert np.median(seen[:, 2]) > np.median(cloud[:, 2])


def test_density_cap_is_applied():
    rng = np.random.default_rng(11)
    cloud = rng.uniform([-2, -2, 0], [2, 2, 10], size=(20000, 3))
    sp = median_spacing(cloud)
    sparse = observe(cloud, als(density=5.0), spacing=sp)
    dense = observe(cloud, als(density=500.0), spacing=sp)
    assert len(sparse) < len(dense)
    assert len(sparse) < 400          # 5 per m2 over a 16 m2 footprint


def test_occlusion_is_deterministic():
    rng = np.random.default_rng(13)
    cloud = rng.normal(size=(4000, 3))
    s = tls(2)
    a = observe(cloud, s, spacing=median_spacing(cloud))
    b = observe(cloud, s, spacing=median_spacing(cloud))
    assert np.array_equal(a, b)


# -------------------------------------------------------------------- the metrics

def test_height_of_a_known_cylinder():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 20000)
    z = rng.uniform(0, 12.0, 20000)
    pts = np.stack([0.4 * np.cos(theta), 0.4 * np.sin(theta), z], axis=1)
    st = structure(pts, crown_quantile=0.0)
    assert st.height == pytest.approx(12.0, rel=0.02)


def test_crown_area_of_a_known_disc():
    rng = np.random.default_rng(1)
    r = 3.0 * np.sqrt(rng.uniform(0, 1, 20000))
    th = rng.uniform(0, 2 * np.pi, 20000)
    pts = np.stack([r * np.cos(th), r * np.sin(th), rng.uniform(5, 6, 20000)], axis=1)
    st = structure(pts)
    assert st.crown_area == pytest.approx(np.pi * 9.0, rel=0.05)


def test_hull_volume_of_a_known_cube():
    rng = np.random.default_rng(2)
    pts = rng.uniform(0, 2.0, size=(20000, 3))
    st = structure(pts)
    assert st.crown_volume_hull == pytest.approx(8.0, rel=0.05)


def test_voxel_volume_tracks_the_voxel_size():
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 2.0, size=(40000, 3))
    coarse = structure(pts, voxel=0.5).crown_volume_voxel
    fine = structure(pts, voxel=0.25).crown_volume_voxel
    # a solid block is filled at both resolutions, so both approach the true 8 m3
    assert coarse == pytest.approx(8.0, rel=0.1)
    assert fine == pytest.approx(8.0, rel=0.2)


def test_degenerate_clouds_do_not_raise():
    for n in (0, 1, 5, 9):
        st = structure(np.zeros((n, 3)))
        assert st.height == 0.0
        assert st.n_points == n


def test_profile_is_normalised():
    rng = np.random.default_rng(4)
    pts = rng.uniform([-1, -1, 0], [1, 1, 8], size=(5000, 3))
    st = structure(pts)
    assert st.profile.sum() == pytest.approx(1.0, abs=1e-9)


def test_profile_distance_is_zero_for_identical_profiles():
    p = np.array([0.1, 0.2, 0.4, 0.3])
    assert profile_distance(p, p) == pytest.approx(0.0)
    assert profile_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) > 0


def test_median_spacing_scales_with_the_cloud():
    rng = np.random.default_rng(6)
    pts = rng.uniform(0, 1, size=(4000, 3))
    s1 = median_spacing(pts)
    s2 = median_spacing(pts * 3.0)
    assert s2 == pytest.approx(3.0 * s1, rel=0.05)


def test_retention_does_not_change_when_the_cloud_is_decimated():
    """The bin tracks the cloud's point spacing precisely so that the recorded fraction
    is a property of the geometry, not of how densely the reference was sampled.

    A fixed bin in metres fails this: the same tree moved from 56% to 77% retention as
    it was thinned from 32,768 to 2,000 points. If this test ever fails, the sensor
    model has stopped being comparable between the sparse airborne and dense terrestrial
    regimes.
    """
    rng = np.random.default_rng(0)
    # a tapering, lopsided crown over a stem: enough depth for occlusion to matter
    n = 40000
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(1.0, 9.0, n)
    rad = 2.5 * np.sin(np.pi * (z - 1.0) / 8.0) ** 0.5
    crown = np.stack([rad * np.cos(th), rad * np.sin(th), z], axis=1)
    stem = np.stack([rng.normal(0, 0.08, 4000), rng.normal(0, 0.08, 4000),
                     rng.uniform(0, 1.0, 4000)], axis=1)
    full = np.concatenate([crown, stem])

    fracs = []
    for count in (2000, 8000, 32000):
        sub = full[rng.choice(len(full), count, replace=False)]
        fracs.append(len(observe(sub, tls(1))) / count)
    assert max(fracs) - min(fracs) < 0.08, (
        f"retention moved with point count: {[round(f, 3) for f in fracs]}")


def test_median_spacing_never_returns_zero_for_duplicated_points():
    """Seven real clouds in the benchmark contain duplicated points. A zero spacing
    divides by zero in the binning, so it has to be handled, not assumed away."""
    dup = np.repeat(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), 50, axis=0)
    assert median_spacing(dup) > 0
    allsame = np.zeros((20, 3))
    assert median_spacing(allsame) == 0.0          # no extent at all
    with pytest.raises(ValueError):
        observe(allsame, tls(1))
