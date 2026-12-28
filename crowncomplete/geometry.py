"""Sensor-geometry occlusion model and structural metrics for tree point clouds.

Two things live here, and they are the parts that have to be right:

1. `observe`, a single-return LiDAR visibility model. A real scanner records the FIRST
   surface a beam meets, so the far side of a crown is shadowed by the near side. We
   reproduce that by binning points into the scanner's angular frame and keeping the
   nearest return per bin. This is not random dropout: it produces the characteristic
   one-sided, range-thinned, self-shadowed pattern of a real scan.

2. The structural metrics a forest or urban-greening team actually reports: height,
   crown base, crown projected area, crown volume, vertical profile, and a gap-fraction
   proxy. These, not Chamfer distance, are what a completion has to get right to be
   useful downstream.

Angular resolution note
-----------------------
A point cloud is a sparse sample of continuous surfaces. Binned at a real scanner's
angular resolution (~0.04 deg) a sparse cloud barely occludes itself, because the gaps
between sampled points let beams through that the real leaf or branch would have
blocked. The bin therefore has to be coarser than the cloud's own point spacing.

The bin is therefore sized so that at the median range its footprint equals the cloud's
own median point spacing, times `res_mult`. That is the coarsest bin which does not
invent occluders and the finest which does not invent holes, and `sensitivity.py`
sweeps the multiplier.

Why the bin tracks the cloud's spacing, which is not obvious
-----------------------------------------------------------
A fixed bin in metres looks more principled, since a real scanner has a fixed angular
resolution. It was tried and it is wrong here, because the retained fraction then
depends on how densely the reference cloud was sampled: a denser cloud puts more points
in each bin, so more of them fall behind the leading return and are attenuated. The
same tree decimated from 32,768 to 2,000 points moved from 56% retention to 77%. With
the bin tracking spacing the same test gives 57.4% and 56.5%, because the number of
points per bin stays roughly constant as the cloud thins. Since the reference clouds are
decimated to a fixed budget, only the spacing-tracking form keeps the occlusion a
property of the geometry rather than of the sampling. `tests/test_geometry.py` locks
this down with the decimation test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


# --------------------------------------------------------------------------- helpers

def median_spacing(xyz: np.ndarray, sample: int = 4000, seed: int = 0) -> float:
    """Median nearest-neighbour distance, the cloud's own sampling scale.

    Seven of the 642 Wytham clouds contain duplicated points, which makes the median
    nearest-neighbour distance exactly zero and would divide by zero downstream. Those
    fall back to the nearest non-zero quantile, and then to a bounding-box estimate, so
    the function never returns zero for a cloud with any extent at all.
    """
    if len(xyz) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    n = len(xyz)
    idx = rng.choice(n, min(sample, n), replace=False)
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz[idx], k=2)
    nn = d[:, 1]
    med = float(np.median(nn))
    if med > 0:
        return med
    positive = nn[nn > 0]
    if positive.size:
        return float(np.median(positive))
    diag = float(np.linalg.norm(xyz.max(0) - xyz.min(0)))
    return diag / max(n, 2) ** (1.0 / 3.0) if diag > 0 else 0.0


def _hull_area_2d(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)   # 'volume' is area in 2-D
    except QhullError:
        return 0.0


def _hull_volume_3d(xyz: np.ndarray) -> float:
    if len(xyz) < 4:
        return 0.0
    try:
        return float(ConvexHull(xyz).volume)
    except QhullError:
        return 0.0


# ------------------------------------------------------------------ sensor geometry

@dataclass
class Sensor:
    """One acquisition geometry.

    positions   scanner positions, metres, relative to the tree base (x, y, z).
    res_mult    multiplier on the cloud's own point spacing, which sets the angular bin
                (see the module docstring). 4.0 shadows a closed opaque surface to under
                5% far-side leakage and gives one ground station about half a tree.
    extinction  canopy extinction coefficient in m^-1. A beam is attenuated as it passes
                through foliage, so a point at depth dr behind the first return in its
                bin survives with probability exp(-extinction * dr). None makes the
                surface perfectly opaque, which is right for a wall and wrong for a crown.
    density     if set, thin the visible points to this many per square metre of crown
                projected area, mimicking an airborne survey's budget. IGN LiDAR HD
                delivers of order 10 points per square metre.
    """
    name: str
    positions: list[tuple[float, float, float]]
    res_mult: float = 4.0
    extinction: float | None = 1.5
    density: float | None = None
    rng_seed: int = 0


def als(height: float = 500.0, swath: float = 60.0, density: float = 10.0,
        res_mult: float = 4.0, extinction: float | None = 1.5) -> Sensor:
    """Airborne, looking down from `height` m at a few across-track offsets."""
    return Sensor("als",
                  [(-swath, 0.0, height), (0.0, 0.0, height), (swath, 0.0, height)],
                  res_mult=res_mult, extinction=extinction, density=density)


def tls(n: int = 1, distance: float = 10.0, z: float = 1.5,
        res_mult: float = 4.0, extinction: float | None = 1.5) -> Sensor:
    """`n` ground stations evenly spaced on a circle of radius `distance`."""
    ang = np.arange(n) * 2.0 * np.pi / max(n, 1)
    pos = [(float(distance * np.cos(a)), float(distance * np.sin(a)), z) for a in ang]
    return Sensor(f"tls{n}", pos, res_mult=res_mult, extinction=extinction)


def observe(xyz: np.ndarray, sensor: Sensor, spacing: float | None = None,
            return_mask: bool = False):
    """Points of `xyz` the scanner at `sensor` would record.

    Within each angular bin the first return sets the depth of the leading surface, and
    a point `dr` metres behind it survives with probability exp(-extinction * dr). With
    `extinction=None` only the first return in each bin survives, which is the right
    limit for an opaque wall and the wrong one for foliage.

    xyz is in tree-local coordinates with the base at the origin. Returns the visible
    subset (union over stations), or the boolean mask if `return_mask`.

    `spacing` is the cloud's median point spacing; it is measured here if not supplied.
    """
    if spacing is None:
        spacing = median_spacing(xyz)
    if not spacing > 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    base = np.array([0.0, 0.0, 0.0])
    visible = np.zeros(len(xyz), dtype=bool)
    rng = np.random.default_rng(sensor.rng_seed)

    for pos in sensor.positions:
        s = np.asarray(pos, dtype=float) + base
        v = xyz - s
        r = np.linalg.norm(v, axis=1)
        ok = r > 1e-6
        if not ok.any():
            continue
        az = np.arctan2(v[:, 1], v[:, 0])
        el = np.arcsin(np.clip(v[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0))

        # one bin subtends res_mult * spacing at the median range (see module docstring)
        d_ang = sensor.res_mult * spacing / float(np.median(r[ok]))
        # azimuth bins shrink with elevation, so scale azimuth by cos(el) to keep the
        # solid angle of a bin roughly constant
        ai = np.floor(az * np.cos(el) / d_ang).astype(np.int64)
        ei = np.floor(el / d_ang).astype(np.int64)

        order = np.lexsort((r, ei, ai))
        ai_s, ei_s = ai[order], ei[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = (ai_s[1:] != ai_s[:-1]) | (ei_s[1:] != ei_s[:-1])

        if sensor.extinction is None:
            hit = order[first & ok[order]]
            visible[hit] = True
            continue

        # depth of each point behind the leading return of its own bin
        lead = np.maximum.accumulate(np.where(first, np.arange(len(order)), -1))
        r_lead = r[order][lead]
        depth = r[order] - r_lead
        survive = rng.random(len(order)) < np.exp(-sensor.extinction * depth)
        hit = order[(first | survive) & ok[order]]
        visible[hit] = True

    if sensor.density is not None and visible.any():
        area = _hull_area_2d(xyz[visible][:, :2])
        target = int(round(sensor.density * area))
        idx = np.flatnonzero(visible)
        if 0 < target < len(idx):
            rng = np.random.default_rng(sensor.rng_seed)
            drop = rng.choice(idx, len(idx) - target, replace=False)
            visible[drop] = False

    return visible if return_mask else xyz[visible]


# ------------------------------------------------------------------------- metrics

@dataclass
class Structure:
    """Structural descriptors of one tree, in metres and metres squared/cubed."""
    height: float
    crown_base: float
    crown_area: float
    crown_volume_hull: float
    crown_volume_voxel: float
    profile: np.ndarray = field(repr=False)
    gap_fraction: float = 0.0
    n_points: int = 0

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "profile"}
        return d


def structure(xyz: np.ndarray, voxel: float = 0.25, n_bins: int = 20,
              crown_quantile: float = 0.02) -> Structure:
    """Structural metrics. `voxel` in metres; `n_bins` height bins for the profile.

    crown_base is the lowest height at which the horizontal spread of the cloud exceeds
    twice its spread in the trunk zone, which is the usual operational definition of
    where the live crown starts.
    """
    if len(xyz) < 10:
        return Structure(0.0, 0.0, 0.0, 0.0, 0.0, np.zeros(n_bins), 1.0, len(xyz))

    z = xyz[:, 2]
    z0 = float(np.quantile(z, crown_quantile))
    h = float(np.quantile(z, 1.0 - crown_quantile) - z0)
    if h <= 0:
        return Structure(0.0, 0.0, 0.0, 0.0, 0.0, np.zeros(n_bins), 1.0, len(xyz))

    zr = (z - z0) / h
    # horizontal spread per height bin
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(zr, edges) - 1, 0, n_bins - 1)
    spread = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    for b in range(n_bins):
        m = which == b
        counts[b] = m.sum()
        if counts[b] >= 5:
            c = xyz[m][:, :2]
            spread[b] = float(np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean()))

    trunk = spread[:max(1, n_bins // 5)]
    trunk_spread = float(np.median(trunk[trunk > 0])) if (trunk > 0).any() else 0.0
    crown_base = 0.0
    for b in range(n_bins):
        if spread[b] > 2.0 * max(trunk_spread, 1e-3):
            crown_base = float(edges[b] * h)
            break

    crown = xyz[z >= z0 + crown_base]
    area = _hull_area_2d(crown[:, :2]) if len(crown) >= 3 else 0.0
    vol_hull = _hull_volume_3d(crown) if len(crown) >= 4 else 0.0

    keys = np.floor(xyz / voxel).astype(np.int64)
    n_vox = len(np.unique(keys, axis=0))
    vol_vox = float(n_vox) * voxel ** 3

    profile = counts / max(counts.sum(), 1.0)
    # gap fraction: occupied fraction of the voxel columns inside the crown footprint
    if area > 0:
        cols = len(np.unique(keys[:, :2], axis=0))
        gap = 1.0 - min(1.0, cols * voxel ** 2 / area)
    else:
        gap = 1.0

    return Structure(h, crown_base, area, vol_hull, vol_vox, profile, float(gap), len(xyz))


def profile_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Earth mover's distance between two normalised vertical profiles (1-D, so a
    cumulative-difference sum)."""
    return float(np.abs(np.cumsum(a) - np.cumsum(b)).sum() / max(len(a), 1))
