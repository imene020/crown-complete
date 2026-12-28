"""Completion baselines.

A learned model is only interesting if it beats what you can do without one, so these
are built to be hard to beat rather than easy. Two of them exploit real biology: a crown
is roughly symmetric about its trunk, so reflecting or rotating what was seen is a
genuinely good guess. The retrieval baseline is the one that most often embarrasses a
learned completion network, and it is reported on equal terms.

Every baseline has the same signature, (partial, n_out, context) -> (n_out, 3), and
works in the normalised frame the network uses.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _resample(xyz: np.ndarray, n: int, rng) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    if len(xyz) >= n:
        return xyz[rng.choice(len(xyz), n, replace=False)]
    extra = rng.choice(len(xyz), n - len(xyz), replace=True)
    return np.concatenate([xyz, xyz[extra]], axis=0)


def _trunk_axis_xy(xyz: np.ndarray) -> np.ndarray:
    """Horizontal position of the trunk, taken from the lowest tenth of the points."""
    if len(xyz) < 10:
        return xyz[:, :2].mean(0) if len(xyz) else np.zeros(2)
    low = xyz[:, 2] <= np.quantile(xyz[:, 2], 0.10)
    return xyz[low][:, :2].mean(0)


# ------------------------------------------------------------------------ baselines

def identity(partial: np.ndarray, n_out: int, ctx=None, seed: int = 0) -> np.ndarray:
    """No completion. The floor every method has to clear."""
    return _resample(partial, n_out, np.random.default_rng(seed))


def mirror(partial: np.ndarray, n_out: int, ctx=None, seed: int = 0) -> np.ndarray:
    """Reflect the seen points through the vertical plane that contains the trunk and
    faces the direction the points are biased toward.

    For a single ground station this is close to the right answer: the unseen half is
    roughly the mirror image of the seen half.
    """
    rng = np.random.default_rng(seed)
    if len(partial) < 4:
        return _resample(partial, n_out, rng)
    axis = _trunk_axis_xy(partial)
    rel = partial[:, :2] - axis
    bias = rel.mean(0)
    norm = np.linalg.norm(bias)
    if norm < 1e-8:
        return _resample(partial, n_out, rng)
    u = bias / norm                                   # the direction that was seen
    proj = rel @ u
    reflected = partial.copy()
    reflected[:, :2] = axis + rel - 2.0 * np.outer(proj, u)
    return _resample(np.concatenate([partial, reflected]), n_out, rng)


def rotational(partial: np.ndarray, n_out: int, ctx=None, seed: int = 0,
               k: int = 4) -> np.ndarray:
    """Union of the seen points rotated k times about the trunk axis.

    Crowns are approximately rotationally symmetric, so this fills the shadowed side
    without needing to know where the scanner was.
    """
    rng = np.random.default_rng(seed)
    if len(partial) < 4:
        return _resample(partial, n_out, rng)
    axis = _trunk_axis_xy(partial)
    rel = partial.copy()
    rel[:, :2] -= axis
    out = [partial]
    for i in range(1, k):
        a = 2.0 * np.pi * i / k
        c, s = np.cos(a), np.sin(a)
        r = rel.copy()
        r[:, 0] = rel[:, 0] * c - rel[:, 1] * s
        r[:, 1] = rel[:, 0] * s + rel[:, 1] * c
        r[:, :2] += axis
        out.append(r)
    return _resample(np.concatenate(out), n_out, rng)


def hull_fill(partial: np.ndarray, n_out: int, ctx=None, seed: int = 0) -> np.ndarray:
    """Rejection-sample points inside the convex hull of what was seen.

    Fills the occluded volume but erases internal structure, so it should do well on
    volume and badly on the vertical profile. Included to show that a metric can be
    satisfied by something that is structurally wrong.
    """
    rng = np.random.default_rng(seed)
    if len(partial) < 8:
        return _resample(partial, n_out, rng)
    try:
        hull = ConvexHull(partial)
    except QhullError:
        return _resample(partial, n_out, rng)
    A, bvec = hull.equations[:, :3], hull.equations[:, 3]
    lo, hi = partial.min(0), partial.max(0)
    got = []
    for _ in range(40):
        cand = rng.uniform(lo, hi, size=(4 * n_out, 3))
        inside = np.all(cand @ A.T + bvec <= 1e-9, axis=1)
        got.append(cand[inside])
        if sum(len(g) for g in got) >= n_out:
            break
    pts = np.concatenate(got) if got else partial
    return _resample(pts if len(pts) else partial, n_out, rng)


def voxel_close(partial: np.ndarray, n_out: int, ctx=None, seed: int = 0,
                voxel: float = 0.02, iters: int = 2) -> np.ndarray:
    """Morphological closing on the occupancy grid: dilate then erode, which bridges
    the gaps occlusion leaves without inflating the outline the way a hull does."""
    rng = np.random.default_rng(seed)
    if len(partial) < 8:
        return _resample(partial, n_out, rng)
    keys = np.floor(partial / voxel).astype(np.int64)
    lo = keys.min(0)
    keys -= lo
    shape = keys.max(0) + 1
    if np.prod(shape.astype(float)) > 4e7:
        return _resample(partial, n_out, rng)
    grid = np.zeros(tuple(shape), dtype=bool)
    grid[keys[:, 0], keys[:, 1], keys[:, 2]] = True

    try:
        from scipy.ndimage import binary_closing, generate_binary_structure
        st = generate_binary_structure(3, 1)
        grid = binary_closing(grid, structure=st, iterations=iters)
    except Exception:                                   # noqa: BLE001
        return _resample(partial, n_out, rng)

    occ = np.argwhere(grid).astype(np.float64)
    pts = (occ + lo + 0.5) * voxel
    return _resample(pts, n_out, rng)


class Retrieval:
    """Return the complete cloud of the training tree whose partial view looks most
    like the query, after centring both.

    This is the baseline that tends to beat learned completion on Chamfer distance,
    because copying a real tree guarantees realistic local statistics. It cannot
    generalise beyond the training set, which is exactly what the comparison shows.
    """

    def __init__(self, train_partial: np.ndarray, train_complete: np.ndarray,
                 batch: int = 64):
        self.tp = np.asarray(train_partial, dtype=np.float32)
        self.tc = np.asarray(train_complete, dtype=np.float32)
        self.batch = batch
        self._torch = None

    def _nn(self):
        if self._torch is None:
            import torch
            from .chamfer_c import chamfer_fast
            self._torch = (torch, chamfer_fast)
        return self._torch

    def __call__(self, partial: np.ndarray, n_out: int, ctx=None,
                 seed: int = 0) -> np.ndarray:
        torch, chamfer_fast = self._nn()
        rng = np.random.default_rng(seed)
        q = _resample(np.asarray(partial, dtype=np.float32), self.tp.shape[1], rng)
        qt = torch.from_numpy(q).unsqueeze(0)
        best, best_i = float("inf"), 0
        with torch.no_grad():
            for s in range(0, len(self.tp), self.batch):
                ref = torch.from_numpy(self.tp[s:s + self.batch])
                d = chamfer_fast(qt.expand(len(ref), -1, -1).contiguous(), ref)
                j = int(d.argmin())
                if float(d[j]) < best:
                    best, best_i = float(d[j]), s + j
        return _resample(self.tc[best_i].astype(np.float64), n_out, rng)


REGISTRY = {
    "identity": identity,
    "mirror": mirror,
    "rotational": rotational,
    "hull_fill": hull_fill,
    "voxel_close": voxel_close,
}
