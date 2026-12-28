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

    Searched in two stages. Chamfer cost grows with the product of the point counts, so
    an exhaustive scan of 4,248 candidates at full resolution costs 27 s per query and
    would dominate the whole evaluation. A coarse pass at `coarse` points shortlists,
    and the shortlist is re-ranked at `fine` points: 0.53 s per query, 51 times faster.

    The shortcut was checked on the quantity that matters, not the one that is easy to
    count. Index recall against the exhaustive search is only 70-90% and moves around
    with the settings, because the top candidates are near-ties; the Chamfer distance of
    the cloud actually returned is unchanged to within 0.2% at every setting tried, and
    at the default it is marginally better than exhaustive. `agreement_check` reports
    both so the claim can be re-run rather than taken on trust.
    """

    def __init__(self, train_partial: np.ndarray, train_complete: np.ndarray,
                 batch: int = 128, coarse: int = 256, fine: int = 1024,
                 shortlist: int = 32, seed: int = 0):
        self.tp = np.asarray(train_partial, dtype=np.float32)
        self.tc = np.asarray(train_complete, dtype=np.float32)
        self.batch = batch
        self.coarse_n = min(coarse, self.tp.shape[1])
        self.fine_n = min(fine, self.tp.shape[1])
        self.shortlist = shortlist
        rng = np.random.default_rng(seed)
        pick = rng.choice(self.tp.shape[1], self.coarse_n, replace=False)
        self._coarse = np.ascontiguousarray(self.tp[:, np.sort(pick), :])
        pick = rng.choice(self.tp.shape[1], self.fine_n, replace=False)
        self._fine = np.ascontiguousarray(self.tp[:, np.sort(pick), :])
        self._torch = None

    def _nn(self):
        if self._torch is None:
            import torch
            from .chamfer_c import chamfer_fast
            self._torch = (torch, chamfer_fast)
        return self._torch

    def _scan(self, query: np.ndarray, pool: np.ndarray, rows=None):
        """Chamfer from one query to every cloud in `pool` (optionally a subset)."""
        torch, chamfer_fast = self._nn()
        cand = pool if rows is None else np.ascontiguousarray(pool[rows])
        q = torch.from_numpy(
            _resample(query.astype(np.float32), pool.shape[1],
                      np.random.default_rng(0))).unsqueeze(0)
        out = np.empty(len(cand), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(cand), self.batch):
                ref = torch.from_numpy(cand[s:s + self.batch])
                out[s:s + len(ref)] = chamfer_fast(
                    q.expand(len(ref), -1, -1).contiguous(), ref).numpy()
        return out

    def best_index(self, partial: np.ndarray, exhaustive: bool = False) -> int:
        if exhaustive:
            return int(np.argmin(self._scan(partial, self.tp)))
        d = self._scan(partial, self._coarse)
        short = np.argsort(d)[:self.shortlist]
        fine = self._scan(partial, self._fine, rows=short)
        return int(short[int(np.argmin(fine))])

    def agreement_check(self, queries: np.ndarray, truth: np.ndarray) -> dict:
        """How much the two-stage search costs, measured both ways.

        `index_recall` is how often it returns the exhaustive search's tree.
        `score_penalty` is the relative change in the Chamfer distance between the
        cloud it returns and the true complete cloud, which is what actually matters.
        """
        torch, chamfer_fast = self._nn()

        def chamfer_to_truth(idx, g):
            with torch.no_grad():
                a = torch.from_numpy(self.tc[idx]).unsqueeze(0)
                b = torch.from_numpy(np.asarray(g, dtype=np.float32)).unsqueeze(0)
                return float(chamfer_fast(a, b, squared=False)[0]) / 2.0

        fast = [self.best_index(q) for q in queries]
        slow = [self.best_index(q, exhaustive=True) for q in queries]
        s_fast = np.mean([chamfer_to_truth(i, g) for i, g in zip(fast, truth)])
        s_slow = np.mean([chamfer_to_truth(i, g) for i, g in zip(slow, truth)])
        return {
            "n": len(queries),
            "index_recall": float(np.mean([a == b for a, b in zip(fast, slow)])),
            "chamfer_two_stage": float(s_fast),
            "chamfer_exhaustive": float(s_slow),
            "score_penalty": float((s_fast - s_slow) / max(s_slow, 1e-9)),
        }

    def __call__(self, partial: np.ndarray, n_out: int, ctx=None,
                 seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return _resample(self.tc[self.best_index(np.asarray(partial))].astype(np.float64),
                         n_out, rng)


REGISTRY = {
    "identity": identity,
    "mirror": mirror,
    "rotational": rotational,
    "hull_fill": hull_fill,
    "voxel_close": voxel_close,
}
