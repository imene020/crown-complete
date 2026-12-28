"""Build the completion dataset: for every tree, every acquisition geometry and every
azimuth, the points that geometry would record and the full cloud it should recover.

Occlusion is computed once here rather than inside the training loop, so a run is
reproducible from the cached arrays and a sweep does not pay for it again.

Regimes
-------
als_hd        high-density airborne, 200 pts/m2. What a UAV or a dedicated campaign
              delivers, and the regime Bio3DiverCity's "high-density LiDAR" refers to.
als_national  10 pts/m2, the density of the IGN LiDAR HD national coverage. Included
              because it is what a city actually has, not because it is favourable.
tls1          one ground station at 10 m. The cheap field survey.
tls2, tls4    two and four stations. What a careful survey costs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.geometry import als, median_spacing, observe, structure, tls  # noqa: E402

REGIMES = {
    "als_hd": lambda m: als(density=200.0, res_mult=m),
    "als_national": lambda m: als(density=10.0, res_mult=m),
    "tls1": lambda m: tls(1, res_mult=m),
    "tls2": lambda m: tls(2, res_mult=m),
    "tls4": lambda m: tls(4, res_mult=m),
}


def recentre(xyz: np.ndarray) -> np.ndarray:
    """Trunk axis at the origin, base at z = 0. The scanner positions in
    `crowncomplete.geometry` are given relative to this frame."""
    low = xyz[:, 2] <= np.quantile(xyz[:, 2], 0.10)
    cx, cy = xyz[low, 0].mean(), xyz[low, 1].mean()
    return xyz - np.array([cx, cy, xyz[:, 2].min()])


def rot_z(xyz: np.ndarray, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return xyz @ R.T


def resample(xyz: np.ndarray, n: int, rng) -> np.ndarray:
    """Exactly n points: subsample without replacement, or pad by sampling with
    replacement when the cloud is smaller than the budget."""
    if len(xyz) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    if len(xyz) >= n:
        return xyz[rng.choice(len(xyz), n, replace=False)]
    extra = rng.choice(len(xyz), n - len(xyz), replace=True)
    return np.concatenate([xyz, xyz[extra]], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wytham")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--n-partial", type=int, default=2048)
    ap.add_argument("--n-complete", type=int, default=2048)
    ap.add_argument("--res-mult", type=float, default=1.0)
    ap.add_argument("--min-visible", type=int, default=32,
                    help="below this many visible points the sample is kept but flagged")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    summary = {}

    for split in args.splits:
        files = sorted(glob.glob(os.path.join(args.data, split, "*.npy")))
        if not files:
            print(f"[{split}] no files, skipped", flush=True)
            continue
        rng = np.random.default_rng(args.seed + hash(split) % 10_000)

        partial, complete, scale, meta = [], [], [], []
        for fi, f in enumerate(files):
            raw = recentre(np.load(f).astype(np.float64))
            if len(raw) < 2000:
                continue
            spacing = median_spacing(raw)
            st_full = structure(raw)
            if st_full.height <= 0.5:
                continue

            for ri in range(args.rotations):
                ang = 2.0 * np.pi * ri / args.rotations
                xyz = rot_z(raw, ang) if ri else raw
                for rname in args.regimes:
                    sensor = REGIMES[rname](args.res_mult)
                    sensor.rng_seed = args.seed + fi * 31 + ri
                    vis = observe(xyz, sensor, spacing=spacing)
                    n_vis = len(vis)
                    if n_vis < 4:
                        continue
                    # normalise by the full cloud so partial and complete share a frame
                    centre = xyz.mean(0)
                    s = float(np.abs(xyz - centre).max())
                    if s <= 0:
                        continue
                    partial.append(resample((vis - centre) / s, args.n_partial, rng))
                    complete.append(resample((xyz - centre) / s, args.n_complete, rng))
                    scale.append(np.concatenate([centre, [s]]))
                    meta.append({
                        "stem": os.path.basename(f)[:-4], "regime": rname,
                        "rotation": ri, "n_visible": int(n_vis), "n_full": int(len(xyz)),
                        "sparse": bool(n_vis < args.min_visible),
                        "height": st_full.height, "crown_area": st_full.crown_area,
                        "crown_volume_hull": st_full.crown_volume_hull,
                        "crown_volume_voxel": st_full.crown_volume_voxel,
                        "crown_base": st_full.crown_base,
                        "gap_fraction": st_full.gap_fraction,
                        "spacing": spacing,
                    })
            if (fi + 1) % 50 == 0:
                print(f"  [{split}] {fi + 1}/{len(files)} trees", flush=True)

        if not partial:
            print(f"[{split}] nothing produced", flush=True)
            continue
        path = os.path.join(args.out, f"{split}.npz")
        np.savez_compressed(
            path,
            partial=np.asarray(partial, dtype=np.float32),
            complete=np.asarray(complete, dtype=np.float32),
            scale=np.asarray(scale, dtype=np.float32),
            meta=json.dumps(meta),
        )
        counts = {}
        for m in meta:
            counts[m["regime"]] = counts.get(m["regime"], 0) + 1
        sparse = sum(m["sparse"] for m in meta)
        summary[split] = {"samples": len(meta), "trees": len(files),
                          "by_regime": counts, "sparse": sparse}
        print(f"[{split}] {len(meta)} samples from {len(files)} trees, "
              f"{sparse} flagged sparse -> {path}", flush=True)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"args": vars(args), "splits": summary}, fh, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
