"""Rebuild data/wytham/manifest.json to cover every tree actually on disk.

`fetch_data.py` writes a manifest for the trees that run fetched. The dataset here was
built in two passes, a first with a 15 MB per-file cap and a second that went back for
the large canopy trees the cap had excluded, so the file left behind describes only the
second pass. This regenerates one covering all of them, reading each saved array and
re-reading the remote zip's index for the original member sizes. No point data is
downloaded: only the central directory.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

import zipfile_deflate64  # noqa: F401
from remotezip import RemoteZip

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_data import SPLITS, URL  # noqa: E402


def main(root="data/wytham"):
    sizes = {}
    with RemoteZip(URL) as z:
        for info in z.infolist():
            sizes[os.path.basename(info.filename)[:-4]] = (info.filename, info.file_size)

    trees, missing = [], 0
    for split, prefix in SPLITS.items():
        for f in sorted(glob.glob(os.path.join(root, split, "*.npy"))):
            stem = os.path.basename(f)[:-4]
            member, nbytes = sizes.get(stem, (None, None))
            if member is None:
                missing += 1
            trees.append({
                "split": split, "stem": stem, "member": member, "bytes": nbytes,
                "n_kept": int(np.load(f, mmap_mode="r").shape[0]),
            })

    by_split = {}
    for t in trees:
        by_split[t["split"]] = by_split.get(t["split"], 0) + 1
    kept = np.array([t["n_kept"] for t in trees])

    out = {
        "url": URL,
        "doi": "10.5281/zenodo.16875688",
        "licence": "CC BY 4.0",
        "cite": ("Cherlet, W., Dayal, K., Chen, S., Cooper, Z., Disney, M., Hanzl, A., "
                 "Levick, S., Nightingale, J., Origo, N., Senf, C., Soenens, L., "
                 "Terryn, L., Van den Broeck, W.A.J., Calders, K. (2026). Benchmarking "
                 "tree instance segmentation of terrestrial laser scanning point clouds. "
                 "ISPRS Journal of Photogrammetry and Remote Sensing 231, 230-247. "
                 "doi:10.1016/j.isprsjprs.2025.10.033"),
        "plot": "Wytham Woods, UK deciduous temperate forest, leaf-off winter TLS",
        "split_note": ("test uses the benchmark's in_plot_th0.90 selection; splits are "
                       "the benchmark's own plot areas, so no tree appears in two of "
                       "them except the edge trees the publisher duplicates by design"),
        "build_note": ("fetched in two passes: a first capped at 15 MB per member, a "
                       "second at 250 MB to recover the large canopy trees the cap had "
                       "excluded, which would otherwise have biased the sample toward "
                       "understorey stems"),
        "point_budget": 32768,
        "counts": by_split,
        "n_trees": len(trees),
        "points_kept": {"total": int(kept.sum()), "median": int(np.median(kept)),
                        "min": int(kept.min()), "max": int(kept.max())},
        "trees": trees,
    }
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(trees)} trees, {by_split}, {missing} without a matching zip member")
    print(f"points kept: total {kept.sum():,}, median {int(np.median(kept)):,}")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
