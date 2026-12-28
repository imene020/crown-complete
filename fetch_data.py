"""Fetch individual-tree point clouds from the Cherlet et al. (2026) TLS benchmark.

Source: Cherlet, W., Dayal, K., Chen, S., Cooper, Z., Disney, M., Hanzl, A., Levick, S.,
Nightingale, J., Origo, N., Senf, C., Soenens, L., Terryn, L., Van den Broeck, W.A.J.,
Calders, K. (2026). "Benchmarking tree instance segmentation of terrestrial laser scanning
point clouds." ISPRS Journal of Photogrammetry and Remote Sensing 231, 230-247.
doi:10.1016/j.isprsjprs.2025.10.033
Data: https://doi.org/10.5281/zenodo.16875688 (v3), CC BY 4.0.

We use the Wytham Woods plot: UK deciduous temperate forest, leaf-off winter scan,
RIEGL VZ-series TLS, nine operators with a single-operator quality-control pass.
That is the closest biome in the benchmark to temperate Atlantic urban vegetation.

The archive is 15 GB and this workspace has 4 GB free, so we never download it. We read
the zip's central directory over HTTP range requests and pull only the member files we
keep, decimating each tree to a fixed point budget as it arrives.
"""
import argparse
import json
import os
import sys

import numpy as np

import zipfile_deflate64  # noqa: F401  patches zipfile for Deflate64 (method 9)
from remotezip import RemoteZip

URL = "https://zenodo.org/records/16875688/files/wytham.zip"

SPLITS = {
    "test": "trees/test/in_plot_th0.90",
    "val": "trees/val",
    "train": "trees/train",
}


def parse_ply(buf):
    """Return (N, 3) float64 xyz from a binary_little_endian PLY of float properties."""
    end = buf.find(b"end_header")
    if end < 0:
        raise ValueError("no end_header")
    header = buf[:end].decode("ascii", "replace")
    body_start = buf.index(b"\n", end) + 1

    if "binary_little_endian" not in header:
        raise ValueError("expected binary_little_endian, got:\n" + header)

    n = None
    props = []
    in_vertex = False
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            props.append((parts[1], parts[-1]))
    if n is None:
        raise ValueError("no vertex element")

    np_kind = {
        "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
        "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
        "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
        "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4",
    }
    dtype = np.dtype([(name, "<" + np_kind[kind]) for kind, name in props])
    need = n * dtype.itemsize
    arr = np.frombuffer(buf, dtype=dtype, count=n, offset=body_start)
    if body_start + need > len(buf):
        raise ValueError("truncated body")
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64), props


def pick(infos, cap_bytes, budget, rng):
    """Keep files under cap_bytes; if more than budget, sample evenly across the size
    distribution so the tree-size mix is preserved rather than biased to small trees."""
    keep = sorted((i for i in infos if i.file_size <= cap_bytes), key=lambda i: i.file_size)
    if len(keep) <= budget:
        return keep
    idx = np.linspace(0, len(keep) - 1, budget).round().astype(int)
    return [keep[j] for j in sorted(set(idx.tolist()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wytham")
    ap.add_argument("--points", type=int, default=32768, help="point budget per tree")
    ap.add_argument("--cap-mb", type=float, default=15.0, help="skip members larger than this")
    ap.add_argument("--budget", type=json.loads,
                    default='{"train": 300, "val": 120, "test": 200}')
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cap = int(args.cap_mb * 1e6)
    manifest = []

    with RemoteZip(URL) as z:
        infos = z.infolist()
        for split, prefix in SPLITS.items():
            mine = [i for i in infos
                    if i.filename.startswith(prefix + "/") and i.filename.endswith(".ply")]
            chosen = pick(mine, cap, args.budget[split], rng)
            skipped = len(mine) - len([i for i in mine if i.file_size <= cap])
            print(f"[{split}] {len(mine)} available, {skipped} over {args.cap_mb} MB, "
                  f"{len(chosen)} selected", flush=True)
            d = os.path.join(args.out, split)
            os.makedirs(d, exist_ok=True)

            for k, info in enumerate(chosen):
                stem = os.path.basename(info.filename)[:-4]
                dst = os.path.join(d, stem + ".npy")
                if os.path.exists(dst):
                    continue
                try:
                    buf = z.read(info.filename)
                    xyz, props = parse_ply(buf)
                except Exception as e:                       # noqa: BLE001
                    print(f"  !! {stem}: {type(e).__name__}: {e}", flush=True)
                    continue
                n_raw = len(xyz)
                if n_raw < 2000:
                    print(f"  -- {stem}: only {n_raw} points, skipped", flush=True)
                    continue
                if n_raw > args.points:
                    sel = rng.choice(n_raw, args.points, replace=False)
                    xyz = xyz[np.sort(sel)]
                np.save(dst, xyz.astype(np.float32))
                manifest.append({
                    "split": split, "stem": stem, "member": info.filename,
                    "bytes": info.file_size, "n_raw": n_raw, "n_kept": len(xyz),
                    "props": [p[1] for p in props],
                })
                if (k + 1) % 25 == 0:
                    print(f"  {split} {k + 1}/{len(chosen)}", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({
            "url": URL, "doi": "10.5281/zenodo.16875688", "licence": "CC BY 4.0",
            "cite": "Cherlet et al. 2026, ISPRS J. Photogramm. Remote Sens. 231, 230-247",
            "plot": "Wytham Woods, UK deciduous temperate, leaf-off winter TLS",
            "point_budget": args.points, "cap_bytes": cap, "seed": args.seed,
            "trees": manifest,
        }, f, indent=1)
    by = {}
    for t in manifest:
        by[t["split"]] = by.get(t["split"], 0) + 1
    print("saved:", by, "->", args.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
