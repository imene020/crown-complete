"""Does the conclusion survive the choices I had to make?

Two parameters of the sensor model are not identified by the data: `res_mult`, the
angular bin, and `extinction`, how far a beam penetrates foliage. They were set by
calibrating against synthetic geometry, which fixes the first within a factor and the
second hardly at all. If the headline result moved with them it would be an artefact.

This sweeps both, and the point budget, and reports for each setting:
  * the structural error of every method,
  * the rank correlation between the Chamfer ranking and the structural ranking,
  * which method comes first on each criterion.

The network is trained once, at the default setting, and evaluated everywhere. That is
the operational question as well as the robustness one: a model is trained on one
survey and then applied to the next one, which was flown differently.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.baselines import REGISTRY, Retrieval, _resample        # noqa: E402
from crowncomplete.chamfer_c import chamfer_fast                          # noqa: E402
from crowncomplete.geometry import als, median_spacing, observe, structure, tls  # noqa: E402
from crowncomplete.models import CrownNet                                 # noqa: E402
from evaluate import STRUCT_KEYS, kendall_tau, rel_err                    # noqa: E402
from prepare import recentre                                             # noqa: E402


def build_regime(name, res_mult, extinction):
    if name == "als_hd":
        return als(density=200.0, res_mult=res_mult, extinction=extinction)
    if name == "als_national":
        return als(density=10.0, res_mult=res_mult, extinction=extinction)
    n = int(name[3:])
    return tls(n, res_mult=res_mult, extinction=extinction)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wytham")
    ap.add_argument("--prepared", default="data/prepared")
    ap.add_argument("--model", default="results/model/best.pt")
    ap.add_argument("--out", default="results/sensitivity.json")
    ap.add_argument("--trees", type=int, default=40)
    ap.add_argument("--regimes", nargs="+", default=["tls1", "als_hd"])
    ap.add_argument("--res-mult", type=float, nargs="+", default=[2.0, 4.0, 8.0, 16.0])
    ap.add_argument("--extinction", type=float, nargs="+", default=[0.6, 1.5, 3.0, 6.0])
    ap.add_argument("--n-out", type=int, nargs="+", default=[2048])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    files = sorted(glob.glob(os.path.join(args.data, "test", "*.npy")))
    if len(files) > args.trees:
        files = [files[i] for i in sorted(rng.choice(len(files), args.trees, replace=False))]
    clouds = []
    for f in files:
        xyz = recentre(np.load(f).astype(np.float64))
        if len(xyz) < 2000:
            continue
        clouds.append((os.path.basename(f)[:-4], xyz, median_spacing(xyz)))
    print(f"{len(clouds)} trees", flush=True)

    z = np.load(os.path.join(args.prepared, "train.npz"), allow_pickle=False)
    retrieval = Retrieval(z["partial"], z["complete"])
    methods = dict(REGISTRY)
    methods["retrieval"] = retrieval

    net = None
    if os.path.exists(args.model):
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        a = ck["args"]
        net = CrownNet(latent=a["latent"], n_coarse=a["n_coarse"], grid_size=a["grid"],
                       width=a["width"])
        net.load_state_dict(ck["state"])
        net.eval()

    results = []
    grid = [(rm, ex, no) for rm in args.res_mult for ex in args.extinction
            for no in args.n_out]
    for gi, (rm, ex, n_out) in enumerate(grid):
        for reg in args.regimes:
            rows = {k: {"cd": [], **{s: [] for s in STRUCT_KEYS}}
                    for k in list(methods) + (["network"] if net else [])}
            visible_frac = []
            for ti, (stem, xyz, sp) in enumerate(clouds):
                sensor = build_regime(reg, rm, ex)
                sensor.rng_seed = args.seed + ti
                vis = observe(xyz, sensor, spacing=sp)
                if len(vis) < 4:
                    continue
                visible_frac.append(len(vis) / len(xyz))
                centre = xyz.mean(0)
                s = float(np.abs(xyz - centre).max())
                part_n = (vis - centre) / s
                ref_pts = _resample(xyz, n_out, np.random.default_rng(args.seed + ti))
                ref = structure(ref_pts)

                preds = {}
                for name, fn in methods.items():
                    p = np.asarray(fn(_resample(part_n, 1024, np.random.default_rng(ti)),
                                      n_out, seed=args.seed + ti), dtype=np.float64)
                    preds[name] = p * s + centre
                if net is not None:
                    with torch.no_grad():
                        q = _resample(part_n, 1024, np.random.default_rng(ti))
                        _, fine = net(torch.from_numpy(q.astype(np.float32)).unsqueeze(0))
                    preds["network"] = fine[0].numpy().astype(np.float64) * s + centre

                for name, pred in preds.items():
                    with torch.no_grad():
                        cd = float(chamfer_fast(
                            torch.from_numpy(pred.astype(np.float32)).unsqueeze(0),
                            torch.from_numpy(ref_pts.astype(np.float32)).unsqueeze(0),
                            squared=False)[0]) / 2.0
                    st = structure(pred)
                    rows[name]["cd"].append(cd)
                    for k in STRUCT_KEYS:
                        rows[name][k].append(abs(rel_err(getattr(st, k), getattr(ref, k))))

            present = [n for n in rows if rows[n]["cd"]]
            if len(present) < 3:
                continue
            cd = [float(np.mean(rows[n]["cd"])) for n in present]
            entry = {
                "res_mult": rm, "extinction": ex, "n_out": n_out, "regime": reg,
                "visible_frac": float(np.mean(visible_frac)),
                "methods": present,
                "cd": {n: c for n, c in zip(present, cd)},
                "best_by_cd": present[int(np.argmin(cd))],
            }
            for k in STRUCT_KEYS:
                vals = [float(np.mean(rows[n][k])) for n in present]
                entry[f"mae_{k}"] = {n: v for n, v in zip(present, vals)}
                entry[f"tau_cd_vs_{k}"] = kendall_tau(cd, vals)
                entry[f"best_by_{k}"] = present[int(np.argmin(vals))]
            results.append(entry)
            print(f"  [{gi + 1}/{len(grid)}] {reg} res_mult={rm} ext={ex} "
                  f"visible={entry['visible_frac']:.2f} "
                  f"best_cd={entry['best_by_cd']} "
                  f"best_vol={entry['best_by_crown_volume_hull']} "
                  f"tau_vol={entry['tau_cd_vs_crown_volume_hull']:+.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "n_trees": len(clouds), "results": results}, f,
                  indent=1)

    # ---------------------------------------------------------------- stability
    print("\n=== is the conclusion stable across the sweep? ===", flush=True)
    for reg in args.regimes:
        sel = [r for r in results if r["regime"] == reg]
        if not sel:
            continue
        taus = [r["tau_cd_vs_crown_volume_hull"] for r in sel]
        cd_winners = {r["best_by_cd"] for r in sel}
        vol_winners = {r["best_by_crown_volume_hull"] for r in sel}
        disagree = sum(r["best_by_cd"] != r["best_by_crown_volume_hull"] for r in sel)
        print(f"  {reg}: {len(sel)} settings", flush=True)
        print(f"    Kendall tau (CD vs crown volume): min {min(taus):+.2f} "
              f"median {float(np.median(taus)):+.2f} max {max(taus):+.2f}", flush=True)
        print(f"    best by Chamfer:      {sorted(cd_winners)}", flush=True)
        print(f"    best by crown volume: {sorted(vol_winners)}", flush=True)
        print(f"    settings where the two disagree: {disagree}/{len(sel)}", flush=True)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
