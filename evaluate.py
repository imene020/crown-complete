"""Score every completion method on Chamfer distance and on structural recovery, and
ask whether the two agree about which method is better.

The question that matters to anyone using these clouds is not how close the points are
on average, it is whether the crown volume, height and vertical profile come out right.
This script measures both and reports the rank correlation between them.

Two methodological points, both of which change the numbers
-----------------------------------------------------------
1. Voxel volume, gap fraction and point-density-sensitive metrics depend on how many
   points a cloud has. A completion returns a fixed budget, so the reference is the
   complete cloud resampled to that same budget, not the full 32k cloud. The difference
   between the two is reported as `budget_bias` so the size of the effect is visible.
2. Every method sees the same samples, so all comparisons are paired and the confidence
   intervals are on paired differences.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.baselines import REGISTRY, Retrieval, _resample     # noqa: E402
from crowncomplete.chamfer_c import chamfer_fast                       # noqa: E402
from crowncomplete.geometry import profile_distance, structure         # noqa: E402
from crowncomplete.models import CrownNet                              # noqa: E402

STRUCT_KEYS = ["height", "crown_area", "crown_volume_hull", "crown_volume_voxel",
               "crown_base", "gap_fraction"]


def load(path):
    z = np.load(path, allow_pickle=False)
    return z["partial"], z["complete"], z["scale"], json.loads(str(z["meta"]))


def denorm(xyz, scale):
    """Back to metres: the frame stored by prepare.py is (centre, s)."""
    return xyz * scale[3] + scale[:3]


def rel_err(pred, truth, floor=1e-6):
    return (pred - truth) / max(abs(truth), floor)


def bootstrap_ci(x, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def kendall_tau(a, b):
    """Rank correlation between two orderings of the same items, ties handled."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--model", default="results/model/best.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-out", type=int, default=2048)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="evaluate at most this many test samples per regime, 0 for all")
    ap.add_argument("--skip", nargs="*", default=[], help="methods to leave out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    te_p, te_c, te_s, te_m = load(os.path.join(args.data, "test.npz"))
    tr_p, tr_c, _, _ = load(os.path.join(args.data, "train.npz"))
    print(f"test {len(te_p)} samples, train pool {len(tr_p)}", flush=True)

    methods = {k: v for k, v in REGISTRY.items() if k not in args.skip}
    if "retrieval" not in args.skip:
        methods["retrieval"] = Retrieval(tr_p, tr_c)

    net = None
    if os.path.exists(args.model) and "network" not in args.skip:
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        a = ck["args"]
        net = CrownNet(latent=a["latent"], n_coarse=a["n_coarse"], grid_size=a["grid"],
                       width=a["width"])
        net.load_state_dict(ck["state"])
        net.eval()
        print(f"network loaded from epoch {ck['epoch']}, val {ck['val']:.6f}", flush=True)
    else:
        print(f"no network at {args.model}, baselines only", flush=True)

    # which samples to score
    by_regime = {}
    for i, m in enumerate(te_m):
        by_regime.setdefault(m["regime"], []).append(i)
    chosen = []
    for r, idx in by_regime.items():
        if args.max_samples and len(idx) > args.max_samples:
            idx = list(rng.choice(idx, args.max_samples, replace=False))
        chosen.extend(idx)
    chosen.sort()
    print(f"scoring {len(chosen)} samples across {len(by_regime)} regimes", flush=True)

    # network predictions in one batched pass
    net_pred = {}
    if net is not None:
        with torch.no_grad():
            for s in range(0, len(chosen), 32):
                idx = chosen[s:s + 32]
                _, fine = net(torch.from_numpy(te_p[idx]))
                for k, i in enumerate(idx):
                    net_pred[i] = fine[k].numpy().astype(np.float64)

    rows = []
    budget_bias = []
    for n_done, i in enumerate(chosen):
        meta = te_m[i]
        scale = te_s[i]
        complete_m = denorm(te_c[i].astype(np.float64), scale)
        # reference at the SAME point budget as a completion returns
        ref_pts = _resample(complete_m, args.n_out, np.random.default_rng(args.seed + i))
        ref = structure(ref_pts)
        # how much the budget itself costs, against the full cloud recorded in prepare
        budget_bias.append({
            "regime": meta["regime"],
            "height": rel_err(ref.height, meta["height"]),
            "crown_area": rel_err(ref.crown_area, meta["crown_area"]),
            "crown_volume_hull": rel_err(ref.crown_volume_hull, meta["crown_volume_hull"]),
            "crown_volume_voxel": rel_err(ref.crown_volume_voxel, meta["crown_volume_voxel"]),
        })

        partial_m = denorm(te_p[i].astype(np.float64), scale)
        preds = {}
        for name, fn in methods.items():
            preds[name] = denorm(
                np.asarray(fn(te_p[i].astype(np.float64), args.n_out, seed=args.seed + i),
                           dtype=np.float64), scale)
        if i in net_pred:
            preds["network"] = denorm(net_pred[i], scale)

        for name, pred in preds.items():
            with torch.no_grad():
                a = torch.from_numpy(pred.astype(np.float32)).unsqueeze(0)
                b = torch.from_numpy(ref_pts.astype(np.float32)).unsqueeze(0)
                cd_l1 = float(chamfer_fast(a, b, squared=False)[0]) / 2.0   # mean one-way
                cd_l2 = float(chamfer_fast(a, b, squared=True)[0])
            st = structure(pred)
            row = {"i": i, "method": name, "regime": meta["regime"],
                   "stem": meta["stem"], "rotation": meta["rotation"],
                   "n_visible": meta["n_visible"], "sparse": meta["sparse"],
                   "cd_l1": cd_l1, "cd_l2": cd_l2,
                   "profile_emd": profile_distance(st.profile, ref.profile)}
            for k in STRUCT_KEYS:
                row[k + "_err"] = getattr(st, k) - getattr(ref, k)
                # gap fraction is already a fraction in [0, 1], and its reference is
                # often near zero, so a relative error there is meaningless: an absolute
                # difference is the comparable quantity.
                row[k + "_rel"] = (row[k + "_err"] if k == "gap_fraction"
                                   else rel_err(getattr(st, k), getattr(ref, k)))
            rows.append(row)
        if (n_done + 1) % 50 == 0:
            print(f"  {n_done + 1}/{len(chosen)}", flush=True)

    with open(os.path.join(args.out, "per_sample.json"), "w") as f:
        json.dump(rows, f)

    # ------------------------------------------------------------------ aggregate
    regimes = sorted({r["regime"] for r in rows})
    names = sorted({r["method"] for r in rows})
    summary = {}
    for reg in regimes:
        summary[reg] = {}
        for name in names:
            sel = [r for r in rows if r["regime"] == reg and r["method"] == name]
            if not sel:
                continue
            entry = {"n": len(sel)}
            for key in ["cd_l1", "cd_l2", "profile_emd"]:
                v = [r[key] for r in sel]
                entry[key] = float(np.mean(v))
                entry[key + "_ci"] = bootstrap_ci(v, seed=args.seed)
            for k in STRUCT_KEYS:
                v = [r[k + "_rel"] for r in sel]
                entry[k + "_bias"] = float(np.mean(v))            # signed
                entry[k + "_mae"] = float(np.mean(np.abs(v)))     # magnitude
                entry[k + "_mae_ci"] = bootstrap_ci(np.abs(v), seed=args.seed)
            summary[reg][name] = entry

    # ------------------------------------------- do Chamfer and structure agree?
    ranking = {}
    for reg in regimes:
        present = [n for n in names if n in summary[reg]]
        if len(present) < 3:
            continue
        cd = [summary[reg][n]["cd_l1"] for n in present]
        block = {"methods": present,
                 "by_cd_l1": [present[j] for j in np.argsort(cd)]}
        for k in STRUCT_KEYS + ["profile_emd"]:
            key = "profile_emd" if k == "profile_emd" else k + "_mae"
            vals = [summary[reg][n][key] for n in present]
            block[f"tau_cd_vs_{k}"] = kendall_tau(cd, vals)
            block[f"by_{k}"] = [present[j] for j in np.argsort(vals)]
        ranking[reg] = block

    bb = {}
    for reg in regimes:
        sel = [b for b in budget_bias if b["regime"] == reg]
        bb[reg] = {k: float(np.mean([s[k] for s in sel]))
                   for k in ["height", "crown_area", "crown_volume_hull",
                             "crown_volume_voxel"]}

    # Does any completion beat doing nothing? Paired, per regime, with a CI on the
    # difference, because that is the question the whole experiment exists to answer.
    beats = {}
    for reg in regimes:
        base = {r["i"]: r for r in rows if r["regime"] == reg and r["method"] == "identity"}
        beats[reg] = {}
        for name in names:
            if name == "identity":
                continue
            sel = [r for r in rows if r["regime"] == reg and r["method"] == name
                   and r["i"] in base]
            if not sel:
                continue
            entry = {}
            for k in ["crown_volume_hull", "crown_area", "height"]:
                d = [abs(r[k + "_rel"]) - abs(base[r["i"]][k + "_rel"]) for r in sel]
                lo, hi = bootstrap_ci(d, seed=args.seed)
                entry[k] = {"mean_diff": float(np.mean(d)), "ci": [lo, hi],
                            "better": bool(hi < 0), "worse": bool(lo > 0),
                            "win_rate": float(np.mean([x < 0 for x in d]))}
            beats[reg][name] = entry

    out = {"n_samples": len(chosen), "n_rows": len(rows), "methods": names,
           "regimes": regimes, "summary": summary, "ranking": ranking,
           "budget_bias": bb, "beats_identity": beats, "args": vars(args)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ------------------------------------------------------------------- report
    for reg in regimes:
        print(f"\n=== {reg} ===", flush=True)
        print(f"  {'method':12s} {'CD L1 (m)':>10s} {'vol_hull':>10s} {'height':>9s} "
              f"{'area':>9s} {'profile':>9s}", flush=True)
        for name in sorted(summary[reg], key=lambda n: summary[reg][n]["cd_l1"]):
            e = summary[reg][name]
            print(f"  {name:12s} {e['cd_l1']:10.4f} {e['crown_volume_hull_mae']:10.3f} "
                  f"{e['height_mae']:9.3f} {e['crown_area_mae']:9.3f} "
                  f"{e['profile_emd']:9.4f}", flush=True)
        if reg in ranking:
            print(f"  rank agreement (Kendall tau, CD vs structure):", flush=True)
            for k in ["crown_volume_hull", "height", "crown_area", "profile_emd"]:
                print(f"    {k:20s} {ranking[reg][f'tau_cd_vs_{k}']:+.3f}", flush=True)
    print("\n=== does any completion beat doing nothing on crown volume? ===", flush=True)
    for reg in regimes:
        wins = [n for n, e in beats[reg].items()
                if e.get("crown_volume_hull", {}).get("better")]
        print(f"  {reg:14s} {', '.join(wins) if wins else 'none'}", flush=True)
    print(f"\nwrote {args.out}/summary.json and per_sample.json", flush=True)


if __name__ == "__main__":
    sys.exit(main())
