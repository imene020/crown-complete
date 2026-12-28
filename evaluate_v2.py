"""Score the input-preserving network against the baselines, paired.

The question is narrow and the answer has to be unambiguous: on the regimes where
completion is needed, does the network beat doing nothing on crown volume, and does it
beat it on Chamfer distance? Paired per sample, with a bootstrap interval on the
difference, because that is the only comparison that means anything here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.baselines import REGISTRY, Retrieval, _resample      # noqa: E402
from crowncomplete.chamfer_c import chamfer_fast                        # noqa: E402
from crowncomplete.geometry import profile_distance, structure          # noqa: E402
from crowncomplete.models_v2 import CrownNetV2                          # noqa: E402
from evaluate import STRUCT_KEYS, bootstrap_ci, denorm, rel_err         # noqa: E402


def load(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    vis = np.array([min(1.0, m["n_visible"] / max(m["n_full"], 1)) for m in meta],
                   dtype=np.float32)
    return z["partial"], z["complete"], z["scale"], meta, vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--model", default="results/model_v2/best.pt")
    ap.add_argument("--out", default="results/summary_v2.json")
    ap.add_argument("--regimes", nargs="+", default=["als_national", "als_hd", "tls1"])
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--n-out", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    te_p, te_c, te_s, te_m, te_v = load(os.path.join(args.data, "test.npz"))
    tr = np.load(os.path.join(args.data, "train.npz"), allow_pickle=False)

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    a = ck["args"]
    net = CrownNetV2(latent=a["latent"], width=a["width"], n_keep=a["n_keep"],
                     n_add=a["n_add"], grid_size=a["grid"])
    net.load_state_dict(ck["state"])
    net.eval()
    print(f"network from epoch {ck['epoch']}, val {ck['val']:.6f}", flush=True)

    methods = dict(REGISTRY)
    methods["retrieval"] = Retrieval(tr["partial"], tr["complete"])

    rows = []
    for reg in args.regimes:
        idx = [i for i, m in enumerate(te_m) if m["regime"] == reg]
        if args.max_samples and len(idx) > args.max_samples:
            idx = sorted(rng.choice(idx, args.max_samples, replace=False).tolist())
        print(f"[{reg}] {len(idx)} samples", flush=True)

        with torch.no_grad():
            preds_net = {}
            for s in range(0, len(idx), 32):
                blk = idx[s:s + 32]
                _, _, whole = net(torch.from_numpy(te_p[blk]),
                                  torch.from_numpy(te_v[blk]))
                for k, i in enumerate(blk):
                    preds_net[i] = whole[k].numpy().astype(np.float64)

        for n_done, i in enumerate(idx):
            scale = te_s[i]
            complete_m = denorm(te_c[i].astype(np.float64), scale)
            ref_pts = _resample(complete_m, args.n_out,
                                np.random.default_rng(args.seed + i))
            ref = structure(ref_pts)

            preds = {name: denorm(np.asarray(
                fn(te_p[i].astype(np.float64), args.n_out, seed=args.seed + i),
                dtype=np.float64), scale) for name, fn in methods.items()}
            preds["network_v2"] = denorm(preds_net[i], scale)

            for name, pred in preds.items():
                with torch.no_grad():
                    cd = float(chamfer_fast(
                        torch.from_numpy(pred.astype(np.float32)).unsqueeze(0),
                        torch.from_numpy(ref_pts.astype(np.float32)).unsqueeze(0),
                        squared=False)[0]) / 2.0
                st = structure(pred)
                row = {"i": i, "method": name, "regime": reg, "cd_l1": cd,
                       "profile_emd": profile_distance(st.profile, ref.profile)}
                for k in STRUCT_KEYS:
                    row[k + "_rel"] = (st.gap_fraction - ref.gap_fraction
                                       if k == "gap_fraction"
                                       else rel_err(getattr(st, k), getattr(ref, k)))
                rows.append(row)
            if (n_done + 1) % 50 == 0:
                print(f"  {n_done + 1}/{len(idx)}", flush=True)

    names = sorted({r["method"] for r in rows})
    out = {"regimes": args.regimes, "methods": names, "summary": {}, "vs_identity": {}}

    for reg in args.regimes:
        out["summary"][reg] = {}
        base = {r["i"]: r for r in rows if r["regime"] == reg
                and r["method"] == "identity"}
        for name in names:
            sel = [r for r in rows if r["regime"] == reg and r["method"] == name]
            if not sel:
                continue
            e = {"n": len(sel), "cd_l1": float(np.mean([r["cd_l1"] for r in sel])),
                 "profile_emd": float(np.mean([r["profile_emd"] for r in sel]))}
            for k in STRUCT_KEYS:
                v = [r[k + "_rel"] for r in sel]
                e[k + "_mae"] = float(np.mean(np.abs(v)))
                e[k + "_bias"] = float(np.mean(v))
            out["summary"][reg][name] = e

        out["vs_identity"][reg] = {}
        for name in names:
            if name == "identity":
                continue
            sel = [r for r in rows if r["regime"] == reg and r["method"] == name
                   and r["i"] in base]
            if not sel:
                continue
            entry = {}
            for k in ["cd_l1", "crown_volume_hull", "crown_area", "height"]:
                if k == "cd_l1":
                    d = [r["cd_l1"] - base[r["i"]]["cd_l1"] for r in sel]
                else:
                    d = [abs(r[k + "_rel"]) - abs(base[r["i"]][k + "_rel"]) for r in sel]
                lo, hi = bootstrap_ci(d, seed=args.seed)
                entry[k] = {"mean_diff": float(np.mean(d)), "ci": [lo, hi],
                            "better": bool(hi < 0), "worse": bool(lo > 0),
                            "win_rate": float(np.mean([x < 0 for x in d]))}
            out["vs_identity"][reg][name] = entry

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    for reg in args.regimes:
        print(f"\n=== {reg} ===", flush=True)
        d = out["summary"][reg]
        print(f"  {'method':12s} {'CD L1 (m)':>10s} {'vol MAE':>9s} {'vol bias':>9s} "
              f"{'area MAE':>9s} {'height MAE':>11s}", flush=True)
        for n in sorted(d, key=lambda n: d[n]["crown_volume_hull_mae"]):
            e = d[n]
            star = " <--" if n == "network_v2" else ""
            print(f"  {n:12s} {e['cd_l1']:10.4f} {e['crown_volume_hull_mae']:9.3f} "
                  f"{e['crown_volume_hull_bias']:+9.3f} {e['crown_area_mae']:9.3f} "
                  f"{e['height_mae']:11.3f}{star}", flush=True)
        v = out["vs_identity"][reg].get("network_v2")
        if v:
            print("  network_v2 against doing nothing, paired:", flush=True)
            for k, lab in [("cd_l1", "Chamfer"), ("crown_volume_hull", "crown volume"),
                           ("crown_area", "crown area"), ("height", "height")]:
                z = v[k]
                verdict = ("BETTER" if z["better"] else
                           "worse" if z["worse"] else "indistinguishable")
                print(f"    {lab:14s} {z['mean_diff']:+.4f} "
                      f"[{z['ci'][0]:+.4f},{z['ci'][1]:+.4f}] "
                      f"wins {z['win_rate'] * 100:.0f}%  {verdict}", flush=True)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
