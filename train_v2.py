"""Train the input-preserving completion network.

Scoped to the acquisition regimes where completion is actually needed. A ground survey
with one or more stations already recovers crown volume to within half a percent, so
training a completion model on those is training it to do nothing; the first design was
trained on a mixture that was four fifths of exactly that, and learned it. Sparse
samples are oversampled on top, because the gap to be closed is at the sparse end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.chamfer_c import chamfer_fast                       # noqa: E402
from crowncomplete.models import count_parameters                      # noqa: E402
from crowncomplete.models_v2 import CrownNetV2                         # noqa: E402


def load(path, regimes=None):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    keep = [i for i, m in enumerate(meta)
            if (regimes is None or m["regime"] in regimes)]
    partial = z["partial"][keep]
    complete = z["complete"][keep]
    meta = [meta[i] for i in keep]
    visible = np.array([min(1.0, m["n_visible"] / max(m["n_full"], 1)) for m in meta],
                       dtype=np.float32)
    return partial, complete, visible, meta


def run_val(net, partial, complete, visible, batch=16):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(partial), batch):
            p = torch.from_numpy(partial[s:s + batch])
            c = torch.from_numpy(complete[s:s + batch])
            v = torch.from_numpy(visible[s:s + batch])
            _, _, whole = net(p, v)
            tot += float(chamfer_fast(whole, c).sum())
            n += len(p)
    net.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--out", default="results/model_v2")
    ap.add_argument("--regimes", nargs="+",
                    default=["als_national", "als_hd", "tls1"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--n-keep", type=int, default=1024)
    ap.add_argument("--n-add", type=int, default=1024)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.5, help="weight on the shape term")
    ap.add_argument("--gamma", type=float, default=0.5,
                    help="weight on Chamfer of the predicted points alone")
    ap.add_argument("--sparse-boost", type=float, default=0.5,
                    help="exponent on 1/visible for oversampling sparse views")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    tr_p, tr_c, tr_v, tr_m = load(os.path.join(args.data, "train.npz"), args.regimes)
    va_p, va_c, va_v, va_m = load(os.path.join(args.data, "val.npz"), args.regimes)
    print(f"train {len(tr_p)} samples, val {len(va_p)}, regimes {args.regimes}",
          flush=True)
    print(f"visible fraction: min {tr_v.min():.4f} median {np.median(tr_v):.3f} "
          f"max {tr_v.max():.3f}", flush=True)

    weights = 1.0 / np.power(tr_v + 0.05, args.sparse_boost)
    weights = weights / weights.sum()

    net = CrownNetV2(latent=args.latent, width=args.width, n_keep=args.n_keep,
                     n_add=args.n_add, grid_size=args.grid)
    print(f"parameters {count_parameters(net):,}, output "
          f"{args.n_keep} kept + {args.n_add} predicted", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    rng = np.random.default_rng(args.seed)
    steps_per_epoch = max(1, len(tr_p) // args.batch)
    best, best_epoch, history = float("inf"), -1, []
    t_start = time.time()

    for ep in range(args.epochs):
        run, parts_sum, steps = 0.0, {}, 0
        t0 = time.time()
        for _ in range(steps_per_epoch):
            idx = rng.choice(len(tr_p), args.batch, replace=False, p=weights)
            p = torch.from_numpy(tr_p[idx])
            c = torch.from_numpy(tr_c[idx])
            v = torch.from_numpy(tr_v[idx])
            opt.zero_grad()
            loss, parts = net.loss(p, c, v, beta=args.beta, gamma=args.gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            run += float(loss.detach())
            for k, x in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + x
            steps += 1
        sched.step()
        val = run_val(net, va_p, va_c, va_v, batch=args.batch)
        avg = {k: x / steps for k, x in parts_sum.items()}
        history.append({"epoch": ep, "train": run / steps, "val": val,
                        **avg, "seconds": time.time() - t0})
        tag = ""
        if val < best:
            best, best_epoch = val, ep
            torch.save({"state": net.state_dict(), "args": vars(args),
                        "epoch": ep, "val": val}, os.path.join(args.out, "best.pt"))
            tag = "  *"
        print(f"  epoch {ep:3d}  train {run / steps:.5f}  val {val:.6f}  "
              f"cd {avg['cd']:.5f} add {avg['add']:.5f} shape {avg['shape']:.4f}"
              f"  {time.time() - t0:.0f}s{tag}", flush=True)

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump({"args": vars(args), "best_val": best, "best_epoch": best_epoch,
                   "minutes": (time.time() - t_start) / 60.0,
                   "n_train": len(tr_p), "n_val": len(va_p),
                   "parameters": count_parameters(net), "history": history}, f, indent=1)
    print(f"best val {best:.6f} at epoch {best_epoch}, "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
