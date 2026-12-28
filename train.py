"""Train the completion network.

Validation is on the held-out plot areas of the same benchmark split, and the
checkpoint kept is the one with the best validation Chamfer, not the last.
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
import crowncomplete.models as M                                      # noqa: E402
from crowncomplete.chamfer_c import chamfer_fast                      # noqa: E402
from crowncomplete.models import CrownNet, count_parameters           # noqa: E402

M.chamfer = chamfer_fast          # the C kernel is 15x faster and gradient-identical


def load(path, regimes=None):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    partial, complete = z["partial"], z["complete"]
    if regimes:
        keep = np.array([i for i, m in enumerate(meta) if m["regime"] in regimes])
        partial, complete = partial[keep], complete[keep]
        meta = [meta[i] for i in keep]
    return partial, complete, meta


def run_val(net, partial, complete, batch=16):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(partial), batch):
            p = torch.from_numpy(partial[s:s + batch])
            c = torch.from_numpy(complete[s:s + batch])
            _, fine = net(p)
            tot += float(chamfer_fast(fine, c).sum())
            n += len(p)
    net.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--out", default="results/model")
    ap.add_argument("--regimes", nargs="+", default=None,
                    help="train on a subset of acquisition regimes")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--n-coarse", type=int, default=128)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    tr_p, tr_c, tr_m = load(os.path.join(args.data, "train.npz"), args.regimes)
    va_p, va_c, va_m = load(os.path.join(args.data, "val.npz"), args.regimes)
    print(f"train {len(tr_p)} samples, val {len(va_p)} samples", flush=True)

    net = CrownNet(latent=args.latent, n_coarse=args.n_coarse, grid_size=args.grid,
                   width=args.width)
    print(f"parameters {count_parameters(net):,}, fine output {net.n_fine}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    rng = np.random.default_rng(args.seed)
    best, best_epoch, history = float("inf"), -1, []
    t_start = time.time()

    for ep in range(args.epochs):
        order = rng.permutation(len(tr_p))
        run, steps = 0.0, 0
        t0 = time.time()
        for s in range(0, len(order) - args.batch + 1, args.batch):
            idx = order[s:s + args.batch]
            p = torch.from_numpy(tr_p[idx])
            c = torch.from_numpy(tr_c[idx])
            opt.zero_grad()
            loss, _ = net.loss(p, c, alpha=args.alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            run += float(loss.detach())
            steps += 1
        sched.step()
        v = run_val(net, va_p, va_c, batch=args.batch)
        history.append({"epoch": ep, "train": run / max(steps, 1), "val": v,
                        "lr": sched.get_last_lr()[0], "seconds": time.time() - t0})
        tag = ""
        if v < best:
            best, best_epoch = v, ep
            torch.save({"state": net.state_dict(), "args": vars(args),
                        "epoch": ep, "val": v}, os.path.join(args.out, "best.pt"))
            tag = "  *"
        print(f"  epoch {ep:3d}  train {run / max(steps, 1):.6f}  val {v:.6f}"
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
