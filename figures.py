"""Figures for the repository.

Static PNGs, so there is no hover layer and one colour mode. Identity is carried by
axis labels and direct value labels throughout, never by colour alone: the categorical
hues sit below 3:1 against a white surface, and the yellow-aqua pair is weak under
tritanopia, so colour here is decoration over an already-readable figure.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowncomplete.geometry import median_spacing, observe, structure   # noqa: E402
from prepare import REGIMES, recentre                                   # noqa: E402

# validated categorical slots, assigned in fixed order and never cycled
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
          "#ec4647"]
# ordinal ramp, one hue, light end clears 2:1 on white
ORDINAL = ["#84b9f3", "#338ced", "#2370cd", "#0f4a96"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

REGIME_ORDER = ["als_national", "als_hd", "tls1", "tls2", "tls4"]
REGIME_LABEL = {"als_national": "airborne\n10 pts/m²", "als_hd": "airborne\n200 pts/m²",
                "tls1": "ground\n1 station", "tls2": "ground\n2 stations",
                "tls4": "ground\n4 stations"}
METRIC_LABEL = {"height": "height", "crown_area": "crown area",
                "crown_volume_hull": "crown volume", "crown_base": "crown base",
                "crown_volume_voxel": "voxel volume", "gap_fraction": "gap fraction"}


def style(ax, grid_axis="y"):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=1.0)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    return ax


# ------------------------------------------------------------------ 1. occlusion

def fig_occlusion(data_dir, out, seed=0):
    files = sorted(glob.glob(os.path.join(data_dir, "test", "*.npy")))
    if not files:
        return False
    # a tree with a decent crown, so the shadowing is visible
    pick, best = None, -1
    for f in files[:60]:
        xyz = recentre(np.load(f).astype(np.float64))
        st = structure(xyz)
        if st.crown_area > best and len(xyz) > 20000:
            pick, best = xyz, st.crown_area
    if pick is None:
        return False
    sp = median_spacing(pick)

    panels = [("full cloud", None)] + [(REGIME_LABEL[r].replace("\n", " "), r)
                                       for r in REGIME_ORDER]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.0), sharey=True)
    for ax, (title, reg) in zip(axes, panels):
        if reg is None:
            pts, frac = pick, 1.0
        else:
            sensor = REGIMES[reg](4.0)
            sensor.rng_seed = seed
            pts = observe(pick, sensor, spacing=sp)
            frac = len(pts) / len(pick)
        ax.scatter(pts[:, 0], pts[:, 2], s=0.6, c=SERIES[0], linewidths=0, alpha=0.55)
        ax.set_title(f"{title}\n{len(pts):,} pts · {frac * 100:.0f}%",
                     fontsize=9, color=INK, pad=8)
        ax.set_aspect("equal")
        style(ax, grid_axis="both")
        ax.set_xlabel("x (m)", fontsize=8, color=INK2)
    axes[0].set_ylabel("height above base (m)", fontsize=9, color=INK)
    fig.suptitle("What each acquisition geometry records, same tree, viewed from the side",
                 fontsize=11, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# ------------------------------------------------------- 2. the cost of occlusion

def fig_bias(summary, out, method="identity"):
    keys = ["height", "crown_area", "crown_volume_hull"]
    regimes = [r for r in REGIME_ORDER if r in summary["summary"]]
    if not regimes:
        return False
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.26
    xs = np.arange(len(regimes))
    for j, k in enumerate(keys):
        vals = [summary["summary"][r].get(method, {}).get(k + "_bias", np.nan) * 100
                for r in regimes]
        pos = xs + (j - 1) * w
        ax.bar(pos, vals, width=w - 0.03, color=SERIES[j], zorder=3,
               label=METRIC_LABEL[k])
        for p, v in zip(pos, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:+.0f}", (p, v), ha="center",
                            va="top" if v < 0 else "bottom",
                            xytext=(0, -11 if v < 0 else 3),
                            textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(0, color=INK, linewidth=1.2, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([REGIME_LABEL[r] for r in regimes], fontsize=9, color=INK)
    ax.set_ylabel("error in the recorded cloud (%)", fontsize=10, color=INK)
    ax.set_title("What occlusion costs before any completion is attempted",
                 fontsize=12, color=INK, pad=12)
    style(ax)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=3)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# ------------------------------------------------------------- 3. rank disagreement

def build_ranking(summary):
    """Derive the by-criterion orderings from a summary that has no ranking block."""
    from evaluate import kendall_tau
    out = {}
    for reg, d in summary["summary"].items():
        present = sorted(d)
        if len(present) < 3:
            continue
        cd = [d[n]["cd_l1"] for n in present]
        blk = {"methods": present,
               "by_cd_l1": [present[j] for j in np.argsort(cd)]}
        for k in ["height", "crown_area", "crown_volume_hull", "crown_base",
                  "crown_volume_voxel", "gap_fraction"]:
            key = k + "_mae"
            if key not in d[present[0]]:
                continue
            vals = [d[n][key] for n in present]
            blk[f"tau_cd_vs_{k}"] = kendall_tau(cd, vals)
            blk[f"by_{k}"] = [present[j] for j in np.argsort(vals)]
        vals = [d[n]["profile_emd"] for n in present]
        blk["tau_cd_vs_profile_emd"] = kendall_tau(cd, vals)
        blk["by_profile_emd"] = [present[j] for j in np.argsort(vals)]
        out[reg] = blk
    return out


def fig_ranking(summary, out, structural="crown_volume_hull"):
    """A slopegraph: order by Chamfer on the left, by structural error on the right.

    Identity is on the labels at both ends, so this figure needs no colour to be read;
    the hue only marks which methods change rank.
    """
    regimes = [r for r in REGIME_ORDER if r in summary.get("ranking", {})]
    if not regimes:
        return False
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.3 * len(regimes), 5.4))
    if len(regimes) == 1:
        axes = [axes]
    for ax, reg in zip(axes, regimes):
        blk = summary["ranking"][reg]
        left, right = blk["by_cd_l1"], blk[f"by_{structural}"]
        n = len(left)
        for name in left:
            a, b = left.index(name), right.index(name)
            moved = a != b
            ax.plot([0, 1], [a, b], color=SERIES[7] if moved else GRID,
                    linewidth=2.0 if moved else 1.4, zorder=3 if moved else 2,
                    solid_capstyle="round")
            ax.plot([0, 1], [a, b], marker="o", markersize=8, linestyle="none",
                    color=SERIES[7] if moved else INK2, zorder=4,
                    markeredgecolor="white", markeredgewidth=2)
            ax.annotate(name, (0, a), xytext=(-8, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=9,
                        color=INK if moved else INK2)
            ax.annotate(name, (1, b), xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=9,
                        color=INK if moved else INK2)
        tau = blk.get(f"tau_cd_vs_{structural}", float("nan"))
        ax.set_title(f"{REGIME_LABEL[reg].replace(chr(10), ' ')}\n"
                     f"Kendall tau = {tau:+.2f}", fontsize=10, color=INK, pad=10)
        ax.set_xlim(-0.75, 1.75)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["by Chamfer", f"by {METRIC_LABEL[structural]}"],
                           fontsize=9, color=INK)
        ax.set_yticks([])
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_facecolor("white")
    axes[0].set_ylabel("better  →  worse", fontsize=9, color=INK2)
    fig.suptitle("In the sparsest survey the two criteria pick different winners: "
                 "Chamfer says do nothing, crown volume says the network",
                 fontsize=12, color=INK, y=1.00)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# --------------------------------------------------------------- 4. method scores

def fig_methods(summary, out, regimes=("als_national", "tls1")):
    regimes = [r for r in regimes if r in summary["summary"]]
    if not regimes:
        return False
    panels = [("cd_l1", "Chamfer distance (m)"),
              ("crown_volume_hull_mae", "crown volume error (relative)")]
    fig, axes = plt.subplots(len(regimes), 2, figsize=(11, 3.4 * len(regimes)),
                             squeeze=False)
    # decide the scale once per column, so the rows can be compared against each other
    col_log, col_range = {}, {}
    for j, (key, _) in enumerate(panels):
        vals = [summary["summary"][r][n][key] for r in regimes
                for n in summary["summary"][r]]
        finite = [v for v in vals if np.isfinite(v) and v > 0]
        col_log[j] = bool(finite) and max(finite) / min(finite) > 20
        col_range[j] = (min(finite) if finite else 1e-3, max(finite) if finite else 1.0)

    for i, reg in enumerate(regimes):
        names = sorted(summary["summary"][reg],
                       key=lambda n: summary["summary"][reg][n]["cd_l1"])
        for j, (key, label) in enumerate(panels):
            ax = axes[i][j]
            vals = [summary["summary"][reg][n][key] for n in names]
            colors = [SERIES[k % len(SERIES)] for k in range(len(names))]
            # the volume errors span two orders of magnitude, so a linear axis lets the
            # worst method flatten every difference that matters
            log = col_log[j]
            lo_all, hi_all = col_range[j]
            floor = lo_all / 3.0 if log else 0.0
            bars = ax.bar(np.arange(len(names)), vals, width=0.68, color=colors,
                          zorder=3, bottom=floor if log else 0.0)
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, max(v, floor)),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=8, color=INK)
            ax.set_xticks(np.arange(len(names)))
            ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9, color=INK)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(floor, hi_all * 3.0)
                ax.set_ylabel(label + ", log scale", fontsize=9, color=INK)
            else:
                ax.set_ylim(0, hi_all * 1.18)
                ax.set_ylabel(label, fontsize=9, color=INK)
            ax.set_title(f"{REGIME_LABEL[reg].replace(chr(10), ' ')}", fontsize=10,
                         color=INK2, pad=8)
            style(ax)
    fig.suptitle("Every method, scored both ways (lower is better in both panels)",
                 fontsize=12, color=INK, y=1.00)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# -------------------------------------------------------------- 5. training curve

def fig_training(history_path, out):
    if not os.path.exists(history_path):
        return False
    with open(history_path) as f:
        h = json.load(f)
    ep = [r["epoch"] for r in h["history"]]
    tr = [r["train"] for r in h["history"]]
    va = [r["val"] for r in h["history"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(ep, tr, color=SERIES[0], linewidth=2.0)
    ax.plot(ep, va, color=SERIES[1], linewidth=2.0)
    ax.annotate("train", (ep[-1], tr[-1]), xytext=(8, 0), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.annotate("validation", (ep[-1], va[-1]), xytext=(8, 0),
                textcoords="offset points", color=INK, fontsize=9, va="center")
    be = h.get("best_epoch", -1)
    if be >= 0:
        ax.plot([be], [h["best_val"]], marker="o", markersize=9, color=SERIES[1],
                markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax.annotate(f"best {h['best_val']:.5f}", (be, h["best_val"]),
                    xytext=(0, -16), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("epoch", fontsize=10, color=INK)
    ax.set_ylabel("Chamfer loss (normalised units)", fontsize=10, color=INK)
    ax.set_title(f"Training, {h['parameters']:,} parameters, "
                 f"{h['minutes']:.0f} minutes on two CPU cores",
                 fontsize=11, color=INK, pad=12)
    ax.set_xlim(min(ep), max(ep) + max(2, 0.12 * (max(ep) - min(ep) + 1)))
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# ------------------------------------------------------------------ 6. sensitivity

def fig_sensitivity(path, out, structural="crown_volume_hull"):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        s = json.load(f)
    res = s["results"]
    if not res:
        return False
    regimes = sorted({r["regime"] for r in res}, key=lambda r: REGIME_ORDER.index(r)
                     if r in REGIME_ORDER else 99)
    exts = sorted({r["extinction"] for r in res})
    fig, axes = plt.subplots(1, len(regimes), figsize=(5.2 * len(regimes), 4.4),
                             squeeze=False)
    for ax, reg in zip(axes[0], regimes):
        ends = []
        for j, ex in enumerate(exts):
            sel = sorted([r for r in res if r["regime"] == reg
                          and r["extinction"] == ex], key=lambda r: r["res_mult"])
            if not sel:
                continue
            x = [r["res_mult"] for r in sel]
            y = [r[f"tau_cd_vs_{structural}"] for r in sel]
            c = ORDINAL[min(j, len(ORDINAL) - 1)]
            ax.plot(x, y, color=c, linewidth=2.0, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.6, zorder=3)
            ends.append([x[-1], y[-1], f"ext {ex:g}", c])
        # push end labels apart so they do not overprint each other
        ends.sort(key=lambda e: e[1])
        min_gap = 0.085
        for k in range(1, len(ends)):
            if ends[k][1] - ends[k - 1][1] < min_gap:
                ends[k][1] = ends[k - 1][1] + min_gap
        for x_end, y_lab, label, c in ends:
            ax.annotate(label, (x_end, y_lab), xytext=(9, 0),
                        textcoords="offset points", fontsize=8, color=c,
                        va="center", fontweight="demi")
        ax.axhline(0, color=INK, linewidth=1.2, zorder=4)
        ax.axhline(1, color=GRID, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["res_mult"] for r in res}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("angular bin, multiples of point spacing", fontsize=9, color=INK)
        ax.set_ylabel(f"Kendall tau, Chamfer vs {METRIC_LABEL[structural]}",
                      fontsize=9, color=INK)
        ax.set_ylim(-1.05, 1.25)
        ax.set_title(REGIME_LABEL.get(reg, reg).replace("\n", " "), fontsize=10,
                     color=INK2, pad=8)
        style(ax)
    fig.suptitle("The two criteria agree less the less of the tree you recorded, "
                 "at every sensor setting swept",
                 fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wytham")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    r = args.results

    # prefer the second-design results when they exist: they carry the working network
    summary = None
    for name in ("summary_v2.json", "summary.json"):
        sp = os.path.join(r, name)
        if os.path.exists(sp):
            with open(sp) as f:
                summary = json.load(f)
            if "ranking" not in summary:
                summary["ranking"] = build_ranking(summary)
            print(f"using {name}")
            break
    bias_summary = summary
    bp = os.path.join(r, "summary.json")
    if os.path.exists(bp):
        with open(bp) as f:
            bs = json.load(f)
        if "budget_bias" in bs:
            bias_summary = bs

    made = []
    if fig_occlusion(args.data, os.path.join(r, "occlusion.png")):
        made.append("occlusion.png")
    hist = os.path.join(r, "model_v2", "history.json")
    if not os.path.exists(hist):
        hist = os.path.join(r, "model", "history.json")
    if fig_training(hist, os.path.join(r, "training.png")):
        made.append("training.png")
    if summary:
        if fig_bias(bias_summary, os.path.join(r, "bias.png")):
            made.append("bias.png")
        if fig_ranking(summary, os.path.join(r, "ranking.png")):
            made.append("ranking.png")
        if fig_methods(summary, os.path.join(r, "methods.png")):
            made.append("methods.png")
    if fig_sensitivity(os.path.join(r, "sensitivity.json"),
                       os.path.join(r, "sensitivity.png")):
        made.append("sensitivity.png")
    print("wrote: " + ", ".join(made) if made else "nothing to plot yet")


if __name__ == "__main__":
    sys.exit(main())
