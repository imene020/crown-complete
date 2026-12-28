# crown-complete

Completing occluded tree crowns in LiDAR point clouds, and measuring whether the
completion recovers the quantities anyone downstream actually uses.

No single survey sees a whole tree. Airborne LiDAR looks down and records the top of
the crown while the trunk and the lower canopy fall in its shadow. A ground scanner
sees the trunk and the near side and loses the far side and the upper crown. The
registered multi-scan clouds used as ground truth in this repository cost a day of
fieldwork per plot and do not scale to a city.

So the practical question for anyone mapping urban or peri-urban vegetation is: given
the partial cloud a survey can afford, how wrong are the numbers you report, and does
completing the cloud first make them right?

The completion literature answers a narrower question. It scores methods on Chamfer
distance, the mean distance from each predicted point to the nearest real one.

Measured properly, on real trees, the answers are:

- **At the density of France's national LiDAR coverage, crown volume comes out 31% low**
  and voxel volume 76% low. At any denser acquisition, including a single ground
  scanner, occlusion costs under 2%.
- **A completion network recovers 86% of that**, cutting the crown-volume error from
  −31.2% to −4.5% and beating doing nothing on 80% of trees, with six non-learned
  baselines beaten on every structural measure.
- **Chamfer distance says that network is worse**, and would have led you to discard it.
  The method that adds no points can never be beaten on Chamfer, so the metric cannot
  reward a correct completion, only penalise an incorrect one.

The last point is the one worth carrying away. In the sparse regime the field's default
metric is not a conservative choice, it is the wrong one.

---

## What is here

| | |
|---|---|
| `crowncomplete/geometry.py` | a single-return LiDAR visibility model and the structural metrics |
| `crowncomplete/models.py` | a PointNet encoder and a folding decoder, written out, no point-cloud library |
| `crowncomplete/_chamfer.c` | a C nearest-neighbour kernel for the Chamfer distance |
| `crowncomplete/chamfer_c.py` | its PyTorch autograd wrapper |
| `crowncomplete/baselines.py` | six non-learned completions, built to be hard to beat |
| `fetch_data.py` | streams the trees out of a 15 GB remote archive without downloading it |
| `prepare.py` | builds the occluded/complete pairs |
| `train.py`, `evaluate.py`, `sensitivity.py`, `figures.py` | the experiment |
| `tests/` | 53 tests |

---

## The data

785 individually segmented tree point clouds, 22.0 million points, from the benchmark
published with:

> Cherlet, W., Dayal, K., Chen, S., Cooper, Z., Disney, M., Hanzl, A., Levick, S.,
> Nightingale, J., Origo, N., Senf, C., Soenens, L., Terryn, L., Van den Broeck,
> W.A.J., Calders, K. (2026). Benchmarking tree instance segmentation of terrestrial
> laser scanning point clouds. *ISPRS Journal of Photogrammetry and Remote Sensing*
> 231, 230–247. [doi:10.1016/j.isprsjprs.2025.10.033](https://doi.org/10.1016/j.isprsjprs.2025.10.033)

Data: [doi:10.5281/zenodo.16875688](https://doi.org/10.5281/zenodo.16875688), CC BY 4.0.
It is not redistributed here; `fetch_data.py` retrieves it and `data/` is gitignored.

The plot is **Wytham Woods**: a UK deciduous temperate woodland, scanned leaf-off in
winter with RIEGL VZ-series instruments, segmented by nine operators with a
single-operator quality-control pass. The benchmark's own train, validation and test
plot areas are kept.

**Say plainly what this is and is not.** These are forest trees in a closed canopy, not
open-grown street trees, and the scan is leaf-off, so the crowns here are branch
structure without foliage. Occlusion in a leaf-on urban canopy is heavier than what is
measured below. The median tree is 10.5 m tall with a 15.6 m² crown; the sample runs
from 2.1 m saplings to 20 m canopy trees.

Two practical notes that affect the numbers:

- The archive is 15 GB and the machine this was built on had 4 GB free. `fetch_data.py`
  reads the zip's central directory over HTTP range requests and pulls only the members
  it keeps, decimating each tree to 32,768 points as it arrives. Nothing is ever stored
  whole.
- The first pass capped members at 15 MB, which silently excluded 46 large canopy trees.
  That is a selection bias toward understorey stems, and exactly the trees a city cares
  about most. A second pass went back for them. `rebuild_manifest.py` records both.

---

## The sensor model

Occlusion is simulated, not approximated by random dropout, because random dropout
produces a uniformly thinned cloud and a real survey produces a one-sided, depth-ordered
one. The two make completion a different problem.

Points are binned in the scanner's angular frame. The nearest return in a bin sets the
depth of the leading surface, and a point `dr` metres behind it survives with
probability `exp(-extinction · dr)`. With `extinction=None` the surface is perfectly
opaque, which is right for a wall and wrong for a crown.

![What each geometry records](results/occlusion.png)

Five regimes, chosen to match real survey budgets:

| regime | geometry | note |
|---|---|---|
| `als_national` | airborne, 10 pts/m² | the density of the IGN LiDAR HD national coverage |
| `als_hd` | airborne, 200 pts/m² | a UAV or dedicated high-density campaign |
| `tls1` | one ground station at 10 m | the cheap field survey |
| `tls2`, `tls4` | two and four stations | what a careful survey costs |

### Two parameters that are not identified by the data

`res_mult`, the angular bin size, and `extinction`, how far a beam penetrates foliage,
cannot be fitted from these clouds: the dataset records no scan positions. They are
calibrated against synthetic geometry — a closed opaque shell must shadow its own far
side — and then **swept**, because a conclusion that moved with them would be an
artefact. See `sensitivity.py` and the sweep figure below.

### A mistake worth recording

The angular bin is sized as a multiple of each cloud's own median point spacing. A
fixed bin in metres looks more principled, since a real scanner has a fixed angular
resolution, and it is wrong here: the retained fraction then depends on how densely the
reference cloud happened to be sampled. The same tree thinned from 32,768 to 2,000
points moved from 56% retention to 77%. With the bin tracking spacing the same test
gives 57.4% and 56.5%. Because the references are decimated to a fixed budget, only the
spacing-tracking form keeps occlusion a property of the geometry rather than of the
sampling, and the sparse airborne and dense terrestrial regimes stay comparable.

`tests/test_geometry.py::test_retention_does_not_change_when_the_cloud_is_decimated`
fails if this comes back.

---

## The model

A PointNet encoder and a folding decoder, both written out in `crowncomplete/models.py`
with no dependency on any point-cloud library. 717,059 parameters, 2,048 points in and
2,048 out.

The encoder applies a shared per-point MLP, pools it symmetrically to a global
descriptor, concatenates that back onto every point and pools again, so each point is
represented in the context of the whole cloud. The decoder predicts a coarse point set
and then folds a 2-D grid around each coarse point, which keeps the output surface-like
and keeps the parameter count independent of the output size.

### A C kernel, because the loss was the bottleneck

Chamfer distance was 87% of the training step. PyTorch builds the whole `(B, N, M)`
distance matrix and reduces it, so for a batch of 8 at 2,048 × 2,048 it writes and reads
134 MB to do 100 MFLOP of work: it is memory-bound, not compute-bound.

`_chamfer.c` finds both directions in one pass with nothing larger than the inputs ever
written. The gradient of a nearest-neighbour squared distance is `2(a − b_nearest)`, so
once the indices are known the backward pass is a gather and a scatter.

| | Chamfer, batch 8, 2048 × 2048 | full training step |
|---|---|---|
| PyTorch | 0.393 s | 0.83 s |
| C kernel | **0.027 s** | **0.146 s** |

Verification is a two-step chain, because `gradcheck` cannot be run against a
single-precision kernel in double precision and a failure there would mean nothing:

1. the pure-PyTorch reference passes `torch.autograd.gradcheck` in float64;
2. the C kernel's gradient matches that reference to **1e-9** at training sizes.

Finite differences agree to 0.7% where no nearest-neighbour assignment changes under the
perturbation. Where one does, Chamfer has a kink and a central difference is meaningless
there; `tests/test_chamfer.py` separates the two cases rather than loosening a tolerance
until it passes.

---

## Baselines

A learned model is only interesting against what you can do without one, so these are
built to be hard to beat. Two exploit real biology: a crown is roughly symmetric about
its trunk, so reflecting or rotating what was seen is a good guess.

| | |
|---|---|
| `identity` | no completion. The floor every method must clear |
| `mirror` | reflect through the vertical plane facing the seen side |
| `rotational` | union of the seen points rotated about the trunk axis |
| `hull_fill` | sample inside the convex hull of what was seen |
| `voxel_close` | morphological closing on the occupancy grid |
| `retrieval` | the complete cloud of the nearest-looking training tree |

`retrieval` is the one that tends to embarrass learned completion, because copying a
real tree guarantees realistic local statistics. It is reported on equal terms.

---

## Metrics

Chamfer distance, in metres, and the structural descriptors a forest or urban-greening
team reports: height, crown base height, crown projected area, crown volume by convex
hull and by voxel occupancy, the normalised vertical profile, and a gap-fraction proxy.

**One methodological point that changes the numbers.** Voxel volume and gap fraction
depend on how many points a cloud has. A completion returns a fixed budget, so the
reference is the complete cloud resampled to that same budget, not the full 32,768-point
cloud. The difference between the two is reported as `budget_bias` so the size of the
effect is visible rather than buried. Every method sees the same samples, so all
comparisons are paired.

---

## Results

1,798 test samples, 180 trees, five acquisition regimes, seven methods, every method
scored on the same samples so all comparisons are paired. Full tables in
`results/summary.json`.

### The whole cost of occlusion sits in one regime

![What occlusion costs](results/bias.png)

Signed error in the recorded cloud, before any completion:

| regime | height | crown area | crown volume (hull) | crown volume (voxel) |
|---|---|---|---|---|
| airborne, 10 pts/m² | −2.5% | **−22.6%** | **−31.2%** | **−75.5%** |
| airborne, 200 pts/m² | −1.3% | −0.8% | −1.5% | −2.5% |
| ground, 1 station | +0.6% | −0.3% | −0.4% | −1.8% |
| ground, 2 stations | 0.0% | 0.0% | +0.7% | −0.1% |
| ground, 4 stations | +0.2% | 0.0% | −0.5% | 0.0% |

**One ground station is as good as four**, and a dense airborne survey is as good as
either, for hull-based structure on leaf-off trees. Everything that goes wrong goes
wrong at 10 points per square metre, which is the density of the IGN LiDAR HD national
coverage: about 1% of a tree's points, the crown top only, the trunk essentially absent.

This is a statement about leaf-off branch structure and about metrics built on extreme
points. A convex hull is fixed by its extremes, and thinning a cloud keeps them. In a
leaf-on canopy, and for metrics that depend on interior density rather than the
outline, the picture will be worse.

### A completion network recovers most of it, in the regime that needs it

The network keeps every observed point and predicts only the missing part, and it is
told what fraction of the tree it can see. On the sparse airborne regime, 358 test
samples, paired tree by tree against doing nothing:

| | crown volume error |
|---|---|
| doing nothing | **−31.2%** |
| **the network** | **−4.5%** |

**86% of the volume that occlusion destroys is recovered.** The paired differences,
with 95% bootstrap intervals:

| | difference | 95% interval | wins | verdict |
|---|---|---|---|---|
| crown volume | **−0.117** | [−0.142, −0.086] | **80%** | **better** |
| crown area | **−0.104** | [−0.118, −0.088] | **82%** | **better** |
| height | −0.011 | [−0.017, −0.004] | 53% | better |
| Chamfer distance | +0.033 | [+0.029, +0.037] | 19% | **worse** |

It beats all six non-learned baselines on crown volume, crown area and height. The
nearest baseline on crown volume is `hull_fill` at 0.353 against the network's 0.235.

### Where it must not be used, and the measurements that say so

On every denser acquisition the network is **worse than doing nothing on everything**:

| regime | crown volume, paired difference | verdict |
|---|---|---|
| airborne 200 pts/m² | +0.134 [+0.094, +0.183] | worse |
| ground, 1 station | +0.177 [+0.136, +0.227] | worse |
| ground, 2 stations | +0.167 [+0.127, +0.217] | worse |
| ground, 4 stations | +0.156 [+0.114, +0.207] | worse |

That is the correct outcome rather than a defect. Where a survey already records most
of a tree, occlusion costs under 2% and there is nothing to recover; adding predicted
points can then only move the answer away from the truth. **The method is for sparse
surveys, and the condition is measurable before you apply it**: the network is given
the observed fraction, so the decision to use it is a number, not a judgement call.

### The metric would have thrown the method away

![Rank agreement](results/ranking.png)

`identity`, doing nothing, has the lowest Chamfer distance in all five regimes, and
that is structural rather than lucky: it returns only real points, so no method that
adds anything can beat it. **Chamfer distance cannot reward a correct completion, only
penalise an incorrect one.**

In the sparse regime it does exactly that. The network loses on Chamfer by 0.033 m and
wins on crown volume by 12 points of relative error. A practitioner selecting on the
standard metric discards the method that fixes the problem.

![Every method, scored both ways](results/methods.png)

The two panels of the top row show the same thing a second way. In the sparse airborne
regime Chamfer distance separates the methods confidently, from 0.170 m to 0.772 m,
while the non-learned methods' crown-volume errors sit flat between 0.352 and 0.484:
the metric discriminates sharply between methods that are, for the purpose anyone cares
about, equally wrong.

Rank correlation between the two criteria, over all seven methods:

| regime | Kendall tau, Chamfer vs crown volume |
|---|---|
| airborne, 10 pts/m² | **+0.62** |
| airborne 200 pts/m², and all ground regimes | +0.90 |

Correlation with height error is **negative** in every regime, because `mirror` and
`rotational` preserve the z coordinate exactly and so recover height perfectly while
destroying volume. One scalar hides that completely.

### The sweep

![Sensitivity](results/sensitivity.png)

Two parameters of the sensor model are not identified by the data, so both were swept
over 16 settings, with the network trained once at the default and evaluated everywhere
— which is also the operational question, since a model is trained on one survey and
applied to the next.

The gap is stable. Median Kendall tau is **+0.52** in the sparse airborne regime against
**+0.81** on the ground, across the whole grid. The conclusion is a property of how much
of the tree was recorded, not of the settings chosen.

### Training

![Training](results/training.png)

Best validation Chamfer **0.00188** at epoch 41 of 50, 50 minutes on two CPU cores,
663,875 parameters. Trained only on the regimes where completion is needed, with sparse
views oversampled.

**A design decision worth recording, because it cost a full training run.** An earlier
version regenerated the whole cloud from a 256-number global descriptor and was given no
information about how much of the tree was visible. It collapsed to an average crown:
its Chamfer distance was 0.282 m on a 1%-complete input and 0.283 m on a 92%-complete
one, which is a model ignoring its input. Two causes, both fixable:

1. **It threw the input away.** A completion network should not have to re-derive the
   part of the tree it was handed. Carrying the observed points through unchanged means
   the decoder starts from real geometry instead of competing with it.
2. **It was trained on a mixture in which completion was mostly pointless.** Four of the
   five regimes lose under 2% of crown volume, so four fifths of the training signal
   said "change nothing", and with no way to tell the regimes apart the safest policy
   was an average tree. The encoder is now conditioned on the observed fraction.

Both fixes are in `crowncomplete/models_v2.py`, and the comparison is the evidence for
them: validation 0.00188 against 0.00356, on a harder mixture.

### The point budget matters more than it looks

Resampling the reference to the 2,048-point budget a completion returns costs, by
itself, −7% to −9% of hull volume and **−39% of voxel volume**. Voxel occupancy is not
usable as an absolute measure at this budget, only as a comparison between clouds of
equal size. Reported as `budget_bias`; it is why the reference is matched to the budget
rather than taken from the full 32,768-point cloud.

### What I would do next

- **2D-3D fusion.** The network sees geometry only. Aerial imagery is acquired over the
  same ground and carries crown texture and species cues that a 1%-sampled point cloud
  does not; fusing the two is the obvious next gain and the obvious next experiment.
- **Leaf-on data**, where occlusion is heavier and interior density actually varies.
  Everything here is a leaf-off winter scan, so these numbers are a lower bound on what
  occlusion costs.
- **Metrics that do not depend on extreme points.** A convex hull is fixed by its
  extremes and is nearly immune to thinning, which is doing some of the work in the
  dense regimes.
- **A learned decision rule for when to apply the method**, rather than the measured
  threshold used here.

---

## Reproducing

```bash
pip install numpy scipy torch matplotlib remotezip zipfile-deflate64 pytest
python fetch_data.py                   # streams ~800 trees out of the remote archive
python fetch_data.py --cap-mb 250 --budget '{"train":340,"val":145,"test":200}'
python rebuild_manifest.py
python prepare.py                      # occluded/complete pairs, all five regimes
python train.py --epochs 60
python evaluate.py
python sensitivity.py
python figures.py
pytest -q
```

The C kernel builds itself on first import; `gcc -O3 -march=native -ffast-math -fopenmp`
is used when available.

Everything is seeded. The experiment was run on two CPU cores with no GPU, which is why
the model is sized as it is.

## Licence

Code MIT. The tree data is CC BY 4.0 and belongs to Cherlet et al.; cite them, not this
repository, if you use it.
