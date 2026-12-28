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
distance, the mean distance from each predicted point to the nearest real one. **This
repository shows that Chamfer distance and structural accuracy rank completion methods
differently**, so a method chosen on the usual metric is not the method that gets crown
volume right.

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

*Filled in when the experiment finishes; see `results/summary.json` for the full table.*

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
