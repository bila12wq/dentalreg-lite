# dentalreg-lite

A small, fully reproducible study of **learned vs classical rigid registration** and **per-point segmentation** on *synthetic* dental-arch point clouds. Dependencies: NumPy, OpenCV, PyTorch only. No dataset download, no GPU; runs on a 2-core CPU.

> **Scope.** The data are procedurally generated toy arches (ellipsoid teeth on a parabolic gum strip). They are not anatomically accurate and this is not a clinical tool. The aim is to show a clean, tested train/evaluate pipeline for 3D geometry with deep learning, plus an honest comparison against a classical baseline.

## What is in it
| Part | File |
|---|---|
| Synthetic arch + partial, noisy, rigidly moved pairs (no point correspondences) | `dentalreg/synth.py` |
| Trimmed point-to-point ICP in NumPy (Kabsch/SVD) | `dentalreg/icp.py` |
| PointNet-style encoder, `RegNet` (6D rotation + translation), `SegNet` | `dentalreg/models.py`, `dentalreg/geometry.py` |
| OpenCV renderer for figures | `dentalreg/viz.py` |
| Train / evaluate | `train_registration.py`, `evaluate_registration.py`, `train_segmentation.py` |

## Run
```bash
pip install -r requirements.txt
python train_registration.py --steps 2000   # ~10 min on 2 CPU cores
python evaluate_registration.py
python train_segmentation.py                # ~6 min
```

## Results (held-out synthetic test set, 100 pairs, fixed seed; single training run)
Pairs: 512 points each, 0.1 mm noise, 70-100% of the target kept, yaw up to 40°, tilt up to 15°, shift up to 8 mm.

| Method | Median rotation error (°) | Median point error (mm) | Mean point error (mm) | Point error < 1 mm |
|---|---|---|---|---|
| Identity | 21.97 | 9.26 | 9.38 | 0% |
| ICP | 7.83 | 3.34 | 3.62 | 33% |
| RegNet (direct regression) | 9.42 | 2.59 | 2.97 | 0% |
| **RegNet + ICP refinement** | **1.22** | **0.39** | **1.35** | **70%** |

The example figures below are the first test pair of each task, not cherry-picked. The registration example is a partial failure (3.4 mm point error), shown deliberately.

## Examples

Registration: red = target scan, blue = source before alignment, green = source after RegNet + ICP.

![Registration example](outputs/reg_example_0.png)

Segmentation: left = ground truth, right = prediction (red = tooth, grey = gum).

![Segmentation example](outputs/seg_example_0.png)


Point error is the mean distance between the source cloud under the predicted and the ground-truth transform.

Reading these honestly:
- RegNet alone is only a coarse initialiser. Its value is giving ICP a start inside the basin of convergence; ICP from identity gets stuck at large rotations.
- The mean (1.35 mm) is well above the median (0.39 mm): about 30% of pairs still fail. Results come from one seed and 100 test pairs, so differences of a few percent should not be over-read.
- Segmentation (tooth vs gum) reaches 99.9% accuracy / 0.998 tooth IoU, but the task is nearly trivial here because teeth sit above the gum plane. It checks that the pipeline works; it is not evidence of real-world performance.

## Limitations / next steps
Real intra-oral scans (e.g. public dental mesh datasets), per-tooth labels, a correspondence-based model (DCP / GeoTransformer style), and several seeds with confidence intervals.
