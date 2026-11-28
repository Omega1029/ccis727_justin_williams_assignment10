---
title: "Stereo Vision Pipeline: Disparity, Depth and Point Cloud on Middlebury Adirondack"
subtitle: "CCIS727 Assignment 10 · Justin Williams · all numbers are generated from `outputs/*.csv` by `run_all.py`"
---

## 1. Data and geometry

**Dataset.** One real, calibrated, rectified pair: *Adirondack* from the Middlebury 2014 stereo datasets, as distributed in the MiddEval3 training set at quarter resolution ("Q", `MiddEval3-data-Q.zip` + `MiddEval3-GT0-Q.zip` from vision.middlebury.edu/stereo/submit3). The pair ships `calib.txt`, a ground-truth (GT) disparity map `disp0GT.pfm` and an occlusion mask `mask0nocc.png`. **Terms of use** (vision.middlebury.edu/stereo/data): *"We grant permission to use and publish all images and disparity maps on this website. However, if you use our datasets, we request that you cite the appropriate paper(s)"*, which for the 2014 datasets is Scharstein et al., GCPR 2014 [1]. No formal open licence (e.g. Creative Commons) is named; it is a use-and-publish permission with a citation request. `stereo/data.py` downloads and extracts the files automatically and records SHA-256 sums.

**Geometry (no resizing).** The Q images are used at their native 718×496 px, so the calibration Middlebury already scaled to Q is used unchanged (nothing is rescaled). Focal length f = 1038.018 px (fx = fy); left principal point (cx0, cy) = (322.037, 243.393) px; right cx1 = 375.308 px, so doffs = cx1 − cx0 = 53.271 px; baseline B = 0.176252 m (176.252 mm in `calib.txt`). The dataset bounds disparity by ndisp = 73, so every matcher searches only d ∈ [0, 72] px. **Convention:** the left image is the reference; d = x_left − x_right ≥ 0; 3-D points are in the left-camera frame with +X right, +Y down, +Z forward, in metres. **Valid reference mask:** a pixel is evaluated iff its GT disparity is finite *and* `mask0nocc.png` = 255 (non-occluded): 325114 of 356128 pixels (91.29 %). Excluded: 29804 pixels occluded in the right view (mask = 128) and 1210 without GT (mask = 0). GT disparities in the mask span 9.5–63.0 px, i.e. depths 1.57–2.92 m. Middlebury reports small residual vertical disparities for this pair (dymax = 0.423 px at Q), which we ignore.

![](../outputs/figures/input_pair.png){width=49%} ![](../outputs/figures/reference_mask.png){width=49%}

<p class="cap">Figure 1. Left: input pair (horizontal lines are epipolar lines after rectification). Right: GT disparity on the evaluation mask and the reference mask.</p>

## 2. Correspondence experiment

**Own matcher (`stereo/matching.py`, NumPy only).** For each candidate d the right image is shifted by d, the per-pixel cost |L−R| (SAD) or (L−R)² (SSD) is computed on the whole image, and aggregated over a w×w window with an integral image (edge-replicated borders). Columns with x − d < 0 get infinite cost, so only the allowed range is searched. Winner-take-all is followed by parabolic sub-pixel refinement. Variants: raw grey-level SAD/SSD with w = 5 and 11 (baseline); **ZSAD**, the same SAD after subtracting a 9×9 local mean from each image (improvement 1); and ZSAD-w11 with a **left–right (LR) consistency check** |d_L(x) − d_R(x − d_L)| ≤ 1 px, where the right map reuses the same cost volume (improvement 2). **OpenCV comparison:** `StereoBM` (grey, w = 5/11, default pre-filter, textureThreshold 10, uniquenessRatio 15) and `StereoSGBM` (colour, w = 5/11, P1 = 8·3·w², P2 = 32·3·w², uniquenessRatio 10, disp12MaxDiff 1, speckle window 100 / range 2). OpenCV requires numDisparities to be a multiple of 16, so it uses numDisparities = 80; its int16 output is fixed point and is converted as d = raw/16, with raw < 0 mapped to invalid. **The same post-processing is applied to every method:** non-finite, d ≤ 0 (infinite depth) and d > 72 are marked invalid (counted in `results.csv`, column `n_rejected_out_of_range`). Every configuration runs on the full image; runtime is the median of 5 runs, with OpenCV restricted to 1 thread (Python 3.13.15, NumPy 2.5.5, OpenCV 5.1.0). All parameters and individual run times are saved per configuration in `outputs/parameters.csv`.

**Evaluation.** All metrics use the fixed reference mask on the full image. *Coverage* = accepted / reference-valid pixels; MAE and *bad>2 acc.* are computed on accepted pixels only; *bad>2 all* counts every rejected reference-valid pixel as a failure, so no failure is silently discarded. Depth MAE compares Z from the prediction with Z from GT on accepted pixels.

| Configuration   |   Win |   Runtime [s] |   Coverage [%] |   MAE [px] |   Bad>2 acc. [%] |   Bad>2 all [%] |   Depth MAE [m] |
|:----------------|------:|--------------:|---------------:|-----------:|-----------------:|----------------:|----------------:|
| Own-SAD-w5      |     5 |         0.905 |          96.31 |     12.542 |            67.37 |           68.57 |          0.3184 |
| Own-SAD-w11     |    11 |         0.914 |          96.62 |      9.845 |            53.28 |           54.86 |          0.2445 |
| Own-SSD-w5      |     5 |         0.820 |          96.79 |     11.752 |            63.31 |           64.49 |          0.2973 |
| Own-SSD-w11     |    11 |         0.853 |          97.24 |      8.769 |            47.12 |           48.59 |          0.2171 |
| Own-ZSAD-w5     |     5 |         0.764 |          99.69 |      3.889 |            21.94 |           22.18 |          0.1008 |
| Own-ZSAD-w11    |    11 |         0.935 |          99.76 |      2.610 |            13.54 |           13.74 |          0.0693 |
| Own-ZSAD-w11+LR |    11 |         1.070 |          88.85 |      1.454 |             7.82 |           18.09 |          0.0404 |
| CV-BM-w5        |     5 |         0.024 |          65.56 |      2.370 |            11.79 |           42.16 |          0.0612 |
| CV-BM-w11       |    11 |         0.023 |          72.59 |      1.108 |             4.81 |           30.91 |          0.0300 |
| CV-SGBM-w5      |     5 |         0.094 |          86.49 |      0.975 |             5.23 |           18.03 |          0.0262 |
| CV-SGBM-w11     |    11 |         0.091 |          83.03 |      1.075 |             5.85 |           21.83 |          0.0286 |

![Disparity maps of all configurations on the same colour scale (black = invalid).](../outputs/figures/disparity_grid.png){width=90%}

**Accuracy vs. coverage.** Raw SAD/SSD fail almost everywhere (Own-SAD-w11: MAE 9.85 px, bad>2 all 54.86 %), explained in §5. With the brightness offset removed, Own-ZSAD-w11 has the lowest *bad>2 all* of all methods (13.74 %) because it answers almost everywhere (99.76 % coverage), but its accepted pixels are less accurate (bad>2 acc. 13.54 %) than SGBM-w5 (5.23 % at 86.49 % coverage). StereoBM is the most conservative: BM-w11 has only 4.81 % bad accepted pixels but covers 72.59 %. **Window size:** for the local matchers w = 11 beats w = 5 (ZSAD bad>2 acc. 21.94 → 13.54 %) because larger windows average out noise on weak texture, at the price of "foreground fattening" at depth edges; SGBM already regularises with P1/P2, so its larger window mostly fattens edges (bad>2 acc. 5.23 → 5.85 %). **Runtime:** our NumPy matcher takes 0.935 s (ZSAD-w11) versus 0.023 s for BM-w11 and 0.094 s for SGBM-w5 (single-threaded optimised C++). A coverage-vs-error scatter plot of all configurations is saved as `outputs/figures/tradeoff.png`.

## 3. Depth and reconstruction

Because the rectified principal points differ by doffs, depth is **Z = f·B/(d + doffs)**, X = (x − cx0)·Z/f, Y = (y − cy)·Z/f. Before dividing, pixels with NaN, d ≤ 0 or d outside the search range are masked (§2); the LR check and OpenCV's uniqueness tests additionally remove unreliable matches. Valid pixels are back-projected with the rectified left intrinsics and written as binary, RGB-coloured PLY files in metres: `outputs/pointclouds/Own-ZSAD-w11+LR.ply` (297451 points), `CV-SGBM-w5.ply` (290529) and `GroundTruth.ply` (325114). Depth MAE on the reference mask is 0.0404 m for Own-ZSAD-w11+LR and 0.0262 m for SGBM-w5.

![Disparity (px), depth (m) and invalid/error mask for the two main configurations; black = invalid.](../outputs/figures/depth_maps.png){width=82%}

![Two views of each coloured point cloud (axes in metres, left-camera frame; plotted as (X, Z, −Y) so that up is up).](../outputs/figures/pointcloud_views.png){width=60%}

## 4. Uncertainty: hand calculation

For an aligned pair Z = fB/d, so with f = 800 px and B = 0.12 m (fB = 96 px·m): d = 24 px → Z = 96/24 = **4.0 m**; d = 12 px → Z = 96/12 = **8.0 m**. Differentiating, |∂Z/∂d| = fB/d² = Z²/(fB), so a one-pixel disparity error moves the depth by ≈ 4²/96 = **±0.167 m** at 4 m and 8²/96 = **±0.667 m** at 8 m. The exact values (Z at d ± 1) are asymmetric:

|   d [px] |   Z = fB/d [m] |   dZ ~ Z^2/(fB) [m] |       Z(d+1) [m] |       Z(d-1) [m] |   rel. err [%] |
|---------:|---------------:|--------------------:|-----------------:|-----------------:|---------------:|
|       24 |          4.000 |              ±0.167 |   3.840 (-0.160) |   4.174 (+0.174) |           4.17 |
|       12 |          8.000 |              ±0.667 |   7.385 (-0.615) |   8.727 (+0.727) |           8.33 |
|        2 |         48.000 |             ±24.000 | 32.000 (-16.000) | 96.000 (+48.000) |          50.00 |

Halving the disparity doubles Z but **quadruples** the error, and the relative error Z/(fB) grows linearly with distance. For distant scenes d shrinks toward the sub-pixel matching noise: with the same rig, d = 2 px means Z = 48 m, where a 1 px error already gives ≈ ±24 m (exactly 32 m or 96 m, last table row), and as d → 0 the depth and its error are unbounded. Remedies are a longer baseline, a longer focal length / higher resolution, or better sub-pixel matching. Our Adirondack rig (f = 1038 px, B = 0.1763 m) views a close scene, so 1 px corresponds to only 0.0135 m at the nearest GT point (1.57 m) and 0.0465 m at the farthest (2.92 m), which is why ~1 px disparity errors give centimetre-level depth MAE here.

![One-pixel depth uncertainty vs. depth for the hand-calculation rig and the Adirondack rig.](../outputs/figures/depth_uncertainty.png){width=40%}

## 5. Reflection

![Fixed analysis regions (green: textured map; red: chair back) and |error| maps, clipped at 10 px; invalid pixels are drawn at 10 px, grey = outside the reference mask.](../outputs/figures/regions.png){width=100%}

| Configuration   |   Map: cov [%] |   Map: bad>2 all [%] |   Chair back: cov [%] |   Chair back: bad>2 all [%] |
|:----------------|---------------:|---------------------:|----------------------:|----------------------------:|
| Own-SAD-w11     |           99.6 |                 37.7 |                  95.9 |                        52.3 |
| Own-ZSAD-w5     |          100.0 |                  4.8 |                  99.5 |                        32.4 |
| Own-ZSAD-w11    |           99.9 |                  2.9 |                  99.6 |                        15.9 |
| Own-ZSAD-w11+LR |           98.0 |                  3.4 |                  82.1 |                        25.0 |
| CV-BM-w11       |           91.0 |                  9.4 |                  72.3 |                        32.3 |
| CV-SGBM-w5      |           94.3 |                  6.9 |                  93.8 |                         9.9 |
| CV-SGBM-w11     |           93.6 |                  7.6 |                  90.0 |                        15.2 |

<p class="cap">Per-region results for selected configurations (all configurations: <code>outputs/results.md</code>, <code>outputs/results_regions.csv</code>).</p>

**Successful region: the campus map poster** (green box). Rich, non-repetitive texture gives each window a unique signature, and the poster is a planar surface roughly facing the camera, so a window sees nearly constant disparity: Own-ZSAD-w11 covers 99.9 % of the region with only 2.9 % bad pixels (MAE 0.95 px).

**Failure region: the chair back, occlusions and boundaries** (red box). The grey slats are uniformly painted (little texture) and repeat with a regular period, so several disparities give similar costs; they are also slanted, violating the fronto-parallel window assumption. Own-ZSAD-w11 has 15.9 % bad pixels here versus 2.9 % on the map, and StereoBM rejects much of it with its texture threshold (BM-w11 coverage 72.3 %), whereas SGBM's smoothness prior propagates disparity across weak texture (9.9 % bad). **Occlusions** are the other systematic failure: the 29804 GT pixels visible only in the left view (left of foreground edges and along the left image border) have no correct match, and even accepted estimates there are mostly wrong (Own-ZSAD-w11: 89.9 % bad). At **depth boundaries** windows straddling an edge are dominated by the more textured surface, producing the halo of red pixels along the chair outline in the error masks.

**Justified improvement 1: zero-mean pre-filter.** Raw SAD/SSD were far worse than expected, so we warped the right image to the left with the GT disparity: the left view is on average 6.75 grey levels brighter (mean grey 124.6 vs. 116.9), a radiometric difference that raw SAD/SSD treat as mismatch. Subtracting a 9×9 local mean before SAD removes such offsets: for w = 11, MAE falls from 9.85 to 2.61 px and bad>2 all from 54.86 % to 13.74 %, at essentially the same runtime.

**Justified improvement 2: LR consistency check.** Occluded and ambiguous pixels produce matches that the right-to-left search does not reproduce. Adding the check to ZSAD-w11 cuts the share of occluded pixels receiving an estimate from 92.1 % to 26.2 %, lowers bad>2 acc. from 13.54 % to 7.82 % and depth MAE from 0.0693 to 0.0404 m, giving a cleaner point cloud. The cost is coverage (99.76 → 88.85 %), so bad>2 all rises from 13.74 to 18.09 %: the check is justified when wrong 3-D points cost more than holes (reconstruction, obstacle avoidance), not when dense output is required.

**Passive stereo vs. structured light and photometric stereo.** Passive stereo assumes Lambertian, textured, roughly fronto-parallel surfaces seen by two calibrated, rectified cameras, and fails on texture-poor or repetitive regions and in occlusions. *Structured light* (a projector plus one or two cameras) removes the texture assumption: the projected code makes every pixel unique, so the grey chair slats become easy to match (Middlebury's own GT was produced this way [1]). New assumptions: the projector must be calibrated and its pattern must dominate ambient light (hard outdoors, at long range, or on dark or specular surfaces), the scene must stay static during multi-shot patterns, and projector shadows add a new kind of occlusion. *Photometric stereo* uses one fixed camera and at least three known light directions; it needs no correspondences, so texture and inter-view occlusion are irrelevant, and it recovers detailed per-pixel surface normals. It assumes Lambertian reflectance, known distant lights, no shadows or inter-reflections and a static scene, and integrating normals gives only relative shape, without the metric scale and absolute distance that calibrated stereo provides.

## 6. Reproducibility, assistance and references

`uv sync && uv run python run_all.py` regenerates every table, figure, point cloud and this PDF from scratch; all tables and numbers are filled in from the saved CSV/JSON outputs. Code and report drafts were written with assistance from an AI assistant (Anthropic's Claude) and reviewed by the student; no third-party stereo code was copied (OpenCV is used only as a comparison library).

[1] D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, P. Westling. *High-resolution stereo datasets with subpixel-accurate ground truth.* GCPR 2014. [2] D. Scharstein, R. Szeliski. *A taxonomy and evaluation of dense two-frame stereo correspondence algorithms.* IJCV 47(1–3), 2002. [3] H. Hirschmüller. *Stereo processing by semiglobal matching and mutual information.* IEEE TPAMI 30(2), 2008. [4] G. Bradski. *The OpenCV Library.* Dr. Dobb's Journal of Software Tools, 2000.
