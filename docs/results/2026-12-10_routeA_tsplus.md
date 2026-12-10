# Route A: Triangle Splatting+ started from the MeshFlow mesh, topology fixed (2026-12-10)

<!-- interp -->
## Summary (hand-written, 10 Dec; ranges are over the 6 E2 runs = 3 shapes x 2 start meshes)

**Setup.** 3 set B shapes (thingi_105924 flat CAD-like, thingi_697228 curved, thingi_77949 colour detail), 12-view
three-ring rig, GT cameras, 12 train / 12 held-out views; MeshFlow start meshes (FPS 4,096 pick, seed 0) from the TSDF
cloud (pipeline) and from clean GT points (reference); TS+ 30k iterations, densification / pruning / clean-up off; E1
vertices frozen, E2 vertices move. Jobs 43643044-46 (one L40S), report 43643047.

**The adapter works as designed.** V, T and the face array are identical before and after in all 12 runs; E1 vertices
are bit-identical. 2.6-5.0 min per run, about 1 GiB of GPU memory (1.4-1.6 GiB for the whole GPU).

**E2 improves the held-out renders but scrambles the mesh.**
- Held-out PSNR E1 → E2: TSDF start 20.57 → 23.37 dB (+2.8), GT-points start 22.08 → 27.51 dB (+5.4). PSNR and SSIM
  are better in 6 of 6 runs, LPIPS in 5 of 6 (thingi_697228 from GT points: 0.241 → 0.255).
- Geometry: Chamfer and NC get worse in 6 of 6 runs, F1@0.01 in 5 of 6 (thingi_105924 from GT points: +0.025). Means:
  Chamfer 5.52 → 35.41 (TSDF start) and 3.16 → 4.24 (GT-points start); NC 0.873 → 0.684 and 0.948 → 0.815; F1@0.01
  0.338 → 0.229 and 0.731 → 0.558.
- Triangles: 45-47% of faces flip in every E2 run; faces with aspect ratio ≥ 10 go from 0.3-1.6% to 23.6-28.5%.
- The surface folds. E2 area is 7-69x the GT area (start meshes 1.05-1.77x), and 15-34% of it is never in front in any
  training view. Precision falls in 6 of 6 runs; recall rises in 5 of 6 (+0.08 to +0.27; thingi_697228 from GT points
  -0.11), which fits the folded layers covering more of the GT rather than a better surface.
- TSDF starts also throw vertices far away: 40-191 vertices per run moved more than a quarter of the object size (up to
  1.7-2.6 object sizes), and 65-97% of them ended near-white. The large triangles they pull across the white background
  are then nearly invisible to the photometric loss in the training views (mean Hausdorff 21 → 182), but in held-out
  views they can cover the object (thingi_77949 figure: a white wedge cuts its lower right). They start mostly where
  the rig sees least: 56-91% in the lowest 15% of the height (all vertices: 7-19%; the lowest camera ring is at -10°)
  and 23-58% on the open boundary of the TSDF mesh (all vertices: 4-9%). GT-points starts have 1-4 such vertices,
  none white.

**Why: most of the vertex motion is optimiser noise.**
- The mean move is 0.78-1.30x what Adam gives pure-noise gradients at TS+'s vertex learning rate (the reference in the
  motion table): about 2 edge lengths, more than one edge for 85-91% of vertices.
- Neighbouring vertices move in unrelated directions. Mean cosine between the displacements of the two ends of an edge:
  -0.01 to 0.02 for the GT-points starts, the same as randomly re-paired vertices; 0.06-0.14 for the TSDF starts, a weak
  coherent part on top of the noise.
- Mechanism: Adam normalises every vertex's step to about the learning rate (0.0015 → 0.000015 world units, at first
  3-4% of an edge per step), single-view gradients are noisy, and nothing restores triangle shape. In normal TS+,
  pruning and re-densification clean this up; Route A turns them off.
- Not the cause: the normal supervision. Our Metric3D maps agree with the GT normals in TS+'s convention (mean cos
  0.97-0.98, median 5-8°; the identity is the best of 8 sign flips).
- E2's held-out PSNR peaks at 5k-7k iterations (28.7-32.9 dB), while the triangles are still soft. It then falls as
  TS+ makes them opaque and sharp and the folds show. The 30k numbers are the mesh numbers.

**Do edges move toward sharp geometry or colour changes? No evidence.**
- Creases: the in-surface motion has at most a slight tilt toward the nearest crease (cosine 0.02-0.12; 0 = no
  preference), and vertices that started near a crease end up farther from it in all 6 runs (mean distance, % of
  object size: 1.2-1.4 → 1.5-6.1).
- Colour: cannot really be tested on these renders, because the procedural texture is smooth 3D sines with no sharp
  colour edges. The motion shows no preference for the colour gradient either (cosine -0.01 to 0.01).

**What this means for the next step (Dec 7: shape smoothing term).**
- The term has to stop incoherent motion, not only smooth the surface.
- Candidates, to choose with Prof. Zhong:
  - (a) Laplacian on the displacement V - V0: keeps the start triangles, allows coherent motion;
  - (b) motion along the vertex normal only: no sliding;
  - (c) the classic umbrella Laplacian on V: also shrinks the surface and rounds CAD edges.
- Also scale the vertex learning rate to the edge length, and catch background triangles (alpha / silhouette).
- Route A should not be judged "no improvement" (the fallback trigger) before a smoothed run.
<!-- /interp -->

## Tables

Generated by `scripts/tsplus_report.py` from the runs of `slurm/tsplus_routeA.sbatch`; the summary above is written by hand. Design: `docs/ts_plus_meshflow_adapter.md`.

### Held-out views (12 views never used for training): TS+'s own render.py + metrics.py

| shape | start mesh | V / T | E1 PSNR | E1 SSIM | E1 LPIPS | E2 PSNR | E2 SSIM | E2 LPIPS |
|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 3,921 / 8,718 | 20.44 | 0.803 | 0.256 | 23.74 | 0.865 | 0.206 |
| thingi_105924 | clean GT points (reference) | 3,631 / 7,892 | 20.72 | 0.826 | 0.217 | 26.80 | 0.887 | 0.177 |
| thingi_697228 | TSDF cloud (pipeline) | 3,807 / 8,458 | 18.87 | 0.783 | 0.299 | 21.98 | 0.850 | 0.291 |
| thingi_697228 | clean GT points (reference) | 4,030 / 8,681 | 20.65 | 0.824 | 0.241 | 25.74 | 0.867 | 0.255 |
| thingi_77949 | TSDF cloud (pipeline) | 3,905 / 10,123 | 22.41 | 0.859 | 0.191 | 24.41 | 0.907 | 0.157 |
| thingi_77949 | clean GT points (reference) | 3,828 / 9,465 | 24.89 | 0.902 | 0.130 | 29.98 | 0.928 | 0.119 |
| **mean** | TSDF cloud (pipeline) | | 20.57 | 0.815 | 0.249 | 23.37 | 0.874 | 0.218 |
| **mean** | clean GT points (reference) | | 22.08 | 0.851 | 0.196 | 27.51 | 0.894 | 0.184 |

### Geometry against the true mesh (protocol v1; E1 keeps the start geometry, so start = E1)

| shape | start mesh | Chamfer start → E2 | Hausdorff start → E2 | NC start → E2 | F1@0.01 start → E2 | precision@0.01 start → E2 | recall@0.01 start → E2 | F1@0.02 start → E2 | vertex-to-GT mean start → E2 | vertex-to-GT p95 start → E2 |
|---|---|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 4.86 → 23.82 (+18.96) | 13.4 → 142.1 (+128.7) | 0.863 → 0.710 (-0.153) | 0.356 → 0.346 (-0.010) | 0.358 → 0.240 (-0.118) | 0.354 → 0.622 (+0.268) | 0.642 → 0.536 (-0.105) | 1.55 → 1.56 (+0.01) | 3.46 → 4.68 (+1.22) |
| thingi_105924 | clean GT points (reference) | 3.56 → 4.16 (+0.60) | 5.2 → 10.7 (+5.5) | 0.917 → 0.823 (-0.094) | 0.596 → 0.621 (+0.025) | 0.602 → 0.513 (-0.088) | 0.591 → 0.785 (+0.195) | 0.946 → 0.845 (-0.101) | 0.91 → 1.10 (+0.19) | 2.04 → 4.06 (+2.02) |
| thingi_697228 | TSDF cloud (pipeline) | 6.62 → 34.39 (+27.77) | 31.0 → 161.6 (+130.6) | 0.917 → 0.692 (-0.225) | 0.438 → 0.236 (-0.202) | 0.459 → 0.155 (-0.304) | 0.419 → 0.497 (+0.078) | 0.773 → 0.390 (-0.383) | 2.33 → 3.40 (+1.07) | 13.66 → 17.45 (+3.79) |
| thingi_697228 | clean GT points (reference) | 3.11 → 4.76 (+1.64) | 5.1 → 16.1 (+11.0) | 0.976 → 0.769 (-0.207) | 0.866 → 0.515 (-0.351) | 0.871 → 0.390 (-0.480) | 0.862 → 0.757 (-0.105) | 0.990 → 0.764 (-0.226) | 0.52 → 1.49 (+0.97) | 1.33 → 5.84 (+4.51) |
| thingi_77949 | TSDF cloud (pipeline) | 5.08 → 48.02 (+42.94) | 19.5 → 241.5 (+222.0) | 0.840 → 0.652 (-0.188) | 0.220 → 0.106 (-0.114) | 0.196 → 0.061 (-0.134) | 0.252 → 0.391 (+0.139) | 0.714 → 0.183 (-0.532) | 2.57 → 4.32 (+1.75) | 9.53 → 21.07 (+11.54) |
| thingi_77949 | clean GT points (reference) | 2.80 → 3.82 (+1.02) | 3.9 → 6.1 (+2.1) | 0.951 → 0.853 (-0.098) | 0.729 → 0.539 (-0.190) | 0.737 → 0.400 (-0.337) | 0.722 → 0.828 (+0.106) | 0.999 → 0.798 (-0.201) | 0.72 → 0.96 (+0.24) | 1.32 → 3.54 (+2.23) |
| **mean** | TSDF cloud (pipeline) | 5.52 → 35.41 (+29.89) | 21.3 → 181.7 (+160.4) | 0.873 → 0.684 (-0.189) | 0.338 → 0.229 (-0.109) | 0.337 → 0.152 (-0.186) | 0.342 → 0.503 (+0.162) | 0.710 → 0.370 (-0.340) | 2.15 → 3.09 (+0.94) | 8.89 → 14.40 (+5.52) |
| **mean** | clean GT points (reference) | 3.16 → 4.24 (+1.09) | 4.7 → 11.0 (+6.2) | 0.948 → 0.815 (-0.133) | 0.731 → 0.558 (-0.172) | 0.736 → 0.434 (-0.302) | 0.725 → 0.790 (+0.065) | 0.979 → 0.803 (-0.176) | 0.72 → 1.18 (+0.47) | 1.56 → 4.48 (+2.92) |

### How the mesh changed in E2 (×100 = % of the object's largest extent)

| shape | start mesh | displacement mean / p95 / max | along GT normal / along surface (mean) | flipped faces | aspect ratio median start → E2 | faces with aspect ratio ≥ 5 start → E2 | HD-PEA G start → E2 |
|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 8.372 / 16.582 / 171.427 | 2.805 / 7.438 | 3882 (44.53%) | 1.17 → 2.22 (+1.05) | 1.3 → 33.0 (+31.8)% | 0.727 → 0.422 (-0.304) |
| thingi_105924 | clean GT points (reference) | 7.602 / 14.782 / 37.147 | 2.106 / 6.954 | 3606 (45.69%) | 1.14 → 2.15 (+1.01) | 0.7 → 32.3 (+31.6)% | 0.751 → 0.428 (-0.323) |
| thingi_697228 | TSDF cloud (pipeline) | 9.605 / 19.579 / 170.962 | 3.527 / 8.373 | 3836 (45.35%) | 1.15 → 2.25 (+1.10) | 1.8 → 33.6 (+31.8)% | 0.732 → 0.416 (-0.316) |
| thingi_697228 | clean GT points (reference) | 7.328 / 14.238 / 33.162 | 2.251 / 6.585 | 3907 (45.01%) | 1.12 → 2.08 (+0.96) | 0.7 → 31.1 (+30.3)% | 0.762 → 0.436 (-0.326) |
| thingi_77949 | TSDF cloud (pipeline) | 11.167 / 28.696 / 257.671 | 3.927 / 9.744 | 4668 (46.11%) | 1.21 → 2.59 (+1.38) | 3.1 → 37.2 (+34.2)% | 0.692 → 0.395 (-0.296) |
| thingi_77949 | clean GT points (reference) | 7.004 / 13.837 / 29.791 | 1.853 / 6.473 | 4472 (47.25%) | 1.15 → 2.61 (+1.46) | 1.9 → 38.1 (+36.1)% | 0.733 → 0.395 (-0.337) |

### Triangle aspect ratio R / (2r) (1 = equilateral), share of faces per bin, start → E2

| shape | start mesh | 1-1.5 | 1.5-2 | 2-3 | 3-5 | 5-10 | >=10 |
|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 81.8 → 33.4 | 10.5 → 12.9 | 4.4 → 11.6 | 2.0 → 9.1 | 0.6 → 8.2 | 0.7 → 24.8 |
| thingi_105924 | clean GT points (reference) | 87.2 → 34.2 | 8.4 → 13.5 | 2.8 → 11.1 | 1.0 → 8.9 | 0.4 → 7.6 | 0.3 → 24.8 |
| thingi_697228 | TSDF cloud (pipeline) | 83.0 → 32.3 | 9.5 → 13.1 | 3.7 → 11.9 | 1.9 → 9.0 | 0.9 → 8.0 | 0.9 → 25.6 |
| thingi_697228 | clean GT points (reference) | 88.5 → 35.1 | 7.6 → 13.3 | 2.4 → 11.5 | 0.7 → 9.1 | 0.4 → 7.5 | 0.4 → 23.6 |
| thingi_77949 | TSDF cloud (pipeline) | 74.8 → 29.9 | 12.8 → 12.2 | 6.2 → 11.3 | 3.0 → 9.4 | 1.5 → 10.1 | 1.6 → 27.1 |
| thingi_77949 | clean GT points (reference) | 82.9 → 30.4 | 9.4 → 12.1 | 4.1 → 10.9 | 1.6 → 8.6 | 0.9 → 9.6 | 1.0 → 28.5 |

### Connectivity (identical at the start and the end of every run: checked) and valence

| shape | start mesh | MeshFlow output V / F → cleaned | components | boundary edges | non-manifold edges | triangles per vertex | valence mean | valence ≠ 6 | valence 3/4/5/6/7/8/≥9 (%) |
|---|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 3,921 / 8,718 → 3,921 / 8,718 | 1 | 134 | 1926 | 6.67 | 6.17 | 67% | 1/6/23/33/23/10/4 |
| thingi_105924 | clean GT points (reference) | 3,631 / 7,892 → 3,631 / 7,892 | 1 | 17 | 1239 | 6.52 | 6.16 | 62% | 0/4/23/38/25/8/2 |
| thingi_697228 | TSDF cloud (pipeline) | 3,807 / 8,458 → 3,807 / 8,458 | 5 | 314 | 2190 | 6.67 | 6.10 | 67% | 2/7/21/33/24/10/3 |
| thingi_697228 | clean GT points (reference) | 4,030 / 8,681 → 4,030 / 8,681 | 1 | 40 | 1255 | 6.46 | 6.14 | 62% | 0/5/23/38/24/9/2 |
| thingi_77949 | TSDF cloud (pipeline) | 3,905 / 10,123 → 3,905 / 10,123 | 1 | 245 | 4248 | 7.78 | 6.48 | 72% | 1/6/18/28/25/13/8 |
| thingi_77949 | clean GT points (reference) | 3,828 / 9,465 → 3,828 / 9,465 | 1 | 58 | 3335 | 7.42 | 6.44 | 67% | 0/3/18/33/28/13/4 |

### Run checks and cost

| shape | start mesh | run | V, T unchanged, faces identical | final clean-up would delete | train | render + metrics | GPU peak (PyTorch reserved / nvidia-smi) |
|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | E1 | yes, vertices bit-identical | 173 (2.0%) | 2.8 min | 19 s | 1.02 / 1.55 GiB |
| thingi_105924 | TSDF cloud (pipeline) | E2 | yes | 2,580 (29.6%) | 4.2 min | 24 s | 1.02 / 1.54 GiB |
| thingi_105924 | clean GT points (reference) | E1 | yes, vertices bit-identical | 115 (1.5%) | 2.9 min | 24 s | 1.01 / 1.55 GiB |
| thingi_105924 | clean GT points (reference) | E2 | yes | 2,230 (28.3%) | 3.2 min | 20 s | 1.02 / 1.43 GiB |
| thingi_697228 | TSDF cloud (pipeline) | E1 | yes, vertices bit-identical | 269 (3.2%) | 2.8 min | 20 s | 1.02 / 1.55 GiB |
| thingi_697228 | TSDF cloud (pipeline) | E2 | yes | 2,197 (26.0%) | 4.5 min | 20 s | 1.02 / 1.55 GiB |
| thingi_697228 | clean GT points (reference) | E1 | yes, vertices bit-identical | 1,085 (12.5%) | 2.8 min | 20 s | 1.02 / 1.56 GiB |
| thingi_697228 | clean GT points (reference) | E2 | yes | 2,834 (32.6%) | 3.4 min | 19 s | 1.01 / 1.55 GiB |
| thingi_77949 | TSDF cloud (pipeline) | E1 | yes, vertices bit-identical | 482 (4.8%) | 2.8 min | 19 s | 1.02 / 1.56 GiB |
| thingi_77949 | TSDF cloud (pipeline) | E2 | yes | 3,058 (30.2%) | 5.0 min | 19 s | 1.02 / 1.50 GiB |
| thingi_77949 | clean GT points (reference) | E1 | yes, vertices bit-identical | 161 (1.7%) | 2.6 min | 19 s | 1.02 / 1.55 GiB |
| thingi_77949 | clean GT points (reference) | E2 | yes | 2,578 (27.2%) | 3.1 min | 22 s | 1.02 / 1.38 GiB |

### Where the vertices moved in E2

Creases = GT edges with a dihedral angle above 30°. "Near" = within 2% of the object size at the start. cos = mean cosine between a moved vertex's in-surface displacement and the direction to its nearest crease point (or the direction of increasing colour contrast); 0 = no preference. Colour = the analytic procedural texture of our renders (smooth 3D sines: no sharp colour edges exist).

| shape | start mesh | near-crease vertices | distance to crease start → E2 | moved closer | cos toward crease | Spearman (in-surface move, crease proximity) | Spearman (in-surface move, colour gradient) | cos toward colour contrast | mean move: top-10% colour gradient / other vertices |
|---|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 659 | 1.266 → 2.323 (+1.058) | 52% | 0.075 | -0.187 | -0.077 | 0.002 | 7.360 / 8.485 |
| thingi_105924 | clean GT points (reference) | 699 | 1.238 → 1.814 (+0.576) | 59% | 0.073 | -0.174 | -0.047 | 0.008 | 7.377 / 7.627 |
| thingi_697228 | TSDF cloud (pipeline) | 69 | 1.249 → 6.131 (+4.882) | 16% | 0.105 | 0.030 | -0.069 | -0.014 | 9.408 / 9.627 |
| thingi_697228 | clean GT points (reference) | 108 | 1.219 → 5.467 (+4.247) | 20% | 0.123 | -0.008 | -0.068 | -0.008 | 7.019 / 7.363 |
| thingi_77949 | TSDF cloud (pipeline) | 461 | 1.351 → 1.632 (+0.281) | 62% | 0.015 | -0.245 | -0.074 | 0.002 | 9.288 / 11.376 |
| thingi_77949 | clean GT points (reference) | 710 | 1.214 → 1.545 (+0.331) | 64% | 0.045 | -0.152 | -0.056 | -0.000 | 6.583 / 7.051 |

### Is the E2 vertex motion a coherent field or noise?

Lengths in world units of the scene and in median start edge lengths. Neighbour cos = mean cosine between the displacements of the two ends of an edge (1 = they move together, 0 = unrelated); random pairs = the same for randomly re-paired vertices. Noise reference = the mean move Adam gives a vertex whose gradients are pure noise at TS+'s vertex learning rate (0.0015 → 0.000015 world units per step, exponential, from iteration 1,000; `noise_reference()` in `scripts/tsplus_report.py`).

| shape | start mesh | median start edge | mean move | median move (edges) | vertices moved > 1 edge | neighbour cos (random pairs) | noise reference mean move | mean move / reference | surface area / GT area, start → E2 | E2 area never in front |
|---|---|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | 0.0535 | 0.1255 | 2.0 | 87% | 0.062 (0.009) | 0.1172 | 1.07 | 1.06 → 14.29 | 33% |
| thingi_105924 | clean GT points (reference) | 0.0560 | 0.1139 | 1.9 | 85% | -0.006 (0.005) | 0.1172 | 0.97 | 1.06 → 6.95 | 19% |
| thingi_697228 | TSDF cloud (pipeline) | 0.0553 | 0.1520 | 2.2 | 89% | 0.064 (-0.008) | 0.1172 | 1.30 | 1.05 → 20.59 | 21% |
| thingi_697228 | clean GT points (reference) | 0.0547 | 0.1160 | 2.0 | 85% | 0.000 (0.003) | 0.1172 | 0.99 | 1.08 → 7.74 | 34% |
| thingi_77949 | TSDF cloud (pipeline) | 0.0447 | 0.1464 | 2.2 | 90% | 0.141 (0.015) | 0.1172 | 1.25 | 1.77 → 68.59 | 22% |
| thingi_77949 | clean GT points (reference) | 0.0378 | 0.0918 | 2.2 | 91% | 0.018 (0.019) | 0.1172 | 0.78 | 1.22 → 10.16 | 15% |

### Normal supervision check (`scripts/tsplus_normal_check.py`)

TS+ compares its rendered normal (camera frame, x right / y down / z forward, flipped to face the camera) with the Metric3D map as Metric3D outputs it (loss 1 - cos, weight 0.05 from iteration 5,000). Here the GT mesh's normals, rendered in that convention for the 12 training views, against our Metric3D maps; the sign flips test the convention (the identity +++ should win).

| shape | object pixels | mean cos | TS+ normal loss | angle p50 | angle p90 | < 30° | best of 8 sign flips (cos) |
|---|---|---|---|---|---|---|---|
| thingi_105924 | 1,126,445 | 0.972 | 0.028 | 5.3° | 17.6° | 95% | +++ (0.972) |
| thingi_697228 | 1,369,008 | 0.979 | 0.021 | 7.3° | 16.3° | 98% | +++ (0.979) |
| thingi_77949 | 759,825 | 0.967 | 0.033 | 8.3° | 21.1° | 95% | +++ (0.967) |

### Held-out PSNR during training (TS+'s training_report, every 1000 iterations)

| shape | start mesh | run | it 1,000 | it 5,000 | it 10,000 | it 20,000 | it 25,000 | it 30,000 |
|---|---|---|---|---|---|---|---|---|
| thingi_105924 | TSDF cloud (pipeline) | E1 | 19.52 | 20.78 | 21.19 | 21.41 | 21.13 | 20.44 |
| thingi_105924 | TSDF cloud (pipeline) | E2 | 19.52 | 29.64 | 28.03 | 24.98 | 24.26 | 23.75 |
| thingi_105924 | clean GT points (reference) | E1 | 20.92 | 21.88 | 22.14 | 22.13 | 21.66 | 20.73 |
| thingi_105924 | clean GT points (reference) | E2 | 20.92 | 29.65 | 29.62 | 28.42 | 27.59 | 26.83 |
| thingi_697228 | TSDF cloud (pipeline) | E1 | 13.96 | 19.80 | 20.61 | 20.87 | 20.10 | 18.88 |
| thingi_697228 | TSDF cloud (pipeline) | E2 | 13.96 | 28.67 | 25.18 | 22.82 | 22.69 | 21.98 |
| thingi_697228 | clean GT points (reference) | E1 | 19.57 | 21.48 | 22.08 | 23.02 | 22.30 | 20.65 |
| thingi_697228 | clean GT points (reference) | E2 | 19.57 | 28.69 | 28.59 | 27.34 | 26.48 | 25.76 |
| thingi_77949 | TSDF cloud (pipeline) | E1 | 16.64 | 22.09 | 22.90 | 23.74 | 23.24 | 22.41 |
| thingi_77949 | TSDF cloud (pipeline) | E2 | 16.65 | 32.38 | 28.07 | 25.36 | 24.97 | 24.42 |
| thingi_77949 | clean GT points (reference) | E1 | 16.93 | 22.28 | 23.03 | 25.49 | 25.71 | 24.89 |
| thingi_77949 | clean GT points (reference) | E2 | 16.93 | 32.76 | 32.81 | 31.69 | 30.83 | 30.01 |

## Figures

**thingi_105924, start mesh from TSDF cloud (pipeline)**

![thingi_105924 tsdf](figures/2026-12-10_routeA_thingi_105924_tsdf.jpg)

**thingi_105924, start mesh from clean GT points (reference)**

![thingi_105924 gtref](figures/2026-12-10_routeA_thingi_105924_gtref.jpg)

**thingi_697228, start mesh from TSDF cloud (pipeline)**

![thingi_697228 tsdf](figures/2026-12-10_routeA_thingi_697228_tsdf.jpg)

**thingi_697228, start mesh from clean GT points (reference)**

![thingi_697228 gtref](figures/2026-12-10_routeA_thingi_697228_gtref.jpg)

**thingi_77949, start mesh from TSDF cloud (pipeline)**

![thingi_77949 tsdf](figures/2026-12-10_routeA_thingi_77949_tsdf.jpg)

**thingi_77949, start mesh from clean GT points (reference)**

![thingi_77949 gtref](figures/2026-12-10_routeA_thingi_77949_gtref.jpg)

