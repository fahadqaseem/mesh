# Route A on ShapeNet: vertices frozen vs the best variant of step 2 (2026-12-11)

<!-- interp -->
**Read this first (hand-written, 11 Dec 03:30).** The generated tables below average all 10 runs per variant,
including the TSDF starts of the skateboard and the lamp, whose VGGT cameras failed (RMS 2.7 / 2.0 after Sim(3)):
those start meshes are not the object. They also keep step 2's template labels ("procedural texture"; "Valid: none",
because the rule is defined on procedural runs); these runs use the objects' own material colours. The means
without the failed starts (8 runs per variant: 5 GT + 3 TSDF starts) are in `2026-12-11_meeting_summary.md`,
section 6, and in `docs/experiments.md` (routeA_shapenet entry). The held-out photos were re-rendered in the
training photos' draw order and every run re-scored (shapenet_heldout_fix entry).

- **TSDF starts (guitar, laptop, bench):** Chamfer a5 x0.59 (4% flipped), c5 x0.40 (19%), E2bg x0.31 (41%): stronger
  cleaning than on Thingi, but only a5 stays under the 5% flip rule. The gain is shape change (floaters removed):
  the final meshes barely move under a Sim(3) ICP.
- **GT starts:** after ICP a5 x0.96, c5 x0.96 (guitar and lamp x0.91-0.93, laptop none): a small refinement Thingi did
  not show, with GT cameras (VGGT-camera runs: `outputs/routeA_shapenet_vggtcam`).
- **Appearance, on the object:** E2bg +7.88 dB, a5 +3.16, c5 +1.97 over frozen; held-out whole image E2bg 32.42,
  c5 26.40, a5 25.96, E1 24.68.
- **Colour edges:** E2bg puts edges on the material boundaries: +0.05 over the procedural-texture control from the GT
  starts (guitar, lamp, laptop +0.08 to +0.11; bench +0.01; skateboard -0.05); a5 and c5 none.
<!-- /interp -->

## Set-up

Triangle Splatting+ started from the MeshFlow mesh, faces fixed (as in `2026-12-10_routeA_tsplus.md`), now on the v24 rig chosen in step 1 (`2026-12-10_rigs.md`), tested on 8 held-out views no run trains on. Shapes: shapenet_03467517_e0d1720034ed6333, shapenet_04225987_e7c330f4c4421dbb, shapenet_03642806_3e9af28eb2d6e216, shapenet_03636649_4ac2d95bbb9c03d1, shapenet_02828884_1bace34d2c1dc49b; start meshes: MeshFlow (seed 0) on an FPS pick of 4,096 points of the rig's TSDF cloud (pipeline) or of clean GT samples (reference); colours from the TSDF cloud. 30k iterations, TS+ defaults otherwise (`slurm/routeA2.sbatch`, `scripts/tsplus_from_mesh.py`).

| variant | what changes |
|---|---|
| E1 | vertices frozen: colours and opacities only (as before) |
| E1bg | E1 with E2bg's random background: the frozen baseline of every random-background variant (added after the smoke test, job 43643607: with the vertices still frozen, the random background alone gave +3.3 dB held-out PSNR at 500 iterations, so E1 alone would credit the vertex motion with the background's gain) |
| E2 | vertices move at TS+'s vertex learning rate 0.0015 -> 0.000015, from iteration 1k (as before) |
| E2bg | + a random background colour every iteration; the photo is composited on the same colour with its alpha, so near-white triangles over the background cost something |
| E2bgslow | + vertex learning rate x0.1 and vertices frozen until 5k, where E1's held-out PSNR has made 72-87% of its gain (first Route A runs) |
| (a) | + penalty on the umbrella Laplacian of the displacement V - V0: coherent moves are free |
| (b) | + every vertex moves only along its start normal: V = V0 + t n0, Adam on the scalar t; no sliding |
| (c) | + penalty on the umbrella Laplacian of V itself: the classic smoothing, shrinks and rounds |
| (d) | Large Steps (Nicolet et al. 2021, `largesteps`): u = (I + 19 L) V optimised by AdamUniform, random background, frozen until 5k |

(a) and (c) weights: lambda = g_rms / (kappa x median edge), g_rms the RMS photometric vertex gradient over the 500 iterations before the vertices move; kappa 0.05 (strong) and 0.5 (weak). (d) at the paper's step size 3e-2 and at 3e-3, both decayed x1/100 over 30k like TS+'s vertex rate. No strengths were given for (a), (c) and (d), so each runs at two.

Best variant (rule fixed before the runs): mean flipped faces < 5% and Chamfer after / before <= 1.05 over the procedural runs, then the highest held-out PSNR. Valid: none; best: None. The before/after figure shows (c) umbrella Laplacian of V, kappa 0.5 (c5), the best variant of step 2 (`--best`); on these shapes it is not valid by the rule.

## Tables

### All variants: mean over 5 shapes x 2 start meshes (procedural texture)

Held-out = the 8 views of `data/scenes_heldout` (no run trains on them), TS+'s own render.py + metrics.py. Chamfer (protocol v1, x100 frame) of the mesh after training over the start mesh's: below 1 = closer to the true surface. Gain over frozen = held-out PSNR minus that of the frozen run with the same shape, start and background (E1 for E2, E1 + random background for the others), paired per run: what moving the vertices adds. PSNR on the object = over the pixels inside the true silhouette only (alpha masks of the held-out renders); error outside the object = share of the held-out squared error on true background, where leftover triangles show (faces are fixed, so they cannot be pruned; with a white training background they can turn white, with a random one they cannot). Flipped = faces whose normal reversed against the start. Area / start = surface area after over before (folds and fly-away triangles add area). Move / noise ref. = mean vertex move over the mean move of a pure Adam random walk at that variant's learning rate (1 = indistinguishable from noise). Neighbour cos = mean cosine between the moves of the two ends of each edge (0 = unrelated, 1 = rigid).

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 10 | 24.10 | 0.00 | 15.15 | 12 | 0.911 | 0.106 | 1.000 | 0.555 | 0.752 | 0.0 | 5.6 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 10 | 20.44 | 0.00 | 16.19 | 57 | 0.870 | 0.152 | 1.000 | 0.555 | 0.752 | 0.0 | 5.6 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 10 | 25.38 | 4.94 | 17.65 | 32 | 0.924 | 0.101 | 0.828 | 0.644 | 0.793 | 13.1 | 25.3 | 0.71 | 2.20 | 6.04 | 0.48 | 3.3 |
| (a) Laplacian of V - V0, kappa 0.5 | 10 | 25.01 | 4.57 | 18.62 | 44 | 0.917 | 0.114 | 0.882 | 0.636 | 0.772 | 6.1 | 21.4 | 0.90 | 1.57 | 4.31 | 0.63 | 3.3 |
| E2 + random background | 10 | 30.28 | 9.83 | 22.38 | 29 | 0.959 | 0.052 | 0.823 | 0.715 | 0.764 | 45.1 | 49.9 | 10.02 | 6.78 | 0.96 | 0.21 | 3.3 |

### Start mesh from the TSDF cloud (pipeline): mean over 5 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 5 | 22.79 | 0.00 | 13.88 | 12 | 0.906 | 0.126 | 1.000 | 0.285 | 0.695 | 0.0 | 7.3 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 5 | 15.62 | 0.00 | 14.98 | 86 | 0.823 | 0.221 | 1.000 | 0.285 | 0.695 | 0.0 | 7.3 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 5 | 22.68 | 7.07 | 15.19 | 33 | 0.909 | 0.126 | 0.716 | 0.418 | 0.735 | 22.8 | 45.9 | 0.35 | 3.48 | 9.63 | 0.37 | 3.3 |
| (a) Laplacian of V - V0, kappa 0.5 | 5 | 21.29 | 5.68 | 16.05 | 51 | 0.891 | 0.154 | 0.826 | 0.400 | 0.704 | 11.4 | 38.6 | 0.57 | 2.32 | 6.44 | 0.53 | 3.4 |
| E2 + random background | 5 | 26.92 | 11.30 | 18.82 | 24 | 0.951 | 0.069 | 0.693 | 0.526 | 0.675 | 43.8 | 63.2 | 3.14 | 6.56 | 0.93 | 0.25 | - |

### Start mesh from the clean GT points (reference): mean over 5 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 5 | 25.41 | 0.00 | 16.42 | 11 | 0.917 | 0.086 | 1.000 | 0.825 | 0.809 | 0.0 | 3.8 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 5 | 25.27 | 0.00 | 17.40 | 29 | 0.916 | 0.084 | 1.000 | 0.825 | 0.809 | 0.0 | 3.8 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 5 | 28.08 | 2.81 | 20.11 | 32 | 0.939 | 0.077 | 0.939 | 0.870 | 0.851 | 3.4 | 4.8 | 1.08 | 0.92 | 2.45 | 0.59 | - |
| (a) Laplacian of V - V0, kappa 0.5 | 5 | 28.73 | 3.46 | 21.18 | 36 | 0.942 | 0.073 | 0.937 | 0.873 | 0.840 | 0.8 | 4.2 | 1.23 | 0.82 | 2.18 | 0.73 | 3.2 |
| E2 + random background | 5 | 33.63 | 8.36 | 25.94 | 34 | 0.967 | 0.035 | 0.954 | 0.904 | 0.854 | 46.3 | 36.5 | 16.90 | 7.00 | 1.00 | 0.18 | 3.3 |

### Chamfer during training: start, lowest, and at the end (mean over the procedural runs)

From the vertices saved every 500 iterations (protocol v1, as before / after). The lowest point is what a stop at the right iteration would give; it needs a stopping rule that does not see the GT. Never below the start = runs whose Chamfer never went below the start mesh's (their lowest is the start); the iteration of the lowest is the median over the other runs.

| variant | at start | lowest | never below the start | iteration of lowest (median) | F1@0.01 there | end (30k) | held-out PSNR there |
|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 18.366 | 18.366 | 10 of 10 | - | 0.555 | 18.366 | 19.26 |
| E1 + random background (vertices frozen) | 18.366 | 18.366 | 10 of 10 | - | 0.555 | 18.366 | 19.26 |
| (c) umbrella Laplacian of V, kappa 0.5 | 18.366 | 16.961 | 0 of 10 | 25250 | 0.644 | 19.868 | 22.00 |
| (a) Laplacian of V - V0, kappa 0.5 | 18.366 | 17.316 | 1 of 10 | 22500 | 0.644 | 20.198 | 22.06 |
| E2 + random background | 18.366 | 16.678 | 2 of 10 | 13000 | 0.723 | 20.827 | 24.31 |

### Held-out PSNR: peak during training and at the end (mean over the procedural runs)

| variant | at start | peak | iteration of peak (median) | end (30k) |
|---|---|---|---|---|
| E1: vertices frozen | 19.26 | 21.67 | 25750 | 21.53 |
| E1 + random background (vertices frozen) | 19.26 | 20.93 | 8750 | 18.69 |
| (c) umbrella Laplacian of V, kappa 0.5 | 19.26 | 22.73 | 23500 | 22.28 |
| (a) Laplacian of V - V0, kappa 0.5 | 19.26 | 22.91 | 24000 | 22.19 |
| E2 + random background | 19.29 | 25.41 | 24250 | 25.18 |

### Smoothing weight of (a) and (c): lambda = g_rms / (kappa x median edge)

| run | kappa | g_rms (photometric vertex gradient, 500 its before the vertices move) | median edge | lambda |
|---|---|---|---|---|
| shapenet_03467517_e0d1720034ed6333 tsdf c5 | 0.5 | 1.928e-06 | 0.0596 | 6.465e-05 |
| shapenet_03467517_e0d1720034ed6333 tsdf a5 | 0.5 | 1.922e-06 | 0.0596 | 6.448e-05 |
| shapenet_03467517_e0d1720034ed6333 gtref c5 | 0.5 | 1.187e-06 | 0.0233 | 0.0001017 |
| shapenet_03467517_e0d1720034ed6333 gtref a5 | 0.5 | 1.190e-06 | 0.0233 | 0.000102 |
| shapenet_04225987_e7c330f4c4421dbb tsdf c5 | 0.5 | 1.733e-09 | 0.1078 | 3.216e-08 |
| shapenet_04225987_e7c330f4c4421dbb tsdf a5 | 0.5 | 1.727e-09 | 0.1078 | 3.204e-08 |
| shapenet_04225987_e7c330f4c4421dbb gtref c5 | 0.5 | 1.236e-06 | 0.0264 | 9.357e-05 |
| shapenet_04225987_e7c330f4c4421dbb gtref a5 | 0.5 | 1.249e-06 | 0.0264 | 9.46e-05 |
| shapenet_03642806_3e9af28eb2d6e216 tsdf c5 | 0.5 | 1.687e-06 | 0.0539 | 6.254e-05 |
| shapenet_03642806_3e9af28eb2d6e216 tsdf a5 | 0.5 | 1.680e-06 | 0.0539 | 6.229e-05 |
| shapenet_03642806_3e9af28eb2d6e216 gtref c5 | 0.5 | 1.798e-06 | 0.0404 | 8.895e-05 |
| shapenet_03642806_3e9af28eb2d6e216 gtref a5 | 0.5 | 1.794e-06 | 0.0404 | 8.875e-05 |
| shapenet_03636649_4ac2d95bbb9c03d1 tsdf c5 | 0.5 | 8.704e-09 | 0.1045 | 1.666e-07 |
| shapenet_03636649_4ac2d95bbb9c03d1 tsdf a5 | 0.5 | 8.995e-09 | 0.1045 | 1.721e-07 |
| shapenet_03636649_4ac2d95bbb9c03d1 gtref c5 | 0.5 | 1.044e-06 | 0.0208 | 0.0001002 |
| shapenet_03636649_4ac2d95bbb9c03d1 gtref a5 | 0.5 | 1.051e-06 | 0.0208 | 0.0001009 |
| shapenet_02828884_1bace34d2c1dc49b tsdf c5 | 0.5 | 1.807e-06 | 0.0606 | 5.967e-05 |
| shapenet_02828884_1bace34d2c1dc49b tsdf a5 | 0.5 | 1.810e-06 | 0.0606 | 5.975e-05 |
| shapenet_02828884_1bace34d2c1dc49b gtref c5 | 0.5 | 2.326e-06 | 0.0512 | 9.093e-05 |
| shapenet_02828884_1bace34d2c1dc49b gtref a5 | 0.5 | 2.324e-06 | 0.0512 | 9.087e-05 |

### Every run

Train min with * : the run shared its GPU with other runs, up to 4 at once (`slurm/routeA2_packed.sbatch`, `slurm/routeA2_queue.sbatch`, when only one GPU was free), which makes training up to 2.5x slower; the per-variant tables average only the runs that had a GPU (L40S or H200) to themselves. Scores do not depend on it.

| shape | start | variant | V / T | PSNR | SSIM | LPIPS | Chamfer before -> after | F1@0.01 after | flipped % | area / start | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shapenet_03467517_e0d1720034ed6333 | tsdf | E1 | 1,532 / 2,556 | 28.04 | 0.944 | 0.081 | 4.173 -> 4.173 | 0.711 | 0.0 | 1.00 | 11.7 * |
| shapenet_03467517_e0d1720034ed6333 | tsdf | E1bg | 1,532 / 2,556 | 19.66 | 0.891 | 0.147 | 4.173 -> 4.173 | 0.711 | 0.0 | 1.00 | 11.8 * |
| shapenet_03467517_e0d1720034ed6333 | tsdf | c5 | 1,532 / 2,556 | 28.64 | 0.955 | 0.062 | 4.173 -> 1.440 | 0.892 | 28.3 | 0.57 | 11.8 * |
| shapenet_03467517_e0d1720034ed6333 | tsdf | a5 | 1,532 / 2,556 | 27.39 | 0.941 | 0.106 | 4.173 -> 1.784 | 0.898 | 5.8 | 0.99 | 11.8 * |
| shapenet_03467517_e0d1720034ed6333 | tsdf | E2bg | 1,532 / 2,556 | 33.27 | 0.974 | 0.036 | 4.173 -> 1.383 | 0.938 | 36.1 | 4.69 | 11.7 * |
| shapenet_03467517_e0d1720034ed6333 | gtref | E1 | 3,645 / 10,092 | 29.38 | 0.947 | 0.057 | 1.762 -> 1.762 | 0.724 | 0.0 | 1.00 | 11.5 * |
| shapenet_03467517_e0d1720034ed6333 | gtref | E1bg | 3,645 / 10,092 | 29.09 | 0.946 | 0.056 | 1.762 -> 1.762 | 0.724 | 0.0 | 1.00 | 11.6 * |
| shapenet_03467517_e0d1720034ed6333 | gtref | c5 | 3,645 / 10,092 | 32.67 | 0.966 | 0.052 | 1.762 -> 1.591 | 0.785 | 2.2 | 1.17 | 11.6 * |
| shapenet_03467517_e0d1720034ed6333 | gtref | a5 | 3,645 / 10,092 | 32.75 | 0.967 | 0.052 | 1.762 -> 1.617 | 0.769 | 1.7 | 1.26 | 11.8 * |
| shapenet_03467517_e0d1720034ed6333 | gtref | E2bg | 3,645 / 10,092 | 36.63 | 0.979 | 0.027 | 1.762 -> 1.385 | 0.935 | 46.0 | 14.85 | 12.0 * |
| shapenet_04225987_e7c330f4c4421dbb | tsdf | E1 | 279 / 564 | 23.58 | 0.973 | 0.069 | 73.704 -> 73.704 | 0.000 | 0.0 | 1.00 | 12.0 * |
| shapenet_04225987_e7c330f4c4421dbb | tsdf | E1bg | 279 / 564 | 17.72 | 0.929 | 0.134 | 73.704 -> 73.704 | 0.000 | 0.0 | 1.00 | 11.9 * |
| shapenet_04225987_e7c330f4c4421dbb | tsdf | c5 | 279 / 564 | 23.36 | 0.969 | 0.081 | 73.704 -> 88.790 | 0.000 | 22.9 | 0.07 | 10.7 * |
| shapenet_04225987_e7c330f4c4421dbb | tsdf | a5 | 279 / 564 | 23.34 | 0.968 | 0.086 | 73.704 -> 87.343 | 0.000 | 20.4 | 0.08 | 10.8 * |
| shapenet_04225987_e7c330f4c4421dbb | tsdf | E2bg | 279 / 564 | 23.49 | 0.973 | 0.070 | 73.704 -> 99.795 | 0.000 | 48.4 | 0.20 | 10.8 * |
| shapenet_04225987_e7c330f4c4421dbb | gtref | E1 | 3,644 / 10,772 | 28.34 | 0.968 | 0.050 | 1.481 -> 1.481 | 0.862 | 0.0 | 1.00 | 10.8 * |
| shapenet_04225987_e7c330f4c4421dbb | gtref | E1bg | 3,644 / 10,772 | 29.08 | 0.968 | 0.049 | 1.481 -> 1.481 | 0.862 | 0.0 | 1.00 | 5.9 * |
| shapenet_04225987_e7c330f4c4421dbb | gtref | c5 | 3,644 / 10,772 | 30.98 | 0.978 | 0.044 | 1.481 -> 1.431 | 0.916 | 2.3 | 0.98 | 5.9 * |
| shapenet_04225987_e7c330f4c4421dbb | gtref | a5 | 3,644 / 10,772 | 31.15 | 0.979 | 0.044 | 1.481 -> 1.392 | 0.935 | 0.6 | 1.08 | 3.2 |
| shapenet_04225987_e7c330f4c4421dbb | gtref | E2bg | 3,644 / 10,772 | 35.64 | 0.989 | 0.019 | 1.481 -> 1.369 | 0.958 | 46.8 | 22.94 | 3.3 |
| shapenet_03642806_3e9af28eb2d6e216 | tsdf | E1 | 3,851 / 9,037 | 20.11 | 0.832 | 0.203 | 10.532 -> 10.532 | 0.205 | 0.0 | 1.00 | 6.4 * |
| shapenet_03642806_3e9af28eb2d6e216 | tsdf | E1bg | 3,851 / 9,037 | 13.88 | 0.772 | 0.268 | 10.532 -> 10.532 | 0.205 | 0.0 | 1.00 | 6.4 * |
| shapenet_03642806_3e9af28eb2d6e216 | tsdf | c5 | 3,851 / 9,037 | 19.68 | 0.852 | 0.170 | 10.532 -> 5.166 | 0.427 | 11.4 | 0.61 | 3.3 |
| shapenet_03642806_3e9af28eb2d6e216 | tsdf | a5 | 3,851 / 9,037 | 17.67 | 0.829 | 0.203 | 10.532 -> 6.689 | 0.366 | 3.6 | 0.86 | 3.4 |
| shapenet_03642806_3e9af28eb2d6e216 | tsdf | E2bg | 3,851 / 9,037 | 29.15 | 0.920 | 0.086 | 10.532 -> 3.711 | 0.697 | 45.9 | 8.66 | 6.7 * |
| shapenet_03642806_3e9af28eb2d6e216 | gtref | E1 | 4,002 / 9,590 | 23.10 | 0.869 | 0.146 | 3.098 -> 3.098 | 0.804 | 0.0 | 1.00 | 6.6 * |
| shapenet_03642806_3e9af28eb2d6e216 | gtref | E1bg | 4,002 / 9,590 | 22.76 | 0.873 | 0.141 | 3.098 -> 3.098 | 0.804 | 0.0 | 1.00 | 5.3 * |
| shapenet_03642806_3e9af28eb2d6e216 | gtref | c5 | 4,002 / 9,590 | 25.94 | 0.891 | 0.134 | 3.098 -> 3.066 | 0.782 | 0.7 | 0.99 | 9.3 * |
| shapenet_03642806_3e9af28eb2d6e216 | gtref | a5 | 4,002 / 9,590 | 26.05 | 0.892 | 0.133 | 3.098 -> 3.065 | 0.784 | 0.4 | 1.05 | 11.4 * |
| shapenet_03642806_3e9af28eb2d6e216 | gtref | E2bg | 4,002 / 9,590 | 30.53 | 0.926 | 0.073 | 3.098 -> 3.671 | 0.744 | 46.3 | 22.92 | 12.0 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | tsdf | E1 | 1,940 / 3,194 | 19.96 | 0.947 | 0.099 | 77.920 -> 77.920 | 0.000 | 0.0 | 1.00 | 11.0 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | tsdf | E1bg | 1,940 / 3,194 | 11.21 | 0.761 | 0.324 | 77.920 -> 77.920 | 0.000 | 0.0 | 1.00 | 11.4 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | tsdf | c5 | 1,940 / 3,194 | 19.26 | 0.910 | 0.177 | 77.920 -> 91.253 | 0.000 | 33.1 | 0.04 | 11.4 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | tsdf | a5 | 1,940 / 3,194 | 19.07 | 0.893 | 0.200 | 77.920 -> 91.575 | 0.000 | 24.3 | 0.07 | 11.3 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | tsdf | E2bg | 1,940 / 3,194 | 19.87 | 0.945 | 0.105 | 77.920 -> 91.942 | 0.000 | 46.8 | 0.02 | 11.4 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | gtref | E1 | 3,497 / 12,703 | 25.79 | 0.960 | 0.049 | 1.382 -> 1.382 | 0.843 | 0.0 | 1.00 | 10.1 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | gtref | E1bg | 3,497 / 12,703 | 25.14 | 0.958 | 0.045 | 1.382 -> 1.382 | 0.843 | 0.0 | 1.00 | 9.2 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | gtref | c5 | 3,497 / 12,703 | 26.53 | 0.969 | 0.045 | 1.382 -> 1.231 | 0.892 | 9.9 | 0.89 | 9.2 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | gtref | a5 | 3,497 / 12,703 | 27.71 | 0.971 | 0.044 | 1.382 -> 1.202 | 0.909 | 1.0 | 1.13 | 10.4 * |
| shapenet_03636649_4ac2d95bbb9c03d1 | gtref | E2bg | 3,497 / 12,703 | 35.61 | 0.993 | 0.015 | 1.382 -> 1.381 | 0.885 | 48.1 | 17.45 | 11.9 * |
| shapenet_02828884_1bace34d2c1dc49b | tsdf | E1 | 3,721 / 8,447 | 22.26 | 0.834 | 0.178 | 7.585 -> 7.585 | 0.510 | 0.0 | 1.00 | 12.0 * |
| shapenet_02828884_1bace34d2c1dc49b | tsdf | E1bg | 3,721 / 8,447 | 15.61 | 0.763 | 0.231 | 7.585 -> 7.585 | 0.510 | 0.0 | 1.00 | 12.0 * |
| shapenet_02828884_1bace34d2c1dc49b | tsdf | c5 | 3,721 / 8,447 | 22.48 | 0.861 | 0.140 | 7.585 -> 2.800 | 0.771 | 18.5 | 0.46 | 11.6 * |
| shapenet_02828884_1bace34d2c1dc49b | tsdf | a5 | 3,721 / 8,447 | 18.99 | 0.824 | 0.177 | 7.585 -> 5.351 | 0.736 | 3.0 | 0.86 | 11.7 * |
| shapenet_02828884_1bace34d2c1dc49b | tsdf | E2bg | 3,721 / 8,447 | 28.81 | 0.941 | 0.047 | 7.585 -> 1.866 | 0.994 | 41.8 | 2.13 | 10.5 * |
| shapenet_02828884_1bace34d2c1dc49b | gtref | E1 | 3,555 / 8,555 | 20.44 | 0.841 | 0.129 | 2.026 -> 2.026 | 0.893 | 0.0 | 1.00 | 8.3 * |
| shapenet_02828884_1bace34d2c1dc49b | gtref | E1bg | 3,555 / 8,555 | 20.30 | 0.835 | 0.128 | 2.026 -> 2.026 | 0.893 | 0.0 | 1.00 | 8.3 * |
| shapenet_02828884_1bace34d2c1dc49b | gtref | c5 | 3,555 / 8,555 | 24.28 | 0.891 | 0.108 | 2.026 -> 1.916 | 0.973 | 1.8 | 1.38 | 8.4 * |
| shapenet_02828884_1bace34d2c1dc49b | gtref | a5 | 3,555 / 8,555 | 25.99 | 0.903 | 0.091 | 2.026 -> 1.965 | 0.966 | 0.4 | 1.62 | 8.4 * |
| shapenet_02828884_1bace34d2c1dc49b | gtref | E2bg | 3,555 / 8,555 | 29.74 | 0.946 | 0.041 | 2.026 -> 1.770 | 0.998 | 44.4 | 6.35 | 9.9 * |

## Figures

![held-out PSNR over iterations](figures/2026-12-11_routeA_shapenet_curves.png)

![before / after, best variant](figures/2026-12-11_routeA_shapenet_before_after.jpg)

