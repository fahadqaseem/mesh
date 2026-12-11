# Route A on ShapeNet: vertices frozen vs the best variant of step 2 (2026-12-11)

<!-- interp -->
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
| E1: vertices frozen | 8 | 24.79 | 0.00 | 15.28 | 10 | 0.930 | 0.094 | 1.000 | 0.519 | 0.784 | 0.0 | 5.9 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 8 | 21.07 | 0.00 | 16.34 | 59 | 0.887 | 0.146 | 1.000 | 0.519 | 0.784 | 0.0 | 5.9 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 8 | 25.88 | 4.82 | 17.62 | 32 | 0.936 | 0.095 | 0.870 | 0.587 | 0.803 | 13.8 | 28.0 | 0.66 | 2.20 | 6.07 | 0.47 | 3.3 |
| (a) Laplacian of V - V0, kappa 0.5 | 7 | 25.35 | 4.86 | 18.08 | 37 | 0.924 | 0.118 | 0.896 | 0.536 | 0.783 | 8.1 | 28.1 | 0.77 | 1.76 | 4.83 | 0.58 | 3.3 |
| E2 + random background | 7 | 29.80 | 9.31 | 20.79 | 15 | 0.958 | 0.059 | 0.873 | 0.610 | 0.752 | 45.2 | 50.4 | 10.61 | 6.87 | 0.95 | 0.20 | 3.3 |

### Start mesh from the TSDF cloud (pipeline): mean over 5 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 4 | 22.92 | 0.00 | 13.30 | 8 | 0.924 | 0.113 | 1.000 | 0.229 | 0.706 | 0.0 | 8.3 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 4 | 15.62 | 0.00 | 14.24 | 85 | 0.838 | 0.218 | 1.000 | 0.229 | 0.706 | 0.0 | 8.3 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 4 | 22.74 | 7.12 | 14.53 | 29 | 0.922 | 0.122 | 0.803 | 0.330 | 0.732 | 23.9 | 51.0 | 0.32 | 3.55 | 9.87 | 0.35 | 3.3 |
| (a) Laplacian of V - V0, kappa 0.5 | 4 | 21.87 | 6.25 | 15.08 | 42 | 0.908 | 0.149 | 0.856 | 0.316 | 0.706 | 13.5 | 46.3 | 0.50 | 2.48 | 6.90 | 0.48 | 3.4 |
| E2 + random background | 4 | 26.44 | 10.83 | 17.24 | 15 | 0.953 | 0.074 | 0.804 | 0.409 | 0.657 | 44.3 | 65.5 | 3.39 | 6.41 | 0.90 | 0.25 | - |

### Start mesh from the clean GT points (reference): mean over 5 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 4 | 26.65 | 0.00 | 17.26 | 13 | 0.936 | 0.076 | 1.000 | 0.808 | 0.862 | 0.0 | 3.4 | 1.00 | 0.00 | - | - | - |
| E1 + random background (vertices frozen) | 4 | 26.52 | 0.00 | 18.43 | 33 | 0.936 | 0.073 | 1.000 | 0.808 | 0.862 | 0.0 | 3.4 | 1.00 | 0.00 | - | - | - |
| (c) umbrella Laplacian of V, kappa 0.5 | 4 | 29.03 | 2.51 | 20.71 | 34 | 0.951 | 0.069 | 0.938 | 0.844 | 0.874 | 3.8 | 5.0 | 1.01 | 0.85 | 2.27 | 0.60 | - |
| (a) Laplacian of V - V0, kappa 0.5 | 3 | 29.99 | 3.01 | 22.09 | 31 | 0.946 | 0.077 | 0.949 | 0.829 | 0.885 | 0.9 | 3.7 | 1.13 | 0.81 | 2.06 | 0.72 | 3.2 |
| E2 + random background | 3 | 34.27 | 7.29 | 25.52 | 15 | 0.965 | 0.039 | 0.965 | 0.879 | 0.879 | 46.4 | 30.3 | 20.24 | 7.49 | 1.02 | 0.14 | 3.3 |

### Chamfer during training: start, lowest, and at the end (mean over the procedural runs)

From the vertices saved every 500 iterations (protocol v1, as before / after). The lowest point is what a stop at the right iteration would give; it needs a stopping rule that does not see the GT. Never below the start = runs whose Chamfer never went below the start mesh's (their lowest is the start); the iteration of the lowest is the median over the other runs.

| variant | at start | lowest | never below the start | iteration of lowest (median) | F1@0.01 there | end (30k) | held-out PSNR there |
|---|---|---|---|---|---|---|---|
| E1: vertices frozen | 21.756 | 21.756 | 8 of 8 | - | 0.519 | 21.756 | 19.21 |
| E1 + random background (vertices frozen) | 21.756 | 21.756 | 8 of 8 | - | 0.519 | 21.756 | 19.21 |
| (c) umbrella Laplacian of V, kappa 0.5 | 21.756 | 20.620 | 0 of 8 | 23000 | 0.587 | 24.246 | 21.80 |
| (a) Laplacian of V - V0, kappa 0.5 | 24.667 | 23.644 | 1 of 7 | 20000 | 0.543 | 27.638 | 21.06 |
| E2 + random background | 24.667 | 23.125 | 2 of 7 | 16000 | 0.620 | 29.037 | 21.47 |

### Held-out PSNR: peak during training and at the end (mean over the procedural runs)

| variant | at start | peak | iteration of peak (median) | end (30k) |
|---|---|---|---|---|
| E1: vertices frozen | 19.21 | 21.94 | 25750 | 21.82 |
| E1 + random background (vertices frozen) | 19.21 | 21.14 | 8750 | 18.95 |
| (c) umbrella Laplacian of V, kappa 0.5 | 19.21 | 22.65 | 25250 | 22.25 |
| (a) Laplacian of V - V0, kappa 0.5 | 18.89 | 22.01 | 24000 | 21.49 |
| E2 + random background | 18.89 | 22.58 | 25500 | 22.51 |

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

## Figures

![held-out PSNR over iterations](figures/2026-12-11_routeA_shapenet_curves.png)

![before / after, best variant](figures/2026-12-11_routeA_shapenet_before_after.jpg)

