# Normal-only smoothing (e) with a fold guard (11 Dec plan, item 3) (2026-12-11)

<!-- interp -->
**Verdict (item 3): no clean pass.** The fold guard does what it should against flips (0.0-0.1% flipped faces in
every guarded run, against 44% for E2bg and e5nf), but none of the guarded variants keeps both the colour-edge
effect and the geometry:

- **e5** (normal-part Laplacian, kappa 0.5, guard from 90 deg) keeps about a third of E2bg's colour-edge effect
  (+0.035 TSDF / +0.030 GT start, E2bg +0.104 / +0.106) at 0.1% flipped faces, but it fails the geometry rule set
  before the runs: Chamfer after / before 1.28 over the procedural runs (1.41 from the GT start), NC 0.90 -> 0.72,
  37% of faces with aspect ratio >= 10. Sliding along the surface is free, so vertices bunch up into slivers; the
  guard stops them turning over, not thinning.
- **e05** (kappa 0.05) and **e5g60** (guard from 60 deg) are the same picture with a smaller effect (+0.014 to
  +0.025) and Chamfer x1.22-1.26.
- **e5slow** (e5 on E2bgslow) is the only (e) run inside the rule (Chamfer 0.94, 0.0% flipped, held-out PSNR 27.30
  vs c5 27.79 and a5 26.42), but its colour-edge effect is gone (+0.006 / +0.003), like a5 and c5.
- **E2bgfg** (the guard alone, no smoothing) keeps +0.064 / +0.062 with 0.0% flipped faces, at the worst geometry
  of the set (Chamfer x1.30, x1.63 on the patch GT start; NC 0.60): the guard alone is not a regulariser.
- **e5nf** (no guard) has the best numbers apart from the flips (Chamfer 0.87, F1 0.79, effect +0.087 / +0.090) and
  44% flipped faces, the same flip share as E2bg.

So the trade-off of step 2 holds with (e) too: whatever lets edges slide onto colour boundaries also lets the
mesh degrade (flips without the guard, slivers and rough normals with it). Per the plan, (e) is not run on the
ShapeNet objects (the condition was the effect with < 5% flipped faces inside the geometry rule; e5 keeps a third of
the effect only outside it). The best variant by the fixed rule stays c5.
<!-- /interp -->

## Set-up

Triangle Splatting+ started from the MeshFlow mesh, faces fixed (as in `2026-12-10_routeA_tsplus.md`), now on the v24 rig chosen in step 1 (`2026-12-10_rigs.md`), tested on 8 held-out views no run trains on. Shapes: thingi_105924, thingi_105924 re-rendered with hard-edged colour patches; start meshes: MeshFlow (seed 0) on an FPS pick of 4,096 points of the rig's TSDF cloud (pipeline) or of clean GT samples (reference); colours from the TSDF cloud. 30k iterations, TS+ defaults otherwise (`slurm/routeA2.sbatch`, `scripts/tsplus_from_mesh.py`).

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

Best variant (rule fixed before the runs): mean flipped faces < 5% and Chamfer after / before <= 1.05 over the procedural runs, then the highest held-out PSNR. Valid: a5, c5, e5slow; best: c5.

## Tables

### All variants: mean over 1 shapes x 2 start meshes (procedural texture)

Held-out = the 8 views of `data/scenes_heldout` (no run trains on them), TS+'s own render.py + metrics.py. Chamfer (protocol v1, x100 frame) of the mesh after training over the start mesh's: below 1 = closer to the true surface. Gain over frozen = held-out PSNR minus that of the frozen run with the same shape, start and background (E1 for E2, E1 + random background for the others), paired per run: what moving the vertices adds. PSNR on the object = over the pixels inside the true silhouette only (alpha masks of the held-out renders); error outside the object = share of the held-out squared error on true background, where leftover triangles show (faces are fixed, so they cannot be pruned; with a white training background they can turn white, with a random one they cannot). Flipped = faces whose normal reversed against the start. Area / start = surface area after over before (folds and fly-away triangles add area). Move / noise ref. = mean vertex move over the mean move of a pure Adam random walk at that variant's learning rate (1 = indistinguishable from noise). Neighbour cos = mean cosine between the moves of the two ends of each edge (0 = unrelated, 1 = rigid).

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | 2 | 22.93 | 0.00 | 23.75 | 67 | 0.890 | 0.180 | 1.000 | 0.530 | 0.904 | 0.0 | 0.6 | 1.00 | 0.00 | - | - | 3.2 |
| E2 + random background | 2 | 30.99 | 8.06 | 26.43 | 4 | 0.930 | 0.146 | 1.034 | 0.628 | 0.845 | 44.1 | 27.1 | 6.74 | 7.62 | 0.98 | 0.00 | 3.8 |
| (a) Laplacian of V - V0, kappa 0.5 | 2 | 26.42 | 3.49 | 25.67 | 59 | 0.919 | 0.157 | 0.947 | 0.583 | 0.910 | 0.5 | 1.8 | 1.07 | 1.42 | 3.37 | 0.71 | 3.5 |
| (c) umbrella Laplacian of V, kappa 0.5 | 2 | 27.79 | 4.86 | 25.26 | 40 | 0.926 | 0.143 | 0.944 | 0.562 | 0.913 | 1.7 | 1.8 | 0.97 | 1.75 | 4.13 | 0.54 | 3.4 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | 2 | 27.10 | 4.16 | 24.15 | 33 | 0.903 | 0.186 | 1.281 | 0.545 | 0.722 | 0.0 | 37.3 | 2.64 | 5.39 | 0.69 | 0.28 | - |
| (e) normal-part Laplacian, kappa 0.05, fold guard | 2 | 25.09 | 2.15 | 23.91 | 56 | 0.885 | 0.202 | 1.261 | 0.502 | 0.734 | 0.0 | 34.9 | 2.62 | 4.81 | 0.61 | 0.24 | - |
| (e) kappa 0.5, fold guard, on E2bgslow | 2 | 27.30 | 4.36 | 25.32 | 48 | 0.912 | 0.173 | 0.939 | 0.591 | 0.852 | 0.0 | 25.9 | 1.31 | 2.39 | 5.66 | 0.05 | - |
| (e) kappa 0.5, fold guard from 60 degrees | 2 | 26.53 | 3.60 | 24.13 | 42 | 0.901 | 0.187 | 1.219 | 0.569 | 0.802 | 0.0 | 35.2 | 2.04 | 5.13 | 0.66 | 0.38 | - |
| (e) kappa 0.5, no fold guard | 2 | 29.36 | 6.43 | 25.95 | 27 | 0.918 | 0.160 | 0.871 | 0.787 | 0.904 | 44.5 | 33.1 | 5.86 | 7.36 | 0.94 | -0.01 | - |
| E2 + random background + fold guard only | 2 | 29.19 | 6.26 | 25.41 | 20 | 0.915 | 0.166 | 1.297 | 0.440 | 0.595 | 0.0 | 24.7 | 5.55 | 7.09 | 0.91 | 0.19 | - |

### Start mesh from the TSDF cloud (pipeline): mean over 1 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | 1 | 20.08 | 0.00 | 23.61 | 85 | 0.870 | 0.206 | 1.000 | 0.463 | 0.890 | 0.0 | 1.0 | 1.00 | 0.00 | - | - | 3.4 |
| E2 + random background | 1 | 31.03 | 10.95 | 26.44 | 3 | 0.929 | 0.147 | 0.893 | 0.631 | 0.848 | 44.2 | 28.1 | 6.44 | 7.46 | 0.95 | 0.02 | 3.7 |
| (a) Laplacian of V - V0, kappa 0.5 | 1 | 25.08 | 5.00 | 25.79 | 72 | 0.911 | 0.170 | 0.875 | 0.557 | 0.897 | 0.8 | 2.6 | 1.07 | 1.60 | 3.77 | 0.72 | 3.4 |
| (c) umbrella Laplacian of V, kappa 0.5 | 1 | 28.31 | 8.23 | 25.44 | 35 | 0.928 | 0.141 | 0.861 | 0.535 | 0.907 | 3.2 | 2.9 | 0.94 | 2.04 | 4.81 | 0.57 | 3.4 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | 1 | 27.64 | 7.56 | 24.41 | 29 | 0.905 | 0.185 | 1.147 | 0.559 | 0.736 | 0.0 | 38.4 | 2.86 | 5.34 | 0.68 | 0.27 | - |
| (e) normal-part Laplacian, kappa 0.05, fold guard | 1 | 24.91 | 4.83 | 24.00 | 59 | 0.881 | 0.204 | 1.156 | 0.490 | 0.741 | 0.0 | 35.5 | 2.87 | 4.89 | 0.63 | 0.23 | - |
| (e) kappa 0.5, fold guard, on E2bgslow | 1 | 27.09 | 7.01 | 25.40 | 51 | 0.908 | 0.179 | 0.869 | 0.558 | 0.833 | 0.0 | 26.4 | 1.38 | 2.52 | 5.95 | 0.07 | - |
| (e) kappa 0.5, fold guard from 60 degrees | 1 | 27.09 | 7.01 | 24.27 | 35 | 0.903 | 0.186 | 1.103 | 0.593 | 0.776 | 0.0 | 36.4 | 2.39 | 5.05 | 0.65 | 0.35 | - |
| (e) kappa 0.5, no fold guard | 1 | 29.46 | 9.38 | 26.08 | 27 | 0.918 | 0.161 | 0.778 | 0.752 | 0.896 | 44.2 | 35.3 | 5.47 | 7.16 | 0.92 | 0.01 | - |
| E2 + random background + fold guard only | 1 | 29.85 | 9.77 | 25.61 | 11 | 0.919 | 0.163 | 1.110 | 0.463 | 0.628 | 0.0 | 26.7 | 5.44 | 7.06 | 0.90 | 0.21 | - |

### Start mesh from the clean GT points (reference): mean over 1 shapes

| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | LPIPS | Chamfer after / before | F1@0.01 after | NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | neighbour cos | train min (GPU alone) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | 1 | 25.79 | 0.00 | 23.89 | 48 | 0.910 | 0.155 | 1.000 | 0.596 | 0.917 | 0.0 | 0.3 | 1.00 | 0.00 | - | - | 3.1 |
| E2 + random background | 1 | 30.96 | 5.17 | 26.41 | 4 | 0.930 | 0.146 | 1.175 | 0.624 | 0.842 | 44.0 | 26.1 | 7.03 | 7.78 | 1.00 | -0.01 | 3.8 |
| (a) Laplacian of V - V0, kappa 0.5 | 1 | 27.76 | 1.98 | 25.54 | 45 | 0.927 | 0.145 | 1.019 | 0.609 | 0.922 | 0.1 | 1.1 | 1.07 | 1.25 | 2.96 | 0.69 | 3.5 |
| (c) umbrella Laplacian of V, kappa 0.5 | 1 | 27.27 | 1.48 | 25.09 | 46 | 0.924 | 0.146 | 1.026 | 0.589 | 0.918 | 0.2 | 0.6 | 1.01 | 1.46 | 3.44 | 0.51 | 3.5 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | 1 | 26.55 | 0.77 | 23.89 | 38 | 0.900 | 0.187 | 1.414 | 0.532 | 0.708 | 0.1 | 36.2 | 2.43 | 5.43 | 0.69 | 0.28 | - |
| (e) normal-part Laplacian, kappa 0.05, fold guard | 1 | 25.27 | -0.52 | 23.82 | 53 | 0.888 | 0.200 | 1.366 | 0.515 | 0.727 | 0.0 | 34.3 | 2.37 | 4.72 | 0.60 | 0.24 | - |
| (e) kappa 0.5, fold guard, on E2bgslow | 1 | 27.50 | 1.72 | 25.25 | 45 | 0.915 | 0.167 | 1.010 | 0.624 | 0.871 | 0.0 | 25.5 | 1.24 | 2.27 | 5.37 | 0.04 | - |
| (e) kappa 0.5, fold guard from 60 degrees | 1 | 25.97 | 0.19 | 23.98 | 48 | 0.898 | 0.188 | 1.335 | 0.546 | 0.829 | 0.0 | 34.1 | 1.68 | 5.20 | 0.67 | 0.42 | - |
| (e) kappa 0.5, no fold guard | 1 | 29.26 | 3.47 | 25.82 | 26 | 0.918 | 0.158 | 0.963 | 0.823 | 0.912 | 44.9 | 30.8 | 6.24 | 7.56 | 0.97 | -0.04 | - |
| E2 + random background + fold guard only | 1 | 28.54 | 2.76 | 25.22 | 28 | 0.912 | 0.169 | 1.484 | 0.417 | 0.562 | 0.0 | 22.7 | 5.65 | 7.13 | 0.91 | 0.16 | - |

### Hard-edged colour patches (thingi_105924): do mesh edges move onto the colour boundaries?

Colour boundaries = where the patch colour changes on the GT surface (Voronoi bisectors, exact). The boundaries lie on the GT surface, so a vertex that only moves towards the surface also gets closer to them; every vertex and edge sample is therefore projected onto the GT surface first (`scripts/colour_boundary_check.py`), so only motion along the surface counts. Control = the same shape with the procedural texture (no colour edges in its photos; same boundary curves, same variant; the GT-points start mesh is the same mesh in both, the TSDF start comes from each texture's own pipeline run). On boundary = share of the mesh's edge length within 0.5% of a boundary (the area of that band: about 5%). Closer = share of the vertices near a boundary (< 2%) that slid along the surface (> 0.1%) and ended nearer to it: chance is below 0.5, because random moves away from a curve lengthen the distance more often than they shorten it. After, unflipped edges = the on-boundary share over the edges that no flipped face touches, so edge length piled onto a boundary by folding does not count. Edge length / start = total edge length after over before (folds add length). The patch effect is patch minus control.

| variant | start | photos | PSNR | Chamfer after / before | flipped % | on boundary before | after | after, unflipped edges | edge length / start | closer | vertices near a boundary that slid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | tsdf | patches | 17.76 | 1.000 | 0.0 | 0.046 | 0.046 | 0.046 | 1.00 | - | 0 of 684 |
| E1 + random background (vertices frozen) | tsdf | procedural (control) | 20.08 | 1.000 | 0.0 | 0.048 | 0.048 | 0.048 | 1.00 | - | 0 of 736 |
| E1 + random background (vertices frozen) | gtref | patches | 22.60 | 1.000 | 0.0 | 0.047 | 0.047 | 0.047 | 1.00 | - | 0 of 679 |
| E1 + random background (vertices frozen) | gtref | procedural (control) | 25.79 | 1.000 | 0.0 | 0.047 | 0.047 | 0.047 | 1.00 | - | 0 of 679 |
| E2 + random background | tsdf | patches | 33.15 | 0.809 | 44.6 | 0.046 | 0.151 | 0.131 | 3.45 | 0.55 | 676 of 684 |
| E2 + random background | tsdf | procedural (control) | 31.03 | 0.893 | 44.2 | 0.048 | 0.047 | 0.045 | 2.78 | 0.16 | 736 of 736 |
| E2 + random background | gtref | patches | 32.73 | 1.156 | 44.8 | 0.047 | 0.152 | 0.135 | 4.01 | 0.55 | 678 of 679 |
| E2 + random background | gtref | procedural (control) | 30.96 | 1.175 | 44.0 | 0.047 | 0.047 | 0.046 | 3.01 | 0.16 | 679 of 679 |
| (a) Laplacian of V - V0, kappa 0.5 | tsdf | patches | 21.53 | 0.826 | 1.2 | 0.046 | 0.047 | 0.046 | 1.04 | 0.35 | 674 of 684 |
| (a) Laplacian of V - V0, kappa 0.5 | tsdf | procedural (control) | 25.08 | 0.875 | 0.8 | 0.048 | 0.047 | 0.047 | 1.04 | 0.40 | 731 of 736 |
| (a) Laplacian of V - V0, kappa 0.5 | gtref | patches | 24.30 | 1.019 | 0.6 | 0.047 | 0.047 | 0.047 | 1.05 | 0.41 | 671 of 679 |
| (a) Laplacian of V - V0, kappa 0.5 | gtref | procedural (control) | 27.76 | 1.019 | 0.1 | 0.047 | 0.047 | 0.047 | 1.04 | 0.45 | 673 of 679 |
| (c) umbrella Laplacian of V, kappa 0.5 | tsdf | patches | 23.85 | 0.782 | 5.4 | 0.046 | 0.048 | 0.049 | 0.90 | 0.35 | 682 of 684 |
| (c) umbrella Laplacian of V, kappa 0.5 | tsdf | procedural (control) | 28.31 | 0.861 | 3.2 | 0.048 | 0.048 | 0.047 | 0.93 | 0.38 | 731 of 736 |
| (c) umbrella Laplacian of V, kappa 0.5 | gtref | patches | 23.90 | 1.020 | 0.5 | 0.047 | 0.047 | 0.047 | 1.00 | 0.40 | 674 of 679 |
| (c) umbrella Laplacian of V, kappa 0.5 | gtref | procedural (control) | 27.27 | 1.026 | 0.2 | 0.047 | 0.047 | 0.047 | 0.99 | 0.43 | 676 of 679 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | tsdf | patches | 24.77 | 0.859 | 0.1 | 0.046 | 0.082 | 0.082 | 1.81 | 0.39 | 679 of 684 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | tsdf | procedural (control) | 27.64 | 1.147 | 0.0 | 0.048 | 0.047 | 0.047 | 1.77 | 0.25 | 735 of 736 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | gtref | patches | 24.56 | 1.351 | 0.1 | 0.047 | 0.074 | 0.074 | 1.95 | 0.34 | 679 of 679 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | gtref | procedural (control) | 26.55 | 1.414 | 0.1 | 0.047 | 0.045 | 0.045 | 1.80 | 0.22 | 679 of 679 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | tsdf | patches | 21.36 | 0.850 | 0.0 | 0.046 | 0.072 | 0.072 | 1.68 | 0.38 | 674 of 684 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | tsdf | procedural (control) | 24.91 | 1.156 | 0.0 | 0.048 | 0.047 | 0.047 | 1.71 | 0.25 | 735 of 736 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | gtref | patches | 22.17 | 1.318 | 0.0 | 0.047 | 0.059 | 0.059 | 1.75 | 0.29 | 679 of 679 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | gtref | procedural (control) | 25.27 | 1.366 | 0.0 | 0.047 | 0.045 | 0.045 | 1.68 | 0.24 | 676 of 679 |
| (e) kappa 0.5, fold guard, on E2bgslow | tsdf | patches | 23.35 | 0.771 | 0.0 | 0.046 | 0.051 | 0.051 | 1.26 | 0.38 | 676 of 684 |
| (e) kappa 0.5, fold guard, on E2bgslow | tsdf | procedural (control) | 27.09 | 0.869 | 0.0 | 0.048 | 0.045 | 0.045 | 1.26 | 0.32 | 732 of 736 |
| (e) kappa 0.5, fold guard, on E2bgslow | gtref | patches | 23.92 | 1.030 | 0.0 | 0.047 | 0.048 | 0.048 | 1.26 | 0.34 | 678 of 679 |
| (e) kappa 0.5, fold guard, on E2bgslow | gtref | procedural (control) | 27.50 | 1.010 | 0.0 | 0.047 | 0.045 | 0.045 | 1.24 | 0.35 | 676 of 679 |
| (e) kappa 0.5, fold guard from 60 degrees | tsdf | patches | 23.91 | 0.846 | 0.0 | 0.046 | 0.064 | 0.064 | 1.55 | 0.33 | 680 of 684 |
| (e) kappa 0.5, fold guard from 60 degrees | tsdf | procedural (control) | 27.09 | 1.103 | 0.0 | 0.048 | 0.046 | 0.046 | 1.57 | 0.25 | 732 of 736 |
| (e) kappa 0.5, fold guard from 60 degrees | gtref | patches | 23.49 | 1.312 | 0.0 | 0.047 | 0.059 | 0.059 | 1.53 | 0.28 | 678 of 679 |
| (e) kappa 0.5, fold guard from 60 degrees | gtref | procedural (control) | 25.97 | 1.335 | 0.0 | 0.047 | 0.044 | 0.044 | 1.54 | 0.19 | 678 of 679 |
| (e) kappa 0.5, no fold guard | tsdf | patches | 27.95 | 0.683 | 43.6 | 0.046 | 0.136 | 0.124 | 3.29 | 0.51 | 677 of 684 |
| (e) kappa 0.5, no fold guard | tsdf | procedural (control) | 29.46 | 0.778 | 44.2 | 0.048 | 0.049 | 0.046 | 2.68 | 0.18 | 735 of 736 |
| (e) kappa 0.5, no fold guard | gtref | patches | 29.26 | 0.995 | 45.0 | 0.047 | 0.135 | 0.122 | 3.86 | 0.56 | 679 of 679 |
| (e) kappa 0.5, no fold guard | gtref | procedural (control) | 29.26 | 0.963 | 44.9 | 0.047 | 0.045 | 0.046 | 2.96 | 0.16 | 679 of 679 |
| E2 + random background + fold guard only | tsdf | patches | 29.44 | 1.039 | 0.0 | 0.046 | 0.114 | 0.114 | 2.66 | 0.48 | 682 of 684 |
| E2 + random background + fold guard only | tsdf | procedural (control) | 29.85 | 1.110 | 0.0 | 0.048 | 0.049 | 0.049 | 2.44 | 0.20 | 735 of 736 |
| E2 + random background + fold guard only | gtref | patches | 29.49 | 1.625 | 0.0 | 0.047 | 0.109 | 0.109 | 3.02 | 0.46 | 678 of 679 |
| E2 + random background + fold guard only | gtref | procedural (control) | 28.54 | 1.484 | 0.0 | 0.047 | 0.047 | 0.047 | 2.58 | 0.19 | 679 of 679 |

Patch effect (patch minus control) per variant: change of the on-boundary share (all edges, and only the edges no flipped face touches), and of the closer share; positive = edges and vertices moved onto the colour boundaries more than without colour edges.

| variant | start | on-boundary change, patch minus control | same, unflipped edges only | closer, patch minus control |
|---|---|---|---|---|
| E2 + random background | tsdf | +0.106 | +0.088 | +0.39 |
| E2 + random background | gtref | +0.106 | +0.089 | +0.39 |
| (a) Laplacian of V - V0, kappa 0.5 | tsdf | +0.002 | +0.002 | -0.05 |
| (a) Laplacian of V - V0, kappa 0.5 | gtref | -0.000 | +0.000 | -0.04 |
| (c) umbrella Laplacian of V, kappa 0.5 | tsdf | +0.002 | +0.004 | -0.02 |
| (c) umbrella Laplacian of V, kappa 0.5 | gtref | -0.000 | -0.000 | -0.03 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | tsdf | +0.037 | +0.037 | +0.14 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | gtref | +0.030 | +0.030 | +0.11 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | tsdf | +0.027 | +0.027 | +0.13 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | gtref | +0.014 | +0.014 | +0.05 |
| (e) kappa 0.5, fold guard, on E2bgslow | tsdf | +0.008 | +0.008 | +0.06 |
| (e) kappa 0.5, fold guard, on E2bgslow | gtref | +0.003 | +0.003 | -0.01 |
| (e) kappa 0.5, fold guard from 60 degrees | tsdf | +0.020 | +0.020 | +0.08 |
| (e) kappa 0.5, fold guard from 60 degrees | gtref | +0.015 | +0.015 | +0.08 |
| (e) kappa 0.5, no fold guard | tsdf | +0.090 | +0.080 | +0.33 |
| (e) kappa 0.5, no fold guard | gtref | +0.090 | +0.076 | +0.40 |
| E2 + random background + fold guard only | tsdf | +0.066 | +0.066 | +0.27 |
| E2 + random background + fold guard only | gtref | +0.062 | +0.062 | +0.27 |

### Chamfer during training: start, lowest, and at the end (mean over the procedural runs)

From the vertices saved every 500 iterations (protocol v1, as before / after). The lowest point is what a stop at the right iteration would give; it needs a stopping rule that does not see the GT. Never below the start = runs whose Chamfer never went below the start mesh's (their lowest is the start); the iteration of the lowest is the median over the other runs.

| variant | at start | lowest | never below the start | iteration of lowest (median) | F1@0.01 there | end (30k) | held-out PSNR there |
|---|---|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | 4.114 | 4.114 | 2 of 2 | - | 0.530 | 4.114 | 21.02 |
| E2 + random background | 4.114 | 3.812 | 1 of 2 | 12000 | 0.634 | 4.175 | 26.51 |
| (a) Laplacian of V - V0, kappa 0.5 | 4.114 | 3.762 | 0 of 2 | 11250 | 0.582 | 3.856 | 23.84 |
| (c) umbrella Laplacian of V, kappa 0.5 | 4.114 | 3.755 | 0 of 2 | 15750 | 0.576 | 3.836 | 25.17 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | 4.114 | 4.114 | 2 of 2 | - | 0.530 | 5.195 | 21.02 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | 4.114 | 4.114 | 2 of 2 | - | 0.530 | 5.128 | 21.02 |
| (e) kappa 0.5, fold guard, on E2bgslow | 4.114 | 3.760 | 0 of 2 | 7000 | 0.584 | 3.826 | 23.40 |
| (e) kappa 0.5, fold guard from 60 degrees | 4.114 | 4.114 | 2 of 2 | - | 0.530 | 4.951 | 21.02 |
| (e) kappa 0.5, no fold guard | 4.114 | 3.406 | 0 of 2 | 5000 | 0.802 | 3.530 | 30.08 |
| E2 + random background + fold guard only | 4.114 | 4.114 | 2 of 2 | - | 0.530 | 5.232 | 21.02 |

### Held-out PSNR: peak during training and at the end (mean over the procedural runs)

| variant | at start | peak | iteration of peak (median) | end (30k) |
|---|---|---|---|---|
| E1 + random background (vertices frozen) | 21.02 | 23.60 | 15250 | 22.93 |
| E2 + random background | 21.02 | 32.17 | 20500 | 30.99 |
| (a) Laplacian of V - V0, kappa 0.5 | 21.02 | 27.03 | 25250 | 26.42 |
| (c) umbrella Laplacian of V, kappa 0.5 | 21.02 | 27.96 | 26750 | 27.79 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | 21.02 | 27.91 | 23000 | 27.10 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | 21.02 | 26.24 | 20250 | 25.09 |
| (e) kappa 0.5, fold guard, on E2bgslow | 21.02 | 27.59 | 25750 | 27.30 |
| (e) kappa 0.5, fold guard from 60 degrees | 21.02 | 27.16 | 24750 | 26.53 |
| (e) kappa 0.5, no fold guard | 21.02 | 31.24 | 19750 | 29.36 |
| E2 + random background + fold guard only | 21.02 | 29.65 | 23250 | 29.20 |

### Smoothing weight of (a) and (c): lambda = g_rms / (kappa x median edge)

| run | kappa | g_rms (photometric vertex gradient, 500 its before the vertices move) | median edge | lambda |
|---|---|---|---|---|
| thingi_105924 tsdf a5 | 0.5 | 2.027e-06 | 0.0569 | 7.124e-05 |
| thingi_105924 tsdf c5 | 0.5 | 2.013e-06 | 0.0569 | 7.072e-05 |
| thingi_105924 tsdf e5 | 0.5 | 1.707e-06 | 0.0569 | 5.998e-05 |
| thingi_105924 tsdf e05 | 0.05 | 1.704e-06 | 0.0569 | 0.0005987 |
| thingi_105924 tsdf e5slow | 0.5 | 2.022e-06 | 0.0569 | 7.107e-05 |
| thingi_105924 tsdf e5g60 | 0.5 | 1.704e-06 | 0.0569 | 5.989e-05 |
| thingi_105924 tsdf e5nf | 0.5 | 1.703e-06 | 0.0569 | 5.984e-05 |
| thingi_105924 gtref a5 | 0.5 | 2.101e-06 | 0.0560 | 7.496e-05 |
| thingi_105924 gtref c5 | 0.5 | 2.097e-06 | 0.0560 | 7.483e-05 |
| thingi_105924 gtref e5 | 0.5 | 1.834e-06 | 0.0560 | 6.545e-05 |
| thingi_105924 gtref e05 | 0.05 | 1.846e-06 | 0.0560 | 0.0006586 |
| thingi_105924 gtref e5slow | 0.5 | 2.123e-06 | 0.0560 | 7.575e-05 |
| thingi_105924 gtref e5g60 | 0.5 | 1.844e-06 | 0.0560 | 6.58e-05 |
| thingi_105924 gtref e5nf | 0.5 | 1.833e-06 | 0.0560 | 6.541e-05 |
| thingi_105924p tsdf a5 | 0.5 | 2.133e-06 | 0.0609 | 7.007e-05 |
| thingi_105924p tsdf c5 | 0.5 | 2.139e-06 | 0.0609 | 7.028e-05 |
| thingi_105924p tsdf e5 | 0.5 | 1.840e-06 | 0.0609 | 6.044e-05 |
| thingi_105924p tsdf e05 | 0.05 | 1.833e-06 | 0.0609 | 0.0006022 |
| thingi_105924p tsdf e5slow | 0.5 | 2.137e-06 | 0.0609 | 7.019e-05 |
| thingi_105924p tsdf e5g60 | 0.5 | 1.824e-06 | 0.0609 | 5.993e-05 |
| thingi_105924p tsdf e5nf | 0.5 | 1.822e-06 | 0.0609 | 5.985e-05 |
| thingi_105924p gtref a5 | 0.5 | 2.139e-06 | 0.0560 | 7.634e-05 |
| thingi_105924p gtref c5 | 0.5 | 2.133e-06 | 0.0560 | 7.61e-05 |
| thingi_105924p gtref e5 | 0.5 | 1.883e-06 | 0.0560 | 6.72e-05 |
| thingi_105924p gtref e05 | 0.05 | 1.885e-06 | 0.0560 | 0.0006727 |
| thingi_105924p gtref e5slow | 0.5 | 2.143e-06 | 0.0560 | 7.646e-05 |
| thingi_105924p gtref e5g60 | 0.5 | 1.900e-06 | 0.0560 | 6.781e-05 |
| thingi_105924p gtref e5nf | 0.5 | 1.903e-06 | 0.0560 | 6.791e-05 |

### Every run

Train min with * : the run shared its GPU with other runs, up to 4 at once (`slurm/routeA2_packed.sbatch`, `slurm/routeA2_queue.sbatch`, when only one GPU was free), which makes training up to 2.5x slower; the per-variant tables average only the runs that had a GPU (L40S or H200) to themselves. Scores do not depend on it.

| shape | start | variant | V / T | PSNR | SSIM | LPIPS | Chamfer before -> after | F1@0.01 after | flipped % | area / start | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| thingi_105924 | tsdf | E1bg | 3,912 / 8,438 | 20.08 | 0.870 | 0.206 | 4.666 -> 4.666 | 0.463 | 0.0 | 1.00 | 3.4 |
| thingi_105924 | tsdf | E2bg | 3,912 / 8,438 | 31.03 | 0.929 | 0.147 | 4.666 -> 4.165 | 0.631 | 44.2 | 6.44 | 3.7 |
| thingi_105924 | tsdf | a5 | 3,912 / 8,438 | 25.08 | 0.911 | 0.170 | 4.666 -> 4.080 | 0.557 | 0.8 | 1.07 | 3.4 |
| thingi_105924 | tsdf | c5 | 3,912 / 8,438 | 28.31 | 0.928 | 0.141 | 4.666 -> 4.019 | 0.535 | 3.2 | 0.94 | 3.4 |
| thingi_105924 | tsdf | e5 | 3,912 / 8,438 | 27.64 | 0.905 | 0.185 | 4.666 -> 5.354 | 0.559 | 0.0 | 2.86 | 16.1 * |
| thingi_105924 | tsdf | e05 | 3,912 / 8,438 | 24.91 | 0.881 | 0.204 | 4.666 -> 5.393 | 0.490 | 0.0 | 2.87 | 16.6 * |
| thingi_105924 | tsdf | e5slow | 3,912 / 8,438 | 27.09 | 0.908 | 0.179 | 4.666 -> 4.054 | 0.558 | 0.0 | 1.38 | 15.6 * |
| thingi_105924 | tsdf | e5g60 | 3,912 / 8,438 | 27.09 | 0.903 | 0.186 | 4.666 -> 5.145 | 0.593 | 0.0 | 2.39 | 16.6 * |
| thingi_105924 | tsdf | e5nf | 3,912 / 8,438 | 29.46 | 0.918 | 0.161 | 4.666 -> 3.629 | 0.752 | 44.2 | 5.47 | 12.9 * |
| thingi_105924 | tsdf | E2bgfg | 3,912 / 8,438 | 29.85 | 0.919 | 0.163 | 4.666 -> 5.177 | 0.463 | 0.0 | 5.44 | 16.6 * |
| thingi_105924 | gtref | E1bg | 3,631 / 7,892 | 25.79 | 0.910 | 0.155 | 3.561 -> 3.561 | 0.596 | 0.0 | 1.00 | 3.1 |
| thingi_105924 | gtref | E2bg | 3,631 / 7,892 | 30.96 | 0.930 | 0.146 | 3.561 -> 4.184 | 0.624 | 44.0 | 7.03 | 3.8 |
| thingi_105924 | gtref | a5 | 3,631 / 7,892 | 27.76 | 0.927 | 0.145 | 3.561 -> 3.631 | 0.609 | 0.1 | 1.07 | 3.5 |
| thingi_105924 | gtref | c5 | 3,631 / 7,892 | 27.27 | 0.924 | 0.146 | 3.561 -> 3.653 | 0.589 | 0.2 | 1.01 | 3.5 |
| thingi_105924 | gtref | e5 | 3,631 / 7,892 | 26.55 | 0.900 | 0.187 | 3.561 -> 5.036 | 0.532 | 0.1 | 2.43 | 16.1 * |
| thingi_105924 | gtref | e05 | 3,631 / 7,892 | 25.27 | 0.888 | 0.200 | 3.561 -> 4.863 | 0.515 | 0.0 | 2.37 | 16.8 * |
| thingi_105924 | gtref | e5slow | 3,631 / 7,892 | 27.50 | 0.915 | 0.167 | 3.561 -> 3.597 | 0.624 | 0.0 | 1.24 | 12.9 * |
| thingi_105924 | gtref | e5g60 | 3,631 / 7,892 | 25.97 | 0.898 | 0.188 | 3.561 -> 4.756 | 0.546 | 0.0 | 1.68 | 14.9 * |
| thingi_105924 | gtref | e5nf | 3,631 / 7,892 | 29.26 | 0.918 | 0.158 | 3.561 -> 3.431 | 0.823 | 44.9 | 6.24 | 12.8 * |
| thingi_105924 | gtref | E2bgfg | 3,631 / 7,892 | 28.54 | 0.912 | 0.169 | 3.561 -> 5.287 | 0.417 | 0.0 | 5.65 | 15.5 * |
| thingi_105924 (patches) | tsdf | E1bg | 3,709 / 7,747 | 17.76 | 0.833 | 0.212 | 5.404 -> 5.404 | 0.359 | 0.0 | 1.00 | 8.3 * |
| thingi_105924 (patches) | tsdf | E2bg | 3,709 / 7,747 | 33.15 | 0.954 | 0.053 | 5.404 -> 4.373 | 0.686 | 44.6 | 11.23 | 14.7 * |
| thingi_105924 (patches) | tsdf | a5 | 3,709 / 7,747 | 21.53 | 0.876 | 0.167 | 5.404 -> 4.465 | 0.488 | 1.2 | 1.06 | 7.9 * |
| thingi_105924 (patches) | tsdf | c5 | 3,709 / 7,747 | 23.85 | 0.898 | 0.142 | 5.404 -> 4.227 | 0.480 | 5.4 | 0.89 | 8.3 * |
| thingi_105924 (patches) | tsdf | e5 | 3,709 / 7,747 | 24.77 | 0.897 | 0.142 | 5.404 -> 4.644 | 0.581 | 0.1 | 2.83 | 15.8 * |
| thingi_105924 (patches) | tsdf | e05 | 3,709 / 7,747 | 21.36 | 0.864 | 0.167 | 5.404 -> 4.595 | 0.502 | 0.0 | 2.60 | 15.9 * |
| thingi_105924 (patches) | tsdf | e5slow | 3,709 / 7,747 | 23.35 | 0.881 | 0.163 | 5.404 -> 4.166 | 0.497 | 0.0 | 1.39 | 15.4 * |
| thingi_105924 (patches) | tsdf | e5g60 | 3,709 / 7,747 | 23.91 | 0.892 | 0.147 | 5.404 -> 4.570 | 0.589 | 0.0 | 2.10 | 15.8 * |
| thingi_105924 (patches) | tsdf | e5nf | 3,709 / 7,747 | 27.95 | 0.928 | 0.090 | 5.404 -> 3.689 | 0.788 | 43.6 | 9.78 | 12.7 * |
| thingi_105924 (patches) | tsdf | E2bgfg | 3,709 / 7,747 | 29.44 | 0.936 | 0.088 | 5.404 -> 5.616 | 0.443 | 0.0 | 7.03 | 14.5 * |
| thingi_105924 (patches) | gtref | E1bg | 3,631 / 7,892 | 22.60 | 0.882 | 0.152 | 3.561 -> 3.561 | 0.596 | 0.0 | 1.00 | 12.1 * |
| thingi_105924 (patches) | gtref | E2bg | 3,631 / 7,892 | 32.73 | 0.954 | 0.053 | 3.561 -> 4.116 | 0.719 | 44.8 | 13.67 | 13.1 * |
| thingi_105924 (patches) | gtref | a5 | 3,631 / 7,892 | 24.30 | 0.904 | 0.135 | 3.561 -> 3.630 | 0.617 | 0.6 | 1.09 | 8.3 * |
| thingi_105924 (patches) | gtref | c5 | 3,631 / 7,892 | 23.90 | 0.901 | 0.136 | 3.561 -> 3.634 | 0.595 | 0.5 | 1.02 | 7.2 * |
| thingi_105924 (patches) | gtref | e5 | 3,631 / 7,892 | 24.56 | 0.905 | 0.124 | 3.561 -> 4.810 | 0.528 | 0.1 | 2.70 | 14.2 * |
| thingi_105924 (patches) | gtref | e05 | 3,631 / 7,892 | 22.17 | 0.882 | 0.152 | 3.561 -> 4.695 | 0.547 | 0.0 | 2.57 | 13.7 * |
| thingi_105924 (patches) | gtref | e5slow | 3,631 / 7,892 | 23.92 | 0.899 | 0.138 | 3.561 -> 3.670 | 0.622 | 0.0 | 1.29 | 13.4 * |
| thingi_105924 (patches) | gtref | e5g60 | 3,631 / 7,892 | 23.49 | 0.898 | 0.134 | 3.561 -> 4.674 | 0.534 | 0.0 | 1.66 | 14.8 * |
| thingi_105924 (patches) | gtref | e5nf | 3,631 / 7,892 | 29.26 | 0.941 | 0.067 | 3.561 -> 3.545 | 0.833 | 45.0 | 12.24 | 12.8 * |
| thingi_105924 (patches) | gtref | E2bgfg | 3,631 / 7,892 | 29.49 | 0.937 | 0.083 | 3.561 -> 5.787 | 0.407 | 0.0 | 8.19 | 14.8 * |

## Figures

![held-out PSNR over iterations](figures/2026-12-11_routeA_normal_smoothing_curves.png)

![before / after, best variant](figures/2026-12-11_routeA_normal_smoothing_before_after.jpg)

