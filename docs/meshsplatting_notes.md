# Mesh Splatting: notes from the code (task 1 of the plan after the meeting of 11 Dec)

Held et al., "MeshSplatting: Differentiable Rendering with Opaque Meshes", CVPR 2026 (arXiv 2512.06818,
meshsplatting.github.io). Written 11 Dec 2026 from the official code and the paper (arXiv v1).

- **Code:** github.com/meshsplatting/mesh-splatting (Apache-2.0; linked from the project page), cloned to
  `third_party/mesh-splatting` at `2a810a6` (23 Jun 2026). Submodules: `diff-triangle-mesh-rasterization` b27f283
  (the CUDA rasteriser, with glm 5c46b9c), `effrdel` 79a417f ("Efficient Restricted Delaunay"), `simple-knn` 86710c2.
- **Env:** `.envs/meshsplat`, built by `slurm/meshsplat_setup.sbatch` from copies in `.envs/meshsplat-build/`
  (`third_party/` is never written to). Deviations from the README (Python 3.11, CUDA 12.6, torch 2.7.1), all because
  of the Grid's glibc 2.17: torch 2.6.0+cu124; libigl 2.5.1; **taichi 1.7.1 in place of gstaichi** (every gstaichi
  wheel needs glibc 2.27; effrdel's `import gstaichi as ti` gets taichi through a 3-line shim, see the setup script's
  header; jobs set `TI_MANYLINUX2014_OK=1`, or taichi 1.7.1 imports pip and breaks train.py's later setuptools
  import, see "Garden run"); effrdel's BVH built without `-march=native`; mmcv 1.7.2 without compiled ops; no
  fused-ssim (optional in the README; our TS+ env has none either).
- **Run on garden:** `slurm/meshsplat_garden.sbatch`, job 43683069: PSNR 24.71 / SSIM 0.762 / LPIPS 0.217 (paper
  24.70 / 0.762 / 0.217), 3.03M vertices, 6.29M faces, 30 min on an H200 (section "Garden run" below).

Line numbers refer to `third_party/mesh-splatting/` at 2a810a6 (`T` = `train.py`, `TM` = `scene/triangle_model.py`,
`FW` = `submodules/diff-triangle-mesh-rasterization/cuda_rasterizer/forward.cu`, `RD` =
`submodules/effrdel/src/`, `A` = `arguments/__init__.py`).

## Pipeline in one paragraph

30,000 iterations (A:83) on one scene. **Stage 1 (iterations 1 to 11,000):** a set of independent triangles, one
per SfM point at the start, is optimised with the photometric loss, split where it matters (every 500 iterations up
to 10,000), pruned, and pushed from soft to opaque. **Stage 2 (iteration 11,000):** the restricted Delaunay
triangulation of all the triangle vertices, computed once, replaces the faces: the soup becomes a connected mesh on
the same vertices (T:120, T:126-129, T:350-351). **Stage 3 (11,001 to 30,000):** the mesh's vertices and colours keep
being optimised with fixed faces (no densification, no pruning by opacity; only the opacity floor keeps rising), with
supersampling x2 from 20,000 and x4 from 25,000 (T:132-135). A last pass removes faces whose largest blending weight
over all training views is <= 0.5 (T:371-394), then the model is saved (T:396).

## (a) How triangles are represented in stage 1

- **An indexed vertex buffer, not a fixed soup of triangle corners.** `vertices` [V, 3] is the optimised parameter
  and `_triangle_indices` [F, 3] (int32) says which vertices form each triangle (TM:142-166, TM:464-465). At the start
  every triangle owns its 3 vertices (V = 3F, a soup in index form, TM:448-454); after a split, the new midpoints are
  shared between the split triangles (below), so stage 1 already has some shared vertices.
- **Initialisation (`create_from_pcd`, TM:412-484):** one triangle per COLMAP point; its 3 corners lie on a sphere of
  radius 2.23 x the distance to the nearest neighbour point (`distCUDA2`, TM:414, TM:440-445), in 3 Fibonacci
  directions under a random rotation (TM:67-84, TM:86-122). Colour: the point's RGB as the SH DC term of all 3
  vertices, higher SH bands 0 (TM:456-461, TM:476-477).
- **Per-vertex attributes, no per-triangle ones:** colour as SH coefficients up to degree 3 (`_features_dc`,
  `_features_rest`) and an opacity logit `vertex_weight` [V, 1] (TM:467-470). Opacity = floor + (1 - floor) x
  sigmoid(logit) (TM:127-135, TM:403-405); a triangle's opacity is the *minimum* of its 3 vertex opacities (FW:186-190,
  passed on as `conic_opacity.w`, FW:411).
- **One global window sharpness sigma** (a scalar, exp-activated, TM:391-392), not one per triangle: linear from 1.0
  to 0.0001 over the 30,000 iterations (T:100-104, T:140-147; A:110, A:124, A:127).
- **Rasterisation (FW):** each triangle is projected to the image; per pixel, phi(p) = the largest signed distance
  to the three projected edge lines (negative inside, the pixel is skipped if any is positive, FW:537-552). The window
  is C(p) = max(0, (phi(p) / phi(incentre))^sigma) (FW:554-556; incentre FW:316-318, 1/phi(incentre) FW:401-407): 1
  at the incentre, 0 on the edges, and with sigma -> 0 a flat 1 over the whole triangle (an opaque, sharp-edged
  triangle). alpha = min(0.999, opacity x C) (FW:558), front-to-back blending as in 3DGS. Colour inside a triangle:
  the three vertex colours interpolated with screen-space barycentric weights (FW:576-618); depth likewise
  (FW:620-626, median depth where T crosses 0.5); normal: the triangle's normal (FW:631).
- **Opacity schedule:** from iteration 5,000 a floor on the opacity rises linearly from 0.1 to 0.9999 at 24,000
  (T:106-108, T:339-345, T:354-360; A:121, A:125). `update_min_weight` keeps every realised opacity at or above the
  floor (TM:809-820). The pruning threshold rises by 0.01 with each floor update (T:347, T:362).
- **Densification (every 500 iterations, 500 < it < 10,000; A:88-91):** triangles are drawn by importance score (their
  largest blending weight in any training view so far), triangles with area < 7.5e-5 excluded (A:133), plus the 100
  largest triangles (A:129); each is split 1 -> 4 at its edge midpoints, midpoints shared between selected triangles
  that share an edge, colours and opacities of a midpoint averaged from the two edge ends (TM:599-674, TM:772-807).
  The vertex count grows x1.23 per step (A:108; indoor x1.27, A:171-176) up to 4 M vertices (A:96).
- **Pruning (every 500 iterations, 4,000 < it < 11,000):** a triangle goes if its opacity (min over its vertices) <=
  threshold (0.235 + 0.01 per step, A:116), if its importance score <= threshold (scenes under 500 views), or if its
  screen size > 1,400 px (A:136); unused vertices go too (T:288-324).
- The splits are isotropic (1 -> 4 at midpoints keeps the triangle's shape) and the size threshold is in screen
  pixels: nothing in stage 1 aligns triangles with the surface.

## (b) How the restricted Delaunay triangulation of stage 2 is computed

Called once, at the start of iteration 11,001 (T:120, T:126-129, T:350-351), as `rdel.run(vertices, faces,
verbose=False, orient=False)` on the current vertices (float32) and stage 1's faces (int32) (TM:834-854). `effrdel`
(RD, 467 lines of Python + a C++ BVH):

1. **BVH over the input faces** in C++ (pybind11, `rdel.lbvh_bind.build_lbvh`, `bvh_bind.cpp`; RD `rdel/__init__.py:30`),
   copied into Taichi fields (RD `intersect.py:33-71`).
2. **3D Delaunay tetrahedralisation of the vertices with `scipy.spatial.Delaunay` (Qhull), on the CPU**
   (RD `rdel/__init__.py:42-48`). No new vertices are added.
3. **Interior triangles of the tetrahedralisation** with their two tetrahedra (`Grid`, RD `tetutils.py:109-173`; the 4
   faces of each tetrahedron enumerated at `tetutils.py:149`), on the GPU (the device is hard-coded `cuda`,
   `rdel/__init__.py:52`); boundary triangles (one tetrahedron) are dropped (`rdel/__init__.py:54-56`).
4. **Circumcentres of the tetrahedra** (`compute_cc`, RD `tetutils.py:3-95`, determinants of the lifted hyperplanes).
5. **Restriction test:** a Delaunay triangle is kept if the segment between the circumcentres of its two tetrahedra (its
   dual Voronoi edge) hits any input triangle: a Taichi kernel walks the BVH per segment with a slab test and a
   Möller-Trumbore test, boundary included, eps 1e-9 (RD `intersect.py:76-191`, batches of 2 M segments
   `intersect.py:196-209`; `rdel/__init__.py:70-76`).
6. The kept triangles are the new faces (`rdel/__init__.py:80-86`); `orient=False`, so `igl.bfs_orient` is not called
   and the faces are not consistently oriented (Mesh Splatting renders both sides).

So the "surface" the Delaunay triangles are restricted to is stage 1's own triangle soup, and the output is the
classical 3D restricted Delaunay triangulation (dual Voronoi edges crossing the surface) of the soup's vertices.

**Can it take points with more than 3 coordinates?** Not as written:
- Qhull (step 2) and `compute_cc` (step 4, written for any dimension, `dimension = points.shape[1]`) are N-D.
- `Grid` assumes tetrahedra (4 vertices, 4 triangular faces), the BVH and the intersection kernel are 3D (3-vectors,
  cross products), and the restriction test itself is 3D: only in 3D is the Voronoi dual of a Delaunay triangle a
  segment. In 6D (e.g. xyz plus scaled normals, the higher-dimensional embedding used for anisotropic meshing) the
  dual of a Delaunay triangle is a 4D Voronoi face, so the test would have to intersect 4D Voronoi faces with the
  2D surface (restricted Voronoi cells, e.g. by clipping surface triangles), not segments with triangles. Step 2 would
  also become far more expensive: Qhull in 6D on millions of points is not practical. My reading: an anisotropic
  stage 2 means a new step 2-5, not new input coordinates.

## (c) Loss terms in each stage

Total loss = sum of the terms that are on (T:178-266); weights from A, schedules from T.

| term | formula (code) | weight | on during | stage |
|---|---|---|---|---|
| photometric | (1 - 0.2) L1 + 0.2 (1 - SSIM) of the rendered vs the training image (T:178, T:190-197) | 1 | all | 1, 2, 3 |
| opacity | mean opacity of the triangles' vertices (T:203-213) | 1.9e-6 (A:101) | it < 5,000 | 1 |
| 2DGS normal consistency | mean (1 - <rendered normal, normal from the rendered depth>) (T:247-259) | 5e-5 (A:105) | it > 5,000 | 1, 3 |
| supervised normal | mean (1 - <rendered normal, Metric3D normal map>), if `normals/` exists (T:261-266, T:170-176) | 0.01 (A:106) | it > 5,000 | 1, 3 |
| depth | mean abs(1/rendered depth - mono inverse depth) x mask, if `depth/` exists (T:235-245) | 0.01 -> 0.001, exponential over 30,000 (A:144-145, T:122) | all | 1, 3 |
| vertex depth | mean abs(vertex depth - rendered median depth at the vertex's pixel), over vertices with diff < 0.5 (T:215-233; `utils/loss_utils.py:29-68`) | 2.5e-4 (A:138) | it > 12,000 | 3 |

(Stage 2 is the single restricted Delaunay step; it has no loss.) Not losses but part of the optimisation: sigma's
schedule, the opacity floor, densification and pruning (stage 1 only), supersampling (stage 3).

**Code vs paper.** Table 5 of the paper gives beta_z 0.00025 (= `lambda_vertex`), beta_n 0.0001, beta_d 0.01,
beta_o 2e-6. The code uses 5e-5 for the 2DGS normal term (half of beta_n), 1.9e-6 for the opacity term, and a
supervised normal term with weight 0.01 that Table 5 does not list. The paper says it uses Metric3D normals and Depth
Anything v2 depth in all experiments except the mesh-quality evaluation (Sec. 4.3); both terms switch on only if the
maps are on disk. `bash_scripts/m360_outdoor/eval_garden.sh` passes `--max_shapes` and `--outdoor`, which this
`train.py` rejects (strict `parse_args`, T:496); `full_eval.py`'s outdoor command (`-i images_4 --quiet --eval
--test_iterations -1`) is the one that runs, and the one used here.

## Ground-truth meshes in its data

- The code's scripts cover Mip-NeRF 360 (`bash_scripts/m360_indoor`, `m360_outdoor`, `full_eval.py`) and Tanks and
  Temples (`bash_scripts/tandt`). **Mip-NeRF 360 has no ground-truth geometry** (the paper says so); the paper reports
  only image metrics for both.
- Geometry is scored on **DTU** in the paper (Chamfer, Table 10: Mesh Splatting 0.79). DTU's reference is a
  structured-light *point cloud* with observation masks, not a mesh, and the repo has no DTU script.
- So none of its data ships ground-truth meshes. For mesh accuracy we need our own scenes rendered from known meshes
  (the single Objaverse test model, task 4).

## Garden run

Job 43683069 (`slurm/meshsplat_garden.sbatch`): one H200 NVL, 32.1 min in all (training 30.1 min, rendering the 24
test views 43 s), peak GPU memory 25.2 GiB (nvidia-smi every second, whole GPU), peak host memory 11.8 GiB (sacct
MaxRSS). Outputs in `outputs/meshsplat_garden/ms_43683069/` (git-ignored); the OBJ for MeshLab is
`outputs/meshlab/garden_meshsplat_43683069.obj` (297 MiB, per-vertex colour from the SH DC term, as for TS+). The
priors came from job 43683042 and were reused: Metric3D ViT-small normals in 89 s and Depth Anything v2 Large depth in
42 s, for the 185 images at 1297 x 840 (`images_4`). The final clean-up (faces with importance <= 0.5, then unused
vertices) runs before the last save (T:372-396), so the saved state is the final mesh.

Two tries stopped before training; both are fixed:
- 43682836: the smoke test of the restricted Delaunay step could not pass. effrdel keeps only the Delaunay faces that
  two tetrahedra share (`rdel/__init__.py:55`), and every face of a lone icosphere is on the convex hull. The test now
  adds a centre point and an outer shell of points: on CUDA it gives back all 5,120 icosphere faces (5,224 faces in
  all), as effrdel's own steps do on the CPU.
- 43683042: train.py's imports. Unless `TI_MANYLINUX2014_OK` is set, taichi 1.7.1 (the stand-in for gstaichi) imports
  pip to check its version (`taichi/_lib/utils.py:203-245`); setuptools' distutils hack then stops redirecting
  distutils (`spec_for_pip`, Python < 3.12), and triton's later `import setuptools` (torchvision -> torch._dynamo)
  fails an assertion. The job now sets the variable.

### Against the paper

| | paper | this run | TS+ garden (6 Dec, job 43616771) |
|---|---|---|---|
| PSNR / SSIM / LPIPS, garden test views | 24.70 / 0.762 / 0.217 (Table 7) | **24.71 / 0.762 / 0.217** | 25.14 / 0.779 / 0.226 |
| training time | 48 min, mean over Mip-NeRF 360, A100 40GB (Table 2, Sec. 4) | 30.1 min, H200 NVL | 33.7 min, L40S |
| GPU memory | not reported (Table 2's "Memory" matches the mesh file size, 100 MB) | 25.2 GiB peak | 22.8 GiB peak |
| vertices / faces | 3M vertices, mean over Mip-NeRF 360 (Table 1); no count per scene | 3,028,643 / 6,286,559 | 2,194,592 / 968,728 |
| vertices per face | 0.48 (supplement Sec. 5.4; the scene is not named) | 0.48 | 2.27 |
| triangles per vertex ("vertex valence"): mean, median, share <= 4 | 6.2, 5, about 35% (supplement Sec. 5.4) | 6.23, 5, 43% | 1.32, 1, 100% |
| faces with 0 / 1 / 2 / 3 / 4+ neighbouring triangles; mean (Table 3: garden, final mesh) | 2 / 9 / 16 / 20 / 53%; 3.7 | 2 / 9 / 16 / 19 / 54%; 3.9 | 60 / 32 / 6 / 2 / 0%; 0.5 |

The run reproduces the paper's garden result: the image metrics to 0.01 dB, the vertex-to-face ratio, and Table 3's
distribution to within one point per bin. Our neighbour count is the number of other faces sharing an edge
(`mesh_stats.face_edge_neighbours`); that it matches Table 3 bin by bin suggests the paper counts the same way (it does
not define it). The training times are not comparable: different GPUs, and the paper gives only the mean over scenes.

### Mesh statistics: how dense, how isotropic

Same code as for TS+ (`photo2mesh.eval.mesh_stats.mesh_report`, `docs/results/2026-12-11_tsplus_garden_mesh.md`);
table by `scripts/mesh_stats_table.py`:

| | TS+ (6 Dec, job 43616771) | Mesh Splatting (job 43683069) |
|---|---|---|
| GPU | NVIDIA L40S | NVIDIA H200 NVL |
| PSNR / SSIM / LPIPS (held-out views) | 25.14 / 0.779 / 0.226 | 24.71 / 0.762 / 0.217 |
| training time (min) | 33.7 | 30.1 |
| rendering the test views (s) | 34 | 43 |
| peak GPU memory (GiB, whole GPU) | 22.8 | 25.2 |
| vertices (used) | 2,194,592 | 3,028,643 |
| faces | 968,728 | 6,286,559 |
| vertices per face | 2.27 | 0.48 |
| boundary edges (share of edges) | 90.7% | 42.7% |
| non-manifold edges | 0 | 1,996,233 |
| connected components | 529,172 | 18,011 |
| faces per component | 1.8 | 349.0 |
| valence mean / median | 2.42 / 2 | 6.76 / 6 |
| triangles per vertex: mean, median, share <= 4 | 1.32, 1, 100% | 6.23, 5, 43% |
| faces with 0 / 1 / 2 / 3 / 4+ edge neighbours; mean | 60% / 32% / 6% / 2% / 0%; 0.5 | 2% / 9% / 16% / 19% / 54%; 3.9 |
| edge length median, % of scene radius (p5, p95) | 1.53 (0.44, 4.72) | 0.75 (0.20, 2.71) |
| edge length CV; p95 / p5 | 0.90; 10.8 | 0.86; 13.5 |
| edge in the nearest camera, px: median (p5, p95) | 16.6 (5.2, 49.3) | 10.8 (2.9, 33.2) |
| median edge px: nearest fifth -> farthest fifth | 26.4 -> 10.7 | 16.5 -> 8.6 |
| median edge length / radius: nearest -> farthest fifth | 0.0116 -> 0.0266 | 0.0072 -> 0.0150 |
| aspect ratio R/2r: median, mean, p95, p99 | 1.36, 3.18, 7.99, 34.1 | 1.90, 4.42, 14.03, 42.3 |
| faces with aspect ratio >= 2 / >= 5 / >= 10 | 25.8% / 8.2% / 4.0% | 47.3% / 17.3% / 7.7% |
| longest / shortest edge of a face: median (p95) | 1.79 (4.16) | 2.15 (5.54) |

- **How dense:** about twice as dense as TS+: median edge 0.75% of the scene radius (TS+ 1.53%), 10.8 px in the
  nearest camera (TS+ 16.6 px). Density follows the camera distance only weakly: over the nearest four fifths of the
  edges (by distance to the nearest camera) the median edge stays at 0.006-0.008 of the radius and doubles only in the
  farthest fifth (0.015); in pixels it falls from 16.5 to 8.6 from the nearest to the farthest fifth.
- **How isotropic:** less than TS+: aspect ratio R/2r median 1.90 (TS+ 1.36); 47% of the faces at 2 or more, 17% at 5
  or more, 7.7% at 10 or more; longest / shortest edge median 2.15 (p95 5.54). No loss acts on triangle shape (section
  (c)), so these elongated faces are what the restricted Delaunay step and the vertex motion of stage 3 leave, not an
  anisotropy the method chooses.
- **Connectivity:** far more connected than TS+ (42.7% boundary edges against 90.7%; 18,011 components against
  529,172), but not a manifold: 1,996,233 of the 10,237,517 edges (19.5%) are shared by three or more faces, which is
  why 54% of the faces have 4 or more neighbours (Table 3 shows the same, 53%, and reads it as "well connected"). For
  simulation, CAD or printing the mesh would need a manifold repair first.

Sources: [arXiv HTML v1](https://arxiv.org/html/2512.06818v1),
[CVF page](https://openaccess.thecvf.com/content/CVPR2026/html/Held_MeshSplatting_Differentiable_Rendering_with_Opaque_Meshes_CVPR_2026_paper.html),
[project page](https://meshsplatting.github.io/), [code](https://github.com/meshsplatting/mesh-splatting).
