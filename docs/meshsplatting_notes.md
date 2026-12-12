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
  header); effrdel's BVH built without `-march=native`; mmcv 1.7.2 without compiled ops; no fused-ssim (optional in
  the README; our TS+ env has none either).
- **Run on garden:** `slurm/meshsplat_garden.sbatch` (results in the section "Garden run" below).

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

Pending: GPU partitions full (job script ready: `slurm/meshsplat_garden.sbatch`). It measures PSNR / SSIM / LPIPS on
the held-out views against the paper (garden 24.70 / 0.762 / 0.217, Table 7; Mip-NeRF 360 mean 24.78), the training
and rendering time (paper: 48 min on average on an A100 40GB, Table 2; it gives no GPU memory, Table 2's "Memory" is
the file size), GPU memory (nvidia-smi every second) and host memory (sacct MaxRSS), the vertex and face counts, and the
edge-length and aspect-ratio statistics of the final mesh (same code as for TS+:
`docs/results/2026-12-11_tsplus_garden_mesh.md`), and exports `outputs/meshlab/garden_meshsplat_<job>.obj`.

Sources: [arXiv HTML v1](https://arxiv.org/html/2512.06818v1),
[CVF page](https://openaccess.thecvf.com/content/CVPR2026/html/Held_MeshSplatting_Differentiable_Rendering_with_Opaque_Meshes_CVPR_2026_paper.html),
[project page](https://meshsplatting.github.io/), [code](https://github.com/meshsplatting/mesh-splatting).
