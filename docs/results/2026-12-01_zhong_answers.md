# Answers to Prof. Zhong's questions of 20 Nov

Fahad Qaseem Khawar, 1 Dec 2026. Set B (12 shapes), protocol v1, no new VGGT or MeshFlow runs: everything here is
computed from the existing meshes and clouds by `scripts/zhong_answers.py` (renders, Chamfer checks, signed outliers);
numbers in `outputs/zhong_answers/{chamfer,outliers}.json`. Laptop only, one job at a time.

## Summary

1. **Chamfer is computed on surface samples, not vertices** (`src/photo2mesh/eval/protocol.py:64`). The 2.93 of the
   ~265-vertex meshes MeshFlow makes from clean GT points is real. It is low for two reasons:
   - **Most of it is the sampling floor.** Two independent 5,000-point samplings of the GT itself already score
     2.37 ± 0.42, so only about 0.56 of the 2.93 is mesh error.
   - **The meshes really are close.** The exact mean surface-to-surface distance is 0.65% of the object size each way
     (95th percentile 1.5%). Most of these Thingi parts are flat faces and simple curves, so 265 vertices suffice.
   - On vertices only, the same meshes would score 8.00.
2. **Regions are labelled from the GT mesh and the 8 GT input cameras** (`scripts/gt_regions.py`):
   - **unobserved:** no input view sees the sample;
   - **boundary:** within 3 px of a silhouette or occlusion edge in a view that sees it;
   - **thin:** median thickness over 5 rays below 3% of the object size.
   - In the figure, overlaps are drawn in the priority unobserved > thin > boundary.
3. **The 4K pick is `numpy.random.default_rng(0).choice(1_000_000, 4096, replace=False)`.** That is uniform without
   replacement over the 1M TSDF points, which are themselves area-uniform on the fused surface (`scripts/select4k.py:38`).
   - FPS is our own exact greedy NumPy FPS on squared Euclidean distance. It starts at the point farthest from the
     centroid (`src/photo2mesh/points/fps.py:7-31`).
4. **The outlier metric is unsigned**, so points inside the shape count too (`scripts/equal_count.py:32-37, 50-51`).
   - On set B, 21% of the outliers > 0.02 lie inside the GT: 5.0 of the 23.9 points.
   - Example, thingi_105924 (figure below): half of its outliers lie inside, where the fused top and bottom faces sit
     0.02 to 0.05 inside the GT faces.
5. **Triangle Splatting needs an NVIDIA GPU.**
   - It is tested with CUDA 12.6, Python 3.11 and torch 2.4.0, and has two custom CUDA extensions. There is no CPU or
     MPS path, so training does not run on Apple Silicon.
   - Input: COLMAP (`sparse/0`) or Blender/NeRF-synthetic (`transforms_train.json`, optional `points3d.ply`).
   - The only script that runs on the Mac is `create_off.py`, which exports a trained model to a triangle soup on the
     CPU.
   - It goes on the lab GPU list.

## 1. MeshFlow on clean GT points: renders and Chamfer

**Figure** (`docs/results/figures/2026-12-01_gt_points_meshes_{1,2}.png`): GT mesh | MeshFlow on clean GT points | MeshFlow on our TSDF cloud.
- Same camera for all three panels: input view 9 (elevation 50°), pulled back ×1.3 along its ray, one crop per row.
- Flat shading; mesh edges drawn on the MeshFlow meshes.
- The TSDF-input mesh is the "random 4,096, numpy seed 0" row of `2026-11-19_seeded_4k.md` (`<s>_k4random`).

![MeshFlow meshes, shapes 1-6](figures/2026-12-01_gt_points_meshes_1.png)
![MeshFlow meshes, shapes 7-12](figures/2026-12-01_gt_points_meshes_2.png)

**What the clean-GT input was.** The input was 200,000 area-uniform GT surface samples (`scripts/gt_samples.py:23`,
seed 3). MeshFlow took its own random 4,096 of them (`third_party/meshflow/meshflow/utils/mesh.py:67-75`, called from
`pipelines/meshflow_pipeline.py:288`), with the torch RNG seeded to 42 (`src/photo2mesh/mesh/meshflow_cvpr.py:84`).
The mesh is mapped back to the GT frame by the exact inverse of MeshFlow's normalisation
(`meshflow_cvpr.py:108-109`).

**Where Chamfer comes from** (`src/photo2mesh/eval/protocol.py`):
- `score_mesh` (`:58-70`) first merges duplicate vertices (`:60`).
- It normalises the GT and the prediction together: GT bbox centre, largest extent 1 (`:61-63`).
- It then calls `chamfer_hausdorff` on **`sample_surface(pr_n, 5000, seed=0)` of the predicted mesh and
  `sample_surface(gt_n, 5000, seed=1)` of the GT** (`:64`).
- `sample_surface` (`src/photo2mesh/eval/metrics.py:15-25`) picks faces with probability proportional to area and
  draws a uniform barycentric point in each. The vertices are never used.
- Chamfer = mean nearest-neighbour distance a→b plus b→a, not squared, ×100 (`protocol.py:27-31`).
- NC and F1 use 100,000 surface samples the same way (`:65-67`).
- Recomputed now from the saved meshes, the stored values reproduce to < 0.001 on all 24 meshes.

**Why ~265 vertices score 2.93.** Set B, mean ± std over 12 shapes:

| | clean-GT-points mesh | TSDF-input mesh (seeded 4,096) |
|---|---:|---:|
| vertices (GT meshes: 2,506 ± 1,765) | 265 ± 119 | 635 ± 213 |
| **Chamfer, protocol v1 (5k surface samples each)** | **2.93 ± 0.49** | **6.20 ± 1.69** |
| same, but mesh vertices instead of surface samples | 8.00 ± 1.64 | 9.36 ± 2.52 |
| floor: GT vs an independent 5k sampling of the GT | 2.37 ± 0.42 | 2.37 ± 0.42 |
| Chamfer with 100k samples each (floor 0.54 ± 0.09) | 1.50 ± 0.41 | 5.12 ± 1.62 |
| exact mean distance, mesh samples → GT triangles | 0.65 ± 0.22 | 1.68 ± 0.55 |
| exact mean distance, GT samples → mesh triangles | 0.65 ± 0.22 | 3.30 ± 1.42 |
| 95th percentile, GT → mesh | 1.50 ± 0.40 | 12.9 ± 7.5 |

(All distances ×100, as fractions of the GT's largest extent.)

- **The 5k-sample Chamfer has a floor.** Two samplings of the same surface are about 0.01 apart, so even a perfect mesh
  scores 2.37 (`perfect_scores`, `protocol.py:100-108`; it is stored in every mesh json as `CD_floor`). The
  clean-GT-points meshes are only 0.56 above it. With 100k samples the floor drops to 0.54 and these meshes score 1.50.
- **The meshes really are within about 0.65% of the GT surface on average.** The exact point-to-triangle distances
  (Open3D) need no sampling floor. Set B is mostly CAD-like parts: large planar faces, cylinders and a few spheres.
  - The GT's vertices sit mostly on curved tessellation, so a few hundred well-placed vertices cover the flat faces
    exactly.
  - The error that remains is visible in the renders: faceted spheres and cylinders (thingi_73155, thingi_103356) and
    chamfered small features (the "10" on thingi_105924, the letters of thingi_59706).
- **It is not a vertex-only score.** Scored on vertices, the same meshes would get 8.00, about 3× worse.
- **The TSDF-input mesh is worse because of holes and missing parts, not because of the vertex count.** Mesh → GT is
  only 1.68, but GT → mesh is 3.30, with a 95th percentile of 12.9. Large parts of the GT have no mesh near them
  (holes, floaters, the unseen underside), visible in the right column.

## 2. How the regions of `2026-11-19_regions.png` were labelled

**Code:** `scripts/gt_regions.py` writes `outputs/<s>_dense/eval/gt_regions.npz`. The GT is used only to label and
score; no filter reads it.

**Samples:** the 100,000 GT surface samples of the protocol sampler (`sample_surface`, seed 0, `gt_regions.py:113`), in
protocol v1's normalised frame (GT bbox centre, largest extent 1).

**Cameras:** the 8 default input views (`configs/default.yaml` `points.view_ids` = 0, 2, 4, 6, 9, 11, 13, 15), taken
from `data/scenes/<s>/gt_cam_poses.npy`: OpenGL camera-to-world, 518 px, yfov 40°, focal 711.6 px
(`gt_regions.py:48-57`). Projection is at `:60-67`.

**Constants:** `THIN, EDGE_PX, EDGE_REL, VIS_TOL = 0.03, 3, 0.02, 0.002` (`gt_regions.py:34`).

| region | rule | threshold | code |
|---|---|---|---|
| **unobserved** | Seen by none of the 8 views. A view sees a sample when it projects inside the image, lies in front of the camera, and the ray from the camera centre hits the GT no earlier than the sample's distance minus the tolerance. | tolerance 0.002 of the extent | visibility `gt_regions.py:119-124` (ray cast `:122`, test `:123`); label `:130` (`n_vis == 0`) |
| **boundary** | Seen by at least one view **and**, in that view, its pixel is within 3 px of the GT silhouette or of an occlusion edge in the GT depth image. An occlusion edge is a pair of neighbouring pixels whose ray distances differ by more than 2% of the smaller one. Why: our pixel filter erodes VGGT's foreground by 2 px, so this is where the input loses pixels. | 3 px dilation; 2% depth jump | GT depth image `:70-76`; edges + dilation `:79-93`; label `:125-127` |
| **thin** | Local thickness < 0.03 of the extent. Thickness is the median, over 5 rays, of the distance to the opposite GT surface. The rays are the inward normal plus 4 rays tilted 20° around it. "Inward" is the side where a point 1e-4 off the surface is inside the GT (Open3D `compute_occupancy`, ray parity), so badly oriented faces don't matter. Rays that hit nothing give inf (not thin). | 0.03 of the extent | `thickness` `:96-107`; label `:130` |
| rest | none of the three | | `scripts/zhong_gauss.py:54` |

**The regions overlap.**
- Boundary excludes unobserved by definition, since it needs a view that sees the sample.
- Thin overlaps both; for example thin ∩ boundary is 5.1% of thingi_105924.
- The figure gives each sample one colour, with later labels overwriting earlier ones: **unobserved over thin over
  boundary**, everything else grey (`scripts/zhong_report.py:178-181`).
- It plots a 40,000-sample random subset (seed 0, `:182`) from three viewpoints (`:184`).
- The per-region tables of 19 Nov do not use this priority. Each table row uses its own region mask, so a sample can
  count in two regions (`zhong_gauss.py:53-56, 86-88`). A gap point is assigned the labels of its nearest GT sample
  (`:79`).

**Set B shares of the GT surface:**

| region | share |
|---|---|
| boundary | 26–49% |
| unobserved | 4–36% |
| thin | 0–12% |
| rest | 27–54% |

- Thin is 0.0% on thingi_40550 and thingi_103356.
- Where the GT is not watertight (thingi_84620), the occupancy test that picks the inward side can be wrong, so the
  thin label there is less reliable.

## 3. The 4,096-point pick and the FPS

**Seeded random** (`scripts/select4k.py:37-38`):
```python
idx = np.random.default_rng(args.seed).choice(len(pts), args.n, replace=False)   # seed 0, n 4096
```
- Uniform **without replacement**, with equal probability per point.
- It picks from all 1,000,000 points of `outputs/<s>_dense/align/points_aligned.ply` (`select4k.py:34-35`).
- Seed 0 for every shape and method (`select.json` records `"method": "random", "n": 4096, "seed": 0`).
- The 1M source points are themselves an **area-uniform** sample of the fused TSDF triangles, also with
  `default_rng(0)` (`src/photo2mesh/points/fusion.py:61-72`). So the 4,096 points are, in effect, area-uniform on the
  fused surface. The fusion drops pieces under 1% of the area first; there is no Poisson-disk step.
- MeshFlow then calls `torch.randperm(4096)[:4096]` on them (`third_party/meshflow/meshflow/utils/mesh.py:74`). That
  only reorders the points, so MeshFlow sees exactly our 4,096.

**FPS** (`src/photo2mesh/points/fps.py:7-31`, `farthest_point_sample`):
- Our own NumPy implementation, not a CUDA kernel and not from a library.
- Exact greedy FPS on squared Euclidean distance: O(N·k) time, O(N) memory, float64.
- **Start:** the point farthest from the cloud's centroid (`:21-22`), so it is deterministic with no RNG.
- **Each step** takes `argmax` of the running minimum squared distance to the chosen set (`:28`), then updates that
  minimum with the new point (`:30`).
- Ties go to the lowest index (`np.argmax`).
- `select4k.py:39-40` calls it on the same 1M points, with k = 4,096.
- **Curvature-weighted FPS** (`select4k.py:41-43`): the same loop maximising `d² · w²` with
  `w = 1 + 2 · c / mean(c)`, i.e. distance × weight (`fps.py:23, 28`).
  - `c` is the PCA surface variation λ_min / Σλ over 16 neighbours (`fps.py:34-48`).
  - λ = 2 was fixed in advance.

## 4. The outlier metric is unsigned

**Code:**
- `surface_distance` (`scripts/equal_count.py:32-37`) returns Open3D `RaycastingScene.compute_distance`. That is the
  exact **unsigned** distance to the nearest GT triangle.
- Outliers are `d > 0.01` and `d > 0.02` in the normalised frame (`equal_count.py:50-51`).
- The same function is used for every outlier number of 16-19 Nov: `scripts/zhong_report.py:52-53` and
  `scripts/gapfill_outliers.py:75, 105, 166`.
- So a point 0.03 inside the solid counts exactly like one 0.03 outside.
- The separate "signed offset" column is a different statistic: the median signed distance along the GT face normal,
  over points within 0.05 (`scripts/conf_report.py:52-58`).

**Check:** for the 1M TSDF cloud of each set B shape (the same 1M draw, seed 0, as `equal_count.json`; the recomputed
outlier rates match the stored ones exactly), we marked each point as inside or outside the GT with Open3D
`compute_occupancy` (ray parity).

| | set B mean |
|---|---:|
| outliers > 0.02 | 23.9% of points |
| … inside the GT | 5.0% |
| … outside the GT | 18.9% |
| share of the outliers that are inside (pooled) | 21% |
| per shape | 0% (thingi_73155) to 50% (thingi_105924) |

- thingi_84620's GT is not watertight, so its inside/outside split (29% inside) is approximate. The other 11 GT meshes
  are watertight.

**Example: thingi_105924** (`docs/results/figures/2026-12-01_outliers_signed.png`):
- 20.8% of its points are outliers > 0.02: 10.5% inside and 10.3% outside.
- The histogram of distances signed by inside/outside has two tails.
- The slice (0.02 thick, at the height with the most inside outliers, seen from above) shows where the inside
  outliers come from.
  - The GT's top face is at y = +0.213.
  - The inside outliers sit at y = 0.176–0.192: the fused top face lies 0.02 to 0.04 **inside** the solid.
  - A second group sits at y ≈ −0.19 to −0.20, 0.04 to 0.05 above the GT's bottom face (y = −0.244), which no input
    view sees.
- The outside outliers are mostly on the vertical walls.

![Signed view of the outliers, thingi_105924](figures/2026-12-01_outliers_signed.png)

**What this changes.** The 17 Nov reading "the outliers are mostly an outward VGGT depth bias" holds for the bulk:
79% of the outliers are outside, and the median signed offset is +0.007. But about a fifth sit inside the shape, mostly
on horizontal faces seen at grazing angles or not seen at all. A filter that only removes points in front of the
surface would miss them.

## 5. Triangle Splatting (github.com/trianglesplatting/triangle-splatting)

Checked from a shallow clone of commit `4699df9` (24 Nov 2026) and its submodule `diff-triangle-rasterization`
(`6d61f4c`). The clone is in my scratch folder, not in the repo; nothing was built or run.

| question | answer | source |
|---|---|---|
| CUDA | **12.6**; "tested with Python 3.11 and CUDA 12.6" | `README.md:29`; `requirements.yaml` (`cuda=12.6`, `python=3.11`, `torch==2.4.0`, `torchvision==0.19.0`) |
| GPU | NVIDIA, required. Two custom CUDA extensions, built with `torch.utils.cpp_extension.CUDAExtension` (nvcc): `diff-triangle-rasterization` (`.cu` rasteriser, `compile.sh`) and `simple-knn` (from 3DGS). The README names no GPU model or VRAM figure. | `diff-triangle-rasterization/setup.py:24-41`; `.gitmodules` |
| Device handling | Hard-coded `"cuda"`: 85 lines with `.cuda()` / `"cuda"` in the repo's Python (train, render, metrics, mesh, the model). No CPU or MPS fallback. | e.g. `scene/triangle_model.py:136, 264-275`; `train.py:69-72` |
| Input format | **COLMAP** if `<scene>/sparse` exists (`sparse/0/{cameras,images,points3D}.bin` or `.txt`); otherwise **Blender / NeRF-synthetic**: `transforms_train.json` + `transforms_test.json` (`camera_angle_x`, frame c2w), with `points3d.ply` as the initial points, or 100k random points if that file is missing. `convert.py` runs COLMAP on raw images, as in 3DGS. | `scene/__init__.py:54-59`; `scene/dataset_readers.py:143-180, 232-257`; `convert.py:23-35` |
| Mesh output | (a) `create_off.py`: every triangle written as a coloured face (`.off`). Duplicate vertices are merged, but it is a triangle soup, not a watertight mesh. Use `train_game_engine.py` first so the triangles are opaque. (b) `mesh.py`: TSDF fusion of the rendered depths (Open3D, as 2DGS), `voxel_size` 0.004 by default. | `README.md:87-94`; `create_off.py:12-46`; `utils/mesh_utils.py:140-165` |
| Apple Silicon | **Training, rendering and `mesh.py`: no**; they need CUDA and nvcc. **`create_off.py`: yes**; it loads the checkpoint with `map_location="cpu"` and only uses torch on the CPU, so a model trained elsewhere can be exported on the Mac. The README never mentions macOS, MPS or the CPU. | `create_off.py:12` |
| Licence | Apache 2.0 (`LICENSE.md`), plus the Gaussian-Splatting licence (`LICENSE_GS.md`, non-commercial research) for the inherited 3DGS code | |

**What it means for us:**
- Our renders already come with exact cameras, so the Blender format fits without COLMAP: a `transforms_train.json`
  from `gt_cam_poses.npy` (OpenGL c2w, yfov 40°). It could start from our TSDF cloud as `points3d.ply` instead of random
  points.
- Training needs the lab GPU; it does not fit the laptop. Added under "Blocked" in `docs/status.md`.
