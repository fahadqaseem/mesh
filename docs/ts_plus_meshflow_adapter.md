# Starting Triangle Splatting+ from a MeshFlow mesh: adapter design

Fahad Qaseem Khawar, 6 Dec 2026. Design only: no training runs yet, and no code written yet. All line references are
to `third_party/triangle-splatting2` at commit `fcde03d` (Triangle Splatting+, "TS+"), which we never edit. The adapter
is planned for our repo, under `scripts/`.

Context: Prof. Zhong's 20 Nov decision makes "Triangle Splatting after MeshFlow" the proposed contribution. MeshFlow
gives a light, artist-style mesh (about 265 to 4,000 vertices). TS+ then optimises it against the photos. The goal is
to keep MeshFlow's connectivity and let TS+ refine geometry and colour. The garden run (6 Dec,
`docs/results/2026-12-06_grid_setup.md` section 5) shows why the connectivity has to be protected: left alone, TS+ ends
at 1.32 triangles per vertex, mostly isolated triangles.

## Summary

| Need | Where in TS+ | How |
|---|---|---|
| (1) Start from MeshFlow's vertices and faces | `scene/__init__.py:95` calls `TriangleModel.create_from_pcd` (`scene/triangle_model.py:223-276`) | Replace that method in memory before the scene is built (monkeypatch), from our runner script |
| (2) No densification | `train.py:236-252` | `--densify_until_iter 0` |
| (2) No periodic triangle pruning | `train.py:192-211` | `--start_pruning 1000000` (any value above `--iterations`) |
| (3) No final clean-up | `train.py:274-285`, hard-coded | Patch `TriangleModel.prune_triangles` and `_prune_vertices` so they count what would be removed but remove nothing |
| (4) Input | Blender/NeRF loader `scene/dataset_readers.py:275-351` | Our renders and `gt_cam_poses.npy` are already in NeRF form. The loader attaches no normal maps, so the adapter adds Metric3D normals |

Unchanged TS+ code does the rest: training, `render.py`, `metrics.py`. Never pass `--indoor`: it overwrites the flags
above (`arguments/__init__.py:165` `update_indoor`: `densify_until_iter 25000`, `start_pruning 3000`).

## 1. Loading MeshFlow's mesh instead of the Delaunay start

**Where it plugs in.** `train.training()` builds the model, then the scene, then the optimiser:
- `train.py:56`: `triangles = TriangleModel(dataset.sh_degree)`
- `train.py:57`: `scene = Scene(dataset, triangles, opt.set_weight, opt.set_sigma)`. This reads the cameras, then at
  `scene/__init__.py:95` calls `self.triangles.create_from_pcd(scene_info.point_cloud, init_opacity, set_sigma)`.
- `train.py:58`: `triangles.training_setup(...)` builds Adam over `vertices`, `vertex_weight`, `_features_dc` and
  `_features_rest` (`triangle_model.py:298-312`). It runs after `create_from_pcd`, so a replacement that sets the same
  attributes is picked up without further changes.

**What the original does** (`triangle_model.py:223-276`):
1. Deduplicates the SfM points.
2. Builds the Delaunay tetrahedralisation (`:242`) and takes all four faces of every tetrahedron, made unique (`:250-260`).
3. Sets these attributes, all on CUDA:
   - `vertices`: an `nn.Parameter`, [V,3];
   - `_triangle_indices`: int32, [T,3];
   - `vertex_weight`: an `nn.Parameter`, [V,1], `inverse_sigmoid(opacity)`;
   - `_sigma`;
   - `_features_dc` [V,1,3] and `_features_rest` [V,15,3] (spherical harmonics degree 3, per vertex);
   - `image_size` and `importance_score`: zeros, [T].

**Replacement** (`mesh_init(self, pcd, opacity, set_sigma)`, assigned to `TriangleModel.create_from_pcd`):
- Read the MeshFlow mesh from a path set in an environment variable or module global. That mesh is
  `outputs/<run>/mesh/meshflow_s<seed>.ply`, written by `scripts/mesh_eval.py`. It is already in the GT frame.
- Merge duplicate vertices and drop unreferenced ones. Otherwise TS+'s vertex clean-up (`train.py:213-227`) would remove
  unreferenced vertices and renumber the faces.
- Set the attributes as above:
  - `vertices` = the mesh vertices;
  - `_triangle_indices` = the faces as int32. Keep MeshFlow's winding: unlike `create_from_pcd:259`, do not sort the indices;
  - `vertex_weight` = `inverse_sigmoid(opacity)`, with `opacity` = `--set_weight`;
  - `_sigma` as in the original (`:269`);
  - `image_size` and `importance_score` = zeros [T].
- **Vertex colours.** MeshFlow meshes carry no colour. Initialise each vertex from the colour of the nearest point in
  our TSDF cloud (`outputs/<run>/points/points.ply` has RGB from the photos), converted with TS+'s own `RGB2SH`.
  Higher-order spherical harmonics start at 0, as in the original (`:235-237`). Fallback: grey (SH DC 0).
- Ignore `pcd` (the loader's point cloud). The Blender loader still needs a `points3d.ply` file in the scene folder
  (`dataset_readers.py:329-344`), and `Scene` copies it to `input.ply` (`scene/__init__.py:61`). The prep script writes
  the mesh vertices there, so the loader never generates its random cloud.

**How the patch is applied.** The runner `scripts/tsplus_from_mesh.py` runs in `.envs/tsplus`:
1. Put `third_party/triangle-splatting2` on `sys.path`.
2. `import train`. The module's `if __name__ == "__main__"` block (`train.py:368`) does not run on import.
3. Set the patches, then parse the same three parameter groups as `train.py:369-393`.
4. Set `train.lpips_fn = lpips.LPIPS(net='vgg').cuda()`. `training_report` reads it as a module global (`train.py:349`,
   created at `:388`).
5. Call `train.training(...)`.

We copy none of TS+'s training code, so upgrading TS+ only means re-checking the patched names.

Not used: the `--start_checkpoint` path (`train.py:62-64`). `restore` expects an optimiser state and calls
`training_setup` with the wrong signature (`triangle_model.py:168`), so it cannot carry a new mesh.

## 2. Flags that switch off densification and periodic pruning

All `OptimizationParams` fields are command-line flags (`arguments/__init__.py:81-141`, via `ParamGroup`).

| What | Code | Flag | Effect |
|---|---|---|---|
| Densification (1-to-4 midpoint splits; the 100 largest triangles are always split) | `train.py:236-252` → `add_new_gs` (`triangle_model.py:581-614`) | `--densify_until_iter 0` | The condition `iteration < densify_until_iter` is never true. This also disables the prune inside `add_new_gs` (`:612-614`) |
| Periodic triangle pruning (opacity, importance, image size) | `train.py:194-211`, active `if iteration > opt.start_pruning` | `--start_pruning 1000000` | The masks are still computed every 500 iterations, but never applied |
| Vertex clean-up | `train.py:213-227` | none | Removes only vertices that are unused and below the weight threshold. After the init clean-up every vertex is used, so it is a no-op. The section 3 patch makes that a guarantee |

These flags stay at their defaults; none of them changes the topology:
- the opacity floor ramp (`train.py:255-263`; 0.1 to 0.9999 between iterations 5000 and 24000, so the mesh ends opaque);
- the sigma schedule (soft to sharp edges, `:109-114`);
- the normal loss from iteration 5000 (`:159`).

`prune_triangles += 0.01` at `:263` only raises the disabled threshold.

**Optional, for the experiments in section 5:**
- `--lr_triangles_points_init 0` freezes the vertices, leaving colour and opacity only. Vertex positions already have
  learning rate 0 before iteration 1000 (`triangle_model.py:321-322`).
- `--set_weight 0.9 --lambda_weight 0` starts the mesh opaque instead of at opacity 0.28. Without pruning, transparency
  can no longer delete anything; this only changes how training behaves.

## 3. Blocking the final clean-up without editing third_party

After the training loop, `train.py:274-285` renders every training view, records each triangle's maximum blending
weight, and deletes triangles at or below 0.5: `triangles.prune_triangles(~mask_importance)` at `:285`. This is not
behind a flag, and it runs before `scene.save` (`:287`).

**Adapter.** Replace two methods on the class, from the runner, before `train.training()` is called:
- `TriangleModel.prune_triangles(self, mask)` (`triangle_model.py:557-570`) becomes a guard:
  - it records `int((~mask).sum())` (how many triangles TS+ would have deleted) in a list on the model;
  - it leaves `_triangle_indices`, `image_size` and `importance_score` unchanged.
- `TriangleModel._prune_vertices(self, vertex_mask)` (`:506-551`) also records and skips.

With the flags of section 2, the clean-up at `:285` is the only remaining call that would remove triangles. The guard
blocks it and still tells us how many triangles TS+ found useless (fewer than 0.5 blending weight in every training
view). That count is a useful diagnostic for the mesh: such triangles are hidden or unseen by the cameras. The runner
writes the counts to `tsplus_mesh.json` and checks that V and T at the end equal V and T at the start.

Rejected alternatives:
- Copying `training()` into our repo: duplicates 250 lines and drifts from upstream.
- Setting a huge `importance_score` before the clean-up: it is reset to zeros at `:276` and recomputed.
- Editing `train.py`: forbidden (third_party).

**Output.** `scene.save` writes `point_cloud/iteration_30000/point_cloud_state_dict.pt` (`triangle_model.py:78-94`):
vertices, triangle indices, weights and features. Our evaluation reads it directly. `render.py` loads it through
`load_parameters` (`triangle_model.py:98-152`, opacity floor 0.9999), so it runs unchanged.

## 4. Input for one of our shapes, and what we measure

### 4.1 Scene folder in the Blender/NeRF format

`scripts/tsplus_prep.py` (p2m env) writes `outputs/<run>/tsplus_scene/`:
```
transforms_train.json   camera_angle_x, frames: [{file_path: "train/view_000", transform_matrix: 4x4}, ...]
transforms_test.json    same, for held-out views
train/view_XXX.png      copies of data/scenes*/<s>/images_tex/view_XXX.png
test/view_XXX.png
points3d.ply            the MeshFlow mesh vertices (only so the loader does not invent random points)
normals/view_XXX.png    Metric3D normals (see below)
```

**Why the conversion is trivial:**
- `gt_cam_poses.npy` is camera-to-world in OpenGL axes in the normalised frame (`scripts/render_views.py:9`).
  `transform_matrix` uses the same convention; the loader flips it to COLMAP axes itself (`dataset_readers.py:286-294`).
- Images are 518×518 RGB on a white background, with yfov 40° (`render_views.py:134,148`). So
  `camera_angle_x` = 40° = 0.6981 rad; the focal is 711.6 px, matching the pipeline's known focal.
- No alpha channel: the loader's alpha compositing (`:300-306`) leaves the images unchanged.
- Pass `-w` (`--white_background`) so empty pixels render white (`train.py:66`).
- Resolution `-1` keeps 518 px (`utils/camera_utils.py:58-67`).
- Pass `--eval` so `transforms_test.json` is held out (`dataset_readers.py:323-325`).

**Normals are the one gap.** TS+'s normal loss reads `viewpoint_cam.normal_map` on every iteration (`train.py:140`).
Only the COLMAP loader fills it, by running Metric3D ViT-Large on each image (`dataset_readers.py:92-195`). The
Blender loader leaves it `None` (`:312`), so unmodified TS+ would crash at `:140` on Blender data.

The adapter wraps `sceneLoadTypeCallbacks["Blender"]` (looked up at call time, `scene/__init__.py:56`). The wrapper calls
the original reader, then adds `normal_map` (from `normals/<name>.png`, mapped to [-1, 1] as at `:137-140`) to each
`CameraInfo` with `_replace`.

The normal PNGs are made once per scene by `scripts/tsplus_normals.py` in a GPU job (`.envs/tsplus`). It uses the same
Metric3D model and commit TS+ uses (eb5b6fa in `ckpt/torch_home`) and the same preprocessing (`dataset_readers.py:167-189`).
Metric3D normals see only the photos, so the method stays photo-only. Rendered GT normals would be an oracle ablation
at most.

Alternative: write COLMAP text files (`sparse/0/{cameras,images,points3D}.txt`, PINHOLE) and let TS+ compute the
normals itself. But its train/test split is hard-coded as every 8th image (`llffhold=8`, `dataset_readers.py:228,
244-246`), which is not our held-out set, so the split would have to be patched instead. The Blender route keeps the
split explicit.

**Which cameras.** Two variants. Both put the cameras in the GT frame, where the MeshFlow mesh already is (camera
alignment, protocol v1).
- **A. GT render cameras** (`gt_cam_poses.npy`): upper bound, perfect poses. Start here.
- **B. Photo-only cameras:** VGGT's extrinsics (`outputs/<run>/points/cameras.npz`, OpenCV world-to-camera), mapped
  into the GT frame by the run's `align/sim3.json` (`s, R, t`, the same similarity protocol v1 applies to the points):
  - camera centre: `C_gt = s R C + t`;
  - rotation: `R_gt = R R_c^T`;
  - then flip axes to OpenGL;
  - focal: the known 711.6 px.

  Held-out views have no VGGT pose, because VGGT never saw them. Their test poses come from `gt_cam_poses.npy`, as
  in standard NeRF evaluation. Remaining pose error between train and test cameras lowers PSNR in B; that is part of
  what B measures.

**Train and held-out views:**

| Rig | Train (the views the pipeline uses) | Held out |
|---|---|---|
| 8 views (`data/scenes`, 16 renders) | 0,2,4,6,9,11,13,15 | 1,3,5,7,8,10,12,14 |
| 12 views, three rings (`data/scenes_low`, 24 renders) | 0,2,4,6,9,11,13,15,17,19,21,23 | the other 12 |

### 4.2 What we measure

`scripts/tsplus_mesh_eval.py` (p2m env) reads the MeshFlow input mesh and the final `point_cloud_state_dict.pt`, plus
TS+'s own `results.json` from `metrics.py`.

**Appearance (held-out views):** PSNR, SSIM, LPIPS from unmodified `render.py --skip_train` and `metrics.py`, as in
`slurm/ts_garden.sbatch`.

**Geometry (against the true mesh):** protocol v1 `score_mesh` (`src/photo2mesh/eval/protocol.py:58-70`): Chamfer,
Hausdorff, normal consistency, F1@0.005/0.01/0.02, V, F, watertight. Same metrics as HD-PEA. These are reported for the
MeshFlow input and the TS+ output side by side.

**Connectivity, before and after:**
- triangles per vertex = 3T / V_used, as in `scripts/ts_stats.py`;
- connected components, boundary edges, non-manifold edges, watertight.

  With fixed topology these must be identical before and after; that checks the adapter. The informative comparison is
  against the runs that may change topology (E3, E4 below).

**Geometry change:**
- vertex displacement from the MeshFlow start (mean, p95, max; ×100 in the protocol frame);
- flipped faces (face normal reversed against the start);
- optionally, self-intersections.

**Diagnostics:**
- triangles the final clean-up would have deleted (section 3);
- train time;
- peak GPU memory (sampled as in `ts_garden.sbatch`).

## 5. Planned experiments (not run)

One set B shape first, then 3, then all 12. Each run is one GPU job of minutes; the meshes have thousands of triangles,
not millions.

| Run | Start | Topology | Vertices | Purpose |
|---|---|---|---|---|
| E1 | MeshFlow | fixed | frozen (`--lr_triangles_points_init 0`) | how well the mesh alone can explain the photos (colour and opacity only) |
| E2 | MeshFlow | fixed | free | **main run**: does photometric refinement improve Chamfer and PSNR at the same V and F? |
| E3 | MeshFlow | TS+ default (densify and prune) | free | what fixing the topology costs or saves |
| E4 | Delaunay of our TSDF points (TS+ default) | TS+ default | free | TS+ without MeshFlow (reference) |

Cameras A first; B for E2 once A works. MeshFlow input: our TSDF cloud (the real pipeline). MeshFlow on clean GT
points is an oracle ablation.

**Smoke test before any table:** 1 shape, 2,000 iterations. It checks that:
- the patches fire;
- V and T are unchanged at the end;
- the normal maps line up with the renders (visual check of one view);
- the white background is handled.

## 6. Risks seen in the code

- **Colour lives on the vertices** (spherical harmonics degree 3 per vertex, `triangle_model.py:235-237,272-273`).
  - Our renders carry a procedural texture with many waves per object (sine waves at 2-10 per unit length, painted on a
    mesh subdivided to 0.015 edges, `render_views.py:70-91`). A 265-4,000-vertex MeshFlow mesh cannot represent that
    with per-vertex colour, so held-out PSNR will be capped by the topology, not by the optimiser.
  - The lighting moves with the camera (a directional light at each camera pose, `render_views.py:157`), so shading is
    view-dependent; the spherical harmonics can absorb part of it.
- **No regulariser keeps a connected mesh well-shaped.** In E2, vertices move under photometric and normal losses only,
  so faces can fold. We measure flipped faces; a Laplacian or anti-fold term would need our own loss, which means the
  adapter would also have to replace the loss.
- **Holes stay holes.** MeshFlow meshes from our TSDF clouds have holes: GT-to-mesh p95 12.9
  (`docs/results/2026-12-01_zhong_answers.md`). With fixed topology TS+ cannot close them.
- **Scale.** TS+'s thresholds were tuned on real scenes, but the ones that depend on world scale (`size_probs_zero`,
  the triangle area threshold) belong to densification, which is off. The vertex learning rate (0.0015 decaying to
  1.5e-5) is in world units; our objects fit the unit sphere with cameras at distance ~3. The displacement statistics
  will show whether it moves too much or too little.

## Open questions for Prof. Zhong

1. **Fully fixed topology, or constrained splits?** Per-vertex colour on a few thousand vertices cannot carry the
   texture of our renders. Options:
   - allow 1-to-4 splits with neighbours fixed so the mesh stays manifold (TS+'s splits leave T-junctions,
     `_update_params_fast`, `triangle_model.py:399`);
   - add a texture map or per-face colour on the fixed mesh;
   - accept a capped PSNR and judge on geometry.
2. **Should the vertices move?** Geometry refinement (E2) is the interesting case, but needs a shape regulariser
   (Laplacian, normal consistency, anti-fold). TS+ has none for connected meshes. Is a regulariser part of the
   contribution?
3. **Cameras:** report GT render cameras (upper bound), VGGT cameras aligned by the protocol's similarity
   (photo-only), or both?
4. **Which MeshFlow mesh is the input:** the real pipeline's (TSDF cloud, with holes) or clean GT points (oracle)?
   Holes cannot be fixed with fixed topology.
5. **Normal supervision:** keep TS+'s Metric3D monocular normals (photo-only), switch them off, or use GT normals as an
   oracle ablation?
6. **Success criterion:** lower Chamfer than the MeshFlow input at the same V and F? A PSNR target on held-out views?
   Both?
7. **Is this the "Triangle Splatting after MeshFlow" step he means?** That is, TS+ refines a fixed artist mesh (geometry
   and colour). Or should TS+ act only as an appearance layer on top of MeshFlow's geometry?

## Files the implementation will add (none in third_party)

| File | Env | Role |
|---|---|---|
| `scripts/tsplus_prep.py` | p2m | Writes the Blender-format scene folder (4.1), variants A and B |
| `scripts/tsplus_normals.py` | tsplus, GPU | Metric3D normals for the scene folder |
| `scripts/tsplus_from_mesh.py` | tsplus, GPU | Runner: patches (1, 3), parses TS+ flags, sets `train.lpips_fn`, calls `train.training`, writes `tsplus_mesh.json` |
| `scripts/tsplus_mesh_eval.py` | p2m | Section 4.2 metrics, before and after |
| `slurm/tsplus_mesh.sbatch` | | prep, normals, training (`--eval -w --densify_until_iter 0 --start_pruning 1000000`), `render.py`, `metrics.py`, evaluation |
