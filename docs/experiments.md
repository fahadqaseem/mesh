# Experiment log

One entry per run. Newest on top. Claude: append here after every run, and keep "Next up" current.

## Next up
Plan of 12 Dec (Fahad; `docs/decisions.md`, 2026-12-12), in order, commit and push after each. Route A reruns and
MeshFlow retraining wait.
0. [x] **Test model scene:** the Objaverse Fire Hydrant (7f9164e6018c4ec7a3585bbf6e6d70df; pending Prof. Zhong's OK,
       backup the Fire extinguisher), normalised, 24 views on the three rings + 8 held-out views with its own texture,
       known cameras: `data/scenes_r24/objaverse_hydrant_7f9164e6`, `data/scenes_heldout/objaverse_hydrant_7f9164e6`
       (test_model_scene entry).
1. [ ] **Mesh Splatting on the test model** (our VGGT points with the known cameras; random background if the white
       one leaves floaters): held-out PSNR / SSIM / LPIPS, Chamfer / F1 / NC, mesh statistics, time, memory, OBJ.
2. [ ] **Feature alignment of stretched triangles** (aspect ratio >= 2: long axis vs the GT's least-curvature direction
       and colour isolines), on the garden and test-model Mesh Splatting meshes.
3. [ ] **Design doc** `docs/anisotropic_stage2.md` (anisotropic restricted Voronoi diagram in place of effrdel).
4. [ ] **Our pipeline (MeshFlow default pick) and TS+ on the test model**, an OBJ at every step, one step-by-step figure.
5. [x] **Garden meshes for sharing:** binary PLY copies and a cropped centre version (garden_share entry,
       `outputs/meshlab/share/`).

Plan after the meeting of 11 Dec (Fahad; decisions in `docs/decisions.md`, 2026-12-11), in order, commit and push
after each. MeshFlow retraining is not started yet (Fahad).
1. [x] **Mesh Splatting on its own data:** done (meshsplat_setup and meshsplat_garden entries,
       `docs/meshsplatting_notes.md`): garden PSNR 24.71 / SSIM 0.762 / LPIPS 0.217 (paper 24.70 / 0.762 / 0.217),
       3.03M vertices, 6.29M faces, Table 3's connectivity reproduced; not a manifold, less isotropic than TS+.
2. [x] **TS+ garden mesh as OBJ** with counts and edge statistics: done (tsplus_garden_mesh entry,
       `docs/results/2026-12-11_tsplus_garden_mesh.md`, `outputs/meshlab/garden_tsplus_43616771.obj`).
3. [x] **MeshFlow check:** done (meshflow_check entry, `docs/results/2026-12-11_meshflow_default_pick.md`): its own
       examples 118-439 vertices; the default random pick gives 0.12-0.14x the vertices of the FPS starts (about 500
       instead of about 3,900) at about the same Chamfer (median ratio 0.89-1.04).
4. [x] **5 Objaverse candidates** for the single test model, Smithsonian and RWTT download check: done
       (objaverse_candidates entry, `docs/results/2026-12-11_objaverse_candidates.md`, page
       https://claude.ai/artifact/3R4BsqioiJTC89Pob5R8Ek). Waiting for Fahad's pick.
Then (proposed, after the pick): render the test model on the 24-view rig with its own texture; TS+, Mesh Splatting
and the MeshFlow pipeline (default pick) on it, every mesh as OBJ under `outputs/meshlab/`; where anisotropy can enter
Mesh Splatting.

Plan of 11 Dec, second part (Fahad, 08:15, after the meeting page; `docs/decisions.md`, 2026-12-11), in order:
A. [x] **a5 is the main Route A variant** (c5 won on Thingi by collapsing floaters; 19% flipped on ShapeNet's TSDF
       starts vs 4% for a5): recorded in decisions.md.
B. [x] **Cheap test of updating the connectivity** (Prof. Zhong, 7 Dec): done, it does not work in either form
       (connectivity_repair and connectivity_flips_training entries; `docs/results/2026-12-11_connectivity_repair.md`).
       Repair of e5nf's final mesh with V fixed: edge flips leave folds on 18% of faces, ball pivoting leaves holes
       (area x0.46). Edge flips during training (every 500, and every 100 as an extra) halve the folds but no more
       (17% of faces); with in-surface smoothing the colour effect goes too. The effect sits in the vertex positions.
C. [x] **TSDF min_views 2 as the default**, then the 24-view points and Route A's TSDF starts again: done
       (minviews2_rerun entry, `docs/results/2026-12-11_minviews2_rerun.md`). Points reproduce item 4 (Chamfer 5.39
       -> 4.54, MeshFlow start 6.03 -> 4.85). From the new TSDF starts a5 still improves the mesh (x0.89, was x0.84)
       while c5's extra cleaning is gone (x0.92, was x0.73): a5 now leads on Chamfer (3.71 vs 3.82) and on the object.

All three items of the second part are done. Open: the questions in status.md.

Plan of 11 Dec, first part (Fahad, 00:08; `docs/decisions.md`, 2026-12-11), in order: all done. Steps 1 and 2 of the plan of 10 Dec are
done (rig: 24 views; Route A: c5 best by the rule, a5 close second; entries below).
1. [x] **Step 3, ShapeNet:** done: 50 runs and the 10 controls (routeA_shapenet entry: colour-edge effect +0.05
       from GT starts); GT starts with VGGT cameras (camera_check_shapenet entry: no refinement left, x1.02 after ICP). On the glTF copy (the access covers `ShapeNet/shapenetcore-gltf` only). Screen: 83 of
       800 candidates (10 categories x 80) eligible; picked guitar, skateboard, laptop, lamp, bench
       (`configs/shapenet_shapes.txt`; MeshFlow training must drop them: `configs/eval_exclusion_shapenet.txt`).
       Submitted 00:39: pipeline 43653647 -> prep 43653648 -> 50 Route A runs (E1, E1bg, c5, a5, E2bg x 2 starts,
       queue 43653649) -> report 43653650 (`docs/results/2026-12-11_routeA_shapenet.md`). Control (same objects,
       procedural texture, E2bg): renders 43653673 -> prep 43653652 -> queue 43653653. Colour-edge effect measured on
       the GT's own material boundaries (`scripts/colour_boundary_check.py`, from `labels_tex`: shapenet_labels
       entry). Held-out photos re-rendered in the training draw order and the runs re-scored (shapenet_heldout_fix
       entry: the first ones showed other materials). VGGT's cameras failed on the skateboard and the lamp (RMS 2.7 / 2.0 after Sim(3), 0.03-0.05 on the
       other three; their points are 100% outliers), so their TSDF-start runs are not the object and stay out of the
       means; their GT starts are fine.
2. [x] **Fair-camera check:** done (camera_check entry). With VGGT cameras the TSDF-start gains hold (a5 x0.87,
       c5 x0.75; after ICP x0.90 / x0.79, as with GT cameras); the appearance gain mostly does not (+1.97 -> +0.58 dB
       on the object for a5). Claim: cleaning and denoising of the pipeline's start, no refinement of a good mesh.
3. [x] **(e) normal-part smoothing with a fold guard:** done (entry below). The guard stops flips (0.0-0.1%), but
       the runs that keep a colour effect (e5: a third of E2bg's) fail the geometry rule (Chamfer x1.22-1.30, NC
       0.72); e5slow is valid with no effect left. Not run on ShapeNet.
4. [x] **TSDF min_views 2 and 3 at 24 views**, for the next round only (step 3 keeps min_views 1): done
       (tsdf_minviews entry). min_views 2: outliers 21% -> 8%, points Chamfer 5.43 -> 4.54, MeshFlow start 6.09 ->
       4.86, uncovered 15.5% -> 18.5%; min_views 3 loses more surface for a worse MeshFlow start. Proposed: 2.
5. [x] **Clean-up before export:** done (cleanup entry). Only detached floaters go (105924, 77949 TSDF starts):
       a5 + clean-up held-out 27.02 vs c5 27.89, Chamfer x0.83 vs x0.73; on 77949 the floaters are attached and
       only c5 removes them.
6. [x] **Summary for the meeting, by 11 am:** `scripts/meeting_summary.py` -> `docs/results/2026-12-11_meeting_summary.md`
       (and a private artifact page): final version published 04:00 (page version 1796979303-591f).
Earlier items still open:
7. [ ] MeshFlow retraining with our own training code and a flexible input resolution (Dec 7 decision): plan in
       `docs/meshflow_training_plan.md` (design only; evaluation objects excluded from every training split). No
       training yet.
8. [ ] Fallback, only if Route A shows no improvement (Dec 7 decision): dense TS+, then simplification.
9. [ ] Points-stage Gaussians, if any: Gaussian Surfels (Dai et al. 2024) only. Gaussian gap fill is off the main path.
10. [ ] Unseen surface (the rig never sees the underside): views from below.
Done 10 Dec: first Route A (E1 / E2, `docs/results/2026-12-10_routeA_tsplus.md`); the shape smoothing term (Dec 7
decision) is now part of step 2.
Done 10 Dec: Mac vs Grid runtime of set B (Prof. Zhong's question), `docs/results/2026-12-10_mac_vs_grid_runtime.md`.
Done 20 Nov: the Friday meeting (methods.pdf, equal count, outliers, seeded 4K, follow-ups); 1 Dec: answers to the
20 Nov questions.

Done: env + pytest (11-06); MeshFlow weights downloaded (11-07); 8 Thingi10K shapes rendered v1 (Y-up, 2 rings x 8,
procedural texture); VGGT on all 8 scenes (16 views); alignment stage (camera Umeyama + ICP); point-cloud evaluation;
MeshFlow CPU vs MPS timing (11-07); input ablation on pencilpot (11-07); point cap 200k + raw.npz opt-in;
eval protocol v1 (11-07); Part A: 8 views + known focal + multi-view filter (11-07); hybrid MeshFlow (11-07);
overnight tooling (11-07); overnight run, 215 jobs, steps 1-5 (11-07);
Friday summary docs/results/2026-11-13_friday_summary.md (11-07); robustness run, Experiments A and B, 600 jobs (11-07);
point head vs depth unprojection (11-07); size bias explained by noise (11-07);
TSDF fusion made the default points stage, v3 headline rerun (11-09); Gaussian centres with msplat (11-09).
pipeline explainer docs/pipeline_explained.md (11-12); points_v1: points-first scoring, TSDF density sweep, Gaussian kernels, 866 jobs (11-12); ShapeNet/Toys4K prep script (11-12, tested on stand-ins); FPS input test, 242 jobs (11-13); gap filling TSDF + kernels, 139 jobs (11-14); dense default, 8/12/16 views, gap-fill figure (11-15).

## Template
```
### YYYY-MM-DD  <run name>
Goal:
Input: (scene, #views)
Config: (diff from default.yaml)
Result: chamfer=  nc=  f1=  verts=  faces=  time=
Notes / what I saw:
Next:
```

## Runs

### 2026-12-12  garden_share (plan of 12 Dec: the garden meshes for sharing)
Goal: binary PLY copies of the two garden meshes and a cropped centre version, small enough to send.
Input: Mesh Splatting run 43683069 and TS+ run 43616771 (state dicts at iteration 30,000, cameras.json).
Config: `slurm/garden_share.sbatch`, job 43683779 (CPU, under 1 min): `scripts/garden_share.py`: binary PLY (float32
  positions, uchar colour = SH DC term, int32 faces; only used vertices); the centre = every face whose three vertices
  lie within 1.6 units of the cameras' look-at point (least-squares intersection of the 185 optical axes; cameras 4.16
  units away, ring radius 3.65), the same centre and radius for both (same COLMAP frame), as PLY and OBJ.
Result (`outputs/meshlab/share/`, README.txt there): Mesh Splatting full 3,028,643 V / 6,286,559 F, 121 MiB PLY
  (297 MiB as OBJ); centre 301,670 V / 942,025 F, 16.0 MiB PLY, 34 MiB OBJ. TS+ full 2,194,592 V / 968,728 F, 43 MiB
  PLY; centre 192,334 V / 85,732 F, 3.8 MiB PLY, 11 MiB OBJ.
Notes / what I saw: the crop sphere holds the round table (its top just inside the sphere), the vase, the plant and
  the ground under the table (top and side density views, *_centre.png).
Next: nothing; on request a larger or smaller radius (RADIUS=... sbatch slurm/garden_share.sbatch).

### 2026-12-12  test_model_scene (plan of 12 Dec, step 0: the single test model)
Goal: the test scene every experiment of the plan uses: the Objaverse Fire Hydrant normalised, rendered with its own
  texture from known cameras; input images, GT mesh (OBJ) and cameras saved.
Input: `data/objaverse/glbs/000-045/7f9164e6018c4ec7a3585bbf6e6d70df.glb` (CC BY 4.0, jvouillon; 3 parts: the
  textured body, 89,726 faces, one 1024 px base-colour JPEG, and two small untextured parts, 418 and 69 faces).
Config: `slurm/test_model_prep.sbatch`, job 43683747 (CPU, 19 s): `scripts/render_views.py --texture maps` (new: the
  GLB's own materials with the texture sampled per pixel, not baked into vertex colours) --up y, normalised into the
  unit sphere (Y up, bbox centre at the origin), 518 px, yfov 40, radius 3, white background, alpha masks; 24 views
  (rings of 8 at 20, 50, -10 deg) and 8 held-out views (rings of 4 at 35 and 5 deg, azimuths +10 deg); light 2,
  ambient 0.5, 3x3 supersampling (the Grid preset, light 9 / ambient 0.9, clipped a colour channel on 61% of the
  hydrant's pixels in a 2-view test; light 2 / ambient 0.5 on none, mean colour 0.98x the texture's in red).
  `scripts/scene_export.py` (new): the textured GT as OBJ in the normalised frame, cameras.json (K, camera-to-world
  OpenGL, world-to-camera OpenCV) in both folders.
Result: `data/scenes_r24/objaverse_hydrant_7f9164e6` (images_tex/, images_tex_masks/, gt_normalized.ply 61,056 V /
  90,213 F, gt_textured/gt.obj, gt_cam_poses.npy, cameras.json, gt_transform.json), `data/scenes_heldout/objaverse_
  hydrant_7f9164e6` (8 views, cameras.json), `data/scenes/objaverse_hydrant_7f9164e6` -> scenes_r24 (for scoring);
  GT OBJ for MeshLab `outputs/meshlab/objaverse_hydrant_7f9164e6_gt/gt.obj` (+ mtl, texture); contact sheet
  `outputs/test_model/objaverse_hydrant_7f9164e6/views.png`. The exported OBJ re-renders like the GLB (silhouette
  IoU 0.9999, gradient correlation 0.987 inside the object; shading differs, the MTL has no metallic term).
Notes / what I saw: the object fills about 80% of the image height; the chains are thin; the base's underside is
  seen only by the -10 deg ring. The raw GLB sits far from the origin (node translation 33,162 / -29,372 units, float32
  positions near 30,000 with a 20,000-unit object: 2e-7 relative precision, no loss); everything after the node matrix
  is float64.
Next: VGGT points on the 24 views (start points for Mesh Splatting and TS+, and our pipeline's points).

### 2026-12-11  meshsplat_garden (plan after the meeting of 11 Dec, task 1: Mesh Splatting on its own data, garden)
Goal: Mesh Splatting (official code at 2a810a6) on Mip-NeRF 360 garden with the authors' settings, against the paper
  and our TS+ garden run: PSNR, time, memory, vertex and face counts, edge-length and aspect-ratio statistics, OBJ.
Input: `data/mipnerf360_ms/garden` (images_4 and the COLMAP model of `data/mipnerf360/garden`, with its own priors:
  Metric3D ViT-small normals, Depth Anything v2 Large depth, depth_params.json; 185 images, 24 held out).
Config: `slurm/meshsplat_garden.sbatch` (train.py -i images_4 --quiet --eval --test_iterations -1, full_eval.py's
  outdoor command; render.py with 4x supersampling; metrics.py), job 43683069, one H200 NVL, 32.1 min, host MaxRSS
  11.8 GiB. Earlier tries: 43682836 (a smoke test that could not pass) and 43683042 (taichi 1.7.1's pip check broke
  setuptools; TI_MANYLINUX2014_OK=1 now). Statistics: `mesh_stats.mesh_report` (new: triangles per vertex and face
  edge-neighbours, the paper's own measures; 9 tests pass), recomputed for both garden meshes (jobs 43683222,
  43683223; the other fields unchanged).
Result: PSNR 24.71, SSIM 0.762, LPIPS 0.217 (paper 24.70 / 0.762 / 0.217; TS+ 25.14 / 0.779 / 0.226); training 30.1
  min (paper: 48 min mean over Mip-NeRF 360 on an A100), peak GPU 25.2 GiB; V 3,028,643, F 6,286,559 (V/F 0.48,
  paper 0.48); triangles per vertex 6.23, median 5 (paper 6.2, 5); faces with 0/1/2/3/4+ neighbours 2/9/16/19/54%
  (paper's Table 3: 2/9/16/20/53%). Boundary edges 42.7%, non-manifold edges 1,996,233 (19.5%), 18,011 components.
  Edge median 0.75% of the scene radius (TS+ 1.53%), 10.8 px in the nearest camera (TS+ 16.6); aspect ratio median
  1.90, 47.3% >= 2, 7.7% >= 10 (TS+ 1.36, 25.8%, 4.0%).
Notes / what I saw: the paper's garden result reproduces on the Grid with taichi 1.7.1 for gstaichi. The mesh is
  twice as dense as TS+'s and far more connected, but not a manifold (54% of the faces touch 4 or more others) and
  less isotropic; no loss acts on triangle shape, so its elongated faces come from the Delaunay step and the vertex
  motion, not from a chosen anisotropy. OBJ: `outputs/meshlab/garden_meshsplat_43683069.obj` (297 MiB). Notes:
  `docs/meshsplatting_notes.md`, "Garden run".
Next: where anisotropy can enter Mesh Splatting (stage-1 triangle shape, the restricted Delaunay step, a shape term in
  stage 3), on the single test model once it is picked.

### 2026-12-11  meshflow_check (plan after the meeting of 11 Dec, task 3: MeshFlow with its default input)
Goal: MeshFlow on 2-3 of its own examples with its default input, exported; then our start meshes rebuilt with
  MeshFlow's default random pick (no FPS), vertex counts and Chamfer against the FPS starts (correction of 11 Dec).
Input: 3 gallery clouds of the facebook/meshflow Space at 6598f8d (chair 3420114342, goblet 0915630304, deer
  4533664683; 4,096 points each; the repo ships none). Part B: the dense cloud each FPS start was picked from
  (`outputs/<source>/align/points_aligned.ply`: GT samples, 12-view points, 24-view and 24-view min_views 2 TSDF points).
Config: `slurm/meshflow_check.sbatch`, job 43683043 (one H200, 18.6 min, 13.0 GB host). A: `inference_dit.py` with its
  defaults (seed 42, bf16, 28 steps, guidance 2.5). B: `scripts/mesh_eval.py --seed 0 --dtype fp32` on the whole cloud
  (MeshFlow picks 4,096 with torch.randperm), as for the FPS starts, so only the pick differs. The first try (43681864)
  stopped on a broken pipe after part A (fixed). Report: `scripts/default_pick_report.py` ->
  `docs/results/2026-12-11_meshflow_default_pick.md`.
Result: own examples: 118-439 vertices, 205-975 faces, none watertight. Start meshes, FPS -> default (mean vertices;
  median per-start Chamfer ratio default / FPS; default lower): Route A Thingi (14) 3,863 -> 495, 1.01, 5 of 14; set B
  v24m2 (12) 3,928 -> 561, 1.04, 2 of 12; ShapeNet (15) 2,958 -> 439, 0.89, 10 of 15. Mean F1@0.01 0.523 -> 0.509,
  0.581 -> 0.527, 0.551 -> 0.564. 38 starts scored (3 v24m2 starts are in two groups); the 2 threebox starts are not
  scored: their GT scene folder is gone (their default meshes: 78 and 698 vertices).
Notes / what I saw: with FPS input MeshFlow kept about one vertex per input point (3,900 of 4,096); with its default
  pick it makes artist-style meshes like its own examples, 0.12-0.14x the vertices (median per start) at about the
  same Chamfer. OBJ: `outputs/meshlab/meshflow_examples/` and `outputs/meshlab/start_meshes/` (FPS and default).
Next: the MeshFlow pipeline with the default pick on the single test model, once it is picked; Route A starts from
  now on have about 500 vertices instead of about 3,900.

### 2026-12-11  objaverse_candidates (plan after the meeting of 11 Dec, task 4: candidates for the single test model)
Goal: 5 Objaverse candidates for the one test model of all experiments (medium complexity, real textures, no texture
  painted onto a flat box) with thumbnails, licences and sizes, for Fahad to pick; can Smithsonian scans and RWTT be
  downloaded? Not all of Objaverse.
Input: Objaverse 1.0 metadata (allenai/objaverse at d77892b, 577 MB, no objects); Objaverse-XL's Smithsonian list
  (allenai/objaverse-xl at ee4fa27); the Smithsonian 3D API; RWTT's site, metadata and first zip.
Config: `scripts/objaverse_candidates.py` (rule fixed before looking: LVIS, CC BY / CC0, >= 2048 px texture on
  Sketchfab, 20k-300k faces, a capture method named, no low-poly or stylised tags; ranked staff pick, likes) inside
  CPU job 43681250 (srun --overlap, 39 s, 0.4 GB); top 80 thumbnails viewed; 14 GLBs downloaded (85 MiB) and
  inspected and rendered by `scripts/objaverse_inspect.py` (same way, 18 s and 25 s); page by `scripts/objaverse_page.py`.
Result: funnel 798,759 -> 46,207 LVIS -> 40,233 licence -> 16,461 texture -> 5,848 size -> 1,613 scan named -> 1,594.
  Five, all CC BY 4.0 photogrammetry, none watertight: Fire Hydrant (recommended; 90k faces, staff pick), Owl (160k),
  Birkenstock sandal (78k, one piece), Fire extinguisher (29k, one piece), Gargoyle statue (62k). Every Objaverse GLB
  looked at has 1024 px textures (Sketchfab originals 2k-8k). Smithsonian: downloadable, CC0 (2,407 in
  Objaverse-XL), web GLBs Draco-compressed (DracoPy decodes the test file: 94,836 V / 150,000 F), the test scan has no
  colour map. RWTT: downloadable (568 models, 7 zips, 41 GB; single files by range requests), full-resolution
  textures (4096 px x 290, 8192 px x 212), 407 of 568 CC BY.
Notes / what I saw: details and the page in `docs/results/2026-12-11_objaverse_candidates.md`. The test model sets the
  rig for every later run, so the pick waits for Fahad.
Next: render the picked model on the 24-view rig (plain renders of its own texture; untextured models plain grey),
  then TS+, Mesh Splatting and the MeshFlow pipeline on it.

### 2026-12-11  tsplus_garden_mesh (plan after the meeting of 11 Dec, task 2: the Dec 6 TS+ garden mesh as OBJ)
Goal: the TS+ garden run of 6 Dec (job 43616771) as an OBJ for MeshLab, with vertex and face counts and edge
  statistics (how dense, how isotropic), the baseline for Mesh Splatting's garden mesh (task 1).
Input: `outputs/ts_garden/tsplus_43616771/point_cloud/iteration_30000/point_cloud_state_dict.pt`, its cameras.json.
Config: `scripts/mesh_export.py` with `--train-width 1297` through `slurm/mesh_export.sbatch` (jobs 43681258: pixel
  column with the COLMAP-width focal, 4x too large; 43681866: corrected; 43682514: adds edge length by camera
  distance, 37 s, 1.0 GB). Statistics: `mesh_stats.mesh_report` (new: unique edges, components, valence, edge length
  vs median / bbox / scene radius / nearest camera, aspect ratio R/2r, distance bins; 8 tests pass).
Result: V 2,194,592, F 968,728 (V/F 2.27), boundary edges 90.7%, 529,172 components, valence mean 2.42; edge length
  median 1.5% of the scene radius, p95/p5 10.8, 16.6 px median in the nearest camera; aspect ratio median 1.36, 25.8%
  >= 2, 4.0% >= 10. Edges grow from 1.2% to 2.7% of the radius from the nearest to the farthest fifth while their
  image size falls from 26 to 11 px. OBJ 130 MiB: `outputs/meshlab/garden_tsplus_43616771.obj`.
Notes / what I saw: TS+'s garden output is a near-soup, not a connected mesh; mostly near-equilateral triangles
  with a thin tail. `docs/results/2026-12-11_tsplus_garden_mesh.md`.
Next: the same statistics for Mesh Splatting's garden mesh (task 1).

### 2026-12-11  meshsplat_setup (plan after the meeting of 11 Dec, task 1: Mesh Splatting env on the Grid)
Goal: the official Mesh Splatting code in its own env, for the garden run.
Input: `third_party/mesh-splatting` at 2a810a6 (submodules diff-triangle-mesh-rasterization b27f283, effrdel
  79a417f, simple-knn 86710c2), built from copies in `.envs/meshsplat-build/`.
Config: `slurm/meshsplat_setup.sbatch`: torch 2.6.0+cu124, libigl 2.5.1, effrdel without -march=native, mmcv 1.7.2
  without ops, no fused-ssim. Job 43681250 (mdt13, 13:49) failed its import test: gstaichi 2.4.0, tagged
  manylinux2014, needs glibc 2.27 ("/lib64/libm.so.6: version GLIBC_2.27 not found"); every gstaichi wheel does. Now
  taichi 1.7.1 (the newest real manylinux2014 cp311 wheel) stands in through a 3-line `gstaichi` shim on a .pth path
  (effrdel's intersect.py uses only core Taichi API). Job 43682354 failed in my test kernel (Taichi needs a source
  file; the test was on stdin); job 43682528 (mdt13, 18 s) passed: imports, a Taichi kernel with torch ndarrays on
  the CPU.
Result: env ready; Taichi prints "restricted version (no Vulkan / GGUI)" and a glibc warning but runs. The CUDA path
  is checked at the start of the garden job (`scripts/rdel_smoke.py`: the restricted Delaunay of an icosphere with a
  centre point and an outer shell of points must give back the icosphere's faces; a lone icosphere gives none, since
  effrdel drops faces on the convex hull), before any training.
Notes / what I saw: `pip check` notes that effrdel wants gstaichi (expected); `pip freeze` cannot read git details of
  the copied effrdel (harmless).
Next: garden run, job 43683042 (43682836 stopped at the first version of the smoke test).

### 2026-12-11  minviews2_rerun (plan of 11 Dec, second part, item C: TSDF min_views 2 as the default)
Goal: min_views 2 is approved as the TSDF default (24 views + min_views 2 beat 12 views on every column); rerun the
  24-view points and Route A's TSDF starts with it: how much of Route A's cleaning is left once the floaters are
  removed before MeshFlow?
Input: the 12 set B shapes (`configs/step5_shapes.txt`), 24 views (`data/scenes_r24`); Route A on thingi 105924,
  697228, 77949 (procedural texture) and 105924 with colour patches, TSDF start only (the GT starts do not depend on
  min_views), GT cameras, 8 held-out views, 30k iterations, as step 2.
Config: `configs/default.yaml` points.tsdf.min_views 2 and `fusion.py` TSDF_DEFAULTS (commit c0f73aa). Points:
  `RIGS=v24m2 slurm/rigs.sbatch` (43654989, 10:08-10:22; outputs/<s>_v24m2, MeshFlow start <s>_v24m2k4fps). Route A:
  `slurm/routeA2.sbatch` with PTS=v24m2, OUTROOT=outputs/routeA2_m2, NORMALS_FROM=outputs/routeA2; prep 43654990 (the
  patch shape's pipeline runs inside it), E1bg, a5, c5 through queue 43654994 (10:25-10:39); report 43655259:
  `scripts/minviews2_report.py` -> `docs/results/2026-12-11_minviews2_rerun.md`, `outputs/minviews2_rerun.json`.
Result:
  - Points, mean of 12 (min_views 1 -> 2): Chamfer 5.39 -> 4.54 (better on 9 of 12), F1@0.01 0.662 -> 0.715 (11), NC
    0.871 -> 0.891 (12), outliers 21.3 -> 8.3% (11), uncovered 15.5 -> 18.4% (worse on 11); MeshFlow start Chamfer
    6.03 -> 4.85 (10), F1 0.490 -> 0.581, NC 0.867 -> 0.890. Identical to item 4's min_views 2 runs on the 10 shapes
    that ran on an H200 both times; 290506 and 697228 (L40S in item 4) differ slightly.
  - Route A, TSDF starts, mean of the 3 procedural runs (min_views 1 -> 2):

  | variant | start Chamfer | Chamfer after | after / start | flipped % | area / start | held-out PSNR | on the object |
  |---|---|---|---|---|---|---|---|
  | E1bg (frozen) | 6.044 -> 4.135 | 6.044 -> 4.135 | 1.000 -> 1.000 | 0.0 -> 0.0 | 1.00 -> 1.00 | 19.53 -> 22.82 | 24.90 -> 24.77 |
  | a5 (main) | 6.044 -> 4.135 | 5.025 -> 3.706 | 0.843 -> 0.893 | 0.9 -> 0.5 | 1.00 -> 1.07 | 23.60 -> 28.02 | 26.87 -> 27.23 |
  | c5 | 6.044 -> 4.135 | 4.140 -> 3.824 | 0.731 -> 0.915 | 6.0 -> 3.0 | 0.80 -> 0.95 | 26.36 -> 29.19 | 26.73 -> 26.99 |

  - Per shape, start Chamfer min_views 1 -> 2: 105924 4.67 -> 4.37 (16 components -> 1), 697228 5.28 -> 5.03, 77949
    8.19 -> 3.01 (the attached floaters only c5 removed: c5's old result 3.85), patch shape 5.40 -> 4.59.
  - a5 vs c5 from the new starts: Chamfer better on 3 of 4 runs (77949: 2.60 vs 2.54), on the object better on 4 of 4,
    flipped 0.2-0.9% vs 0.9-7.2%. a5's F1@0.01: 0.46 -> 0.54, 0.57 -> 0.69, 0.84 -> 0.89.
Takeaway: min_views 2 removes before MeshFlow most of what c5's shrinking removed after it; the new start alone is as
  good as c5 from the old start (Chamfer 4.13 vs 4.14). Route A still gains about 11% of the Chamfer with a5 (F1 up,
  under 1% flips), which is denoising rather than floater removal, and a5 now beats c5 on geometry and on the
  object; c5 keeps a higher whole-image PSNR (29.19 vs 28.02, background pixels), so step 2's rule would still pick
  c5. Not rerun: ShapeNet's TSDF starts; the VGGT-camera variant.

### 2026-12-11  connectivity_flips_training (item B, second half: edge flips during training, V fixed at each pass)
Goal: the repair after the fact fails because e5nf's vertices move too far (entry below), so flip edges during
  training, before they get that far, with a weak in-surface smoothing if slivers remain. The plan made this step
  conditional on the repair working, which it did not; I ran it anyway as a cheap check of whether flips must come
  before the motion (12 runs, 17 minutes). Flips every 100 iterations (e5nfF100) is my addition: e5nf's curve and the
  smoke test put the folds in the first 500 iterations of motion.
Input: thingi_105924, patch photos and the procedural control, both starts (outputs/routeA2's start meshes and scene
  folders, linked), 30k iterations.
Config: `slurm/routeA2.sbatch` variants on e5nf (`--random_background --smooth normal_lap --smooth_kappa 0.5`, no
  guard): e5nfF `--flip_every 500`, e5nfF100 `--flip_every 100`, e5nfFt `--flip_every 500 --tangent_smooth 0.5`
  (`scripts/tsplus_from_mesh.py`). A flip pass runs `flip_repair_rounds` on the CPU along the vertices' own PCA axes
  (quality flips only below 20 degrees) and swaps the face list in place; in-surface smoothing = the tangential part
  of the uniform Laplacian, weight g_rms / (kappa_t e). Smoke test 43654893 (e5nfFt, 1,600 iterations); runs: queue
  43654896 (OUTROOT outputs/routeA2_flip, 09:47-10:04; training 14-16 min per run, flip passes 1.1-1.4 min in all at
  every 500, 4.7-5.4 min at every 100); scored by 43654899 into the same report; figure 43654988
  (`scripts/connectivity_figure.py` -> `docs/results/figures/2026-12-11_connectivity_folds.png`).
Result (means of the 2 control runs; faces on >= 2 folds stands in for flipped, since new faces have no start
  orientation; Chamfer after / start):
  | mesh | faces on >= 2 folds | fold edges | area / start | AR >= 10 | Chamfer | NC | F1@0.01 | held-out PSNR | on object | colour effect TSDF / GT |
  |---|---|---|---|---|---|---|---|---|---|---|
  | e5nf (no flips) | 44.0% | 56.8% | 5.86 | 33.1% | 0.871 | 0.904 | 0.787 | 29.36 | 25.95 | +0.087 / +0.090 |
  | flips every 500 | 17.1% | 35.1% | 8.13 | 17.3% | 0.938 | 0.859 | 0.720 | 27.04 | 25.32 | +0.060 / +0.066 |
  | flips every 100 | 16.8% | 34.5% | 8.71 | 16.6% | 0.956 | 0.847 | 0.689 | 27.08 | 25.20 | +0.061 / +0.057 |
  | every 500 + in-surface smoothing | 10.9% | 22.4% | 1.41 | 5.3% | 1.391 | 0.817 | 0.549 | 23.41 | 23.29 | +0.005 / +0.010 |
  | a5 (main) | 0.8% | 4.0% | 1.07 | 1.8% | 0.947 | 0.910 | 0.583 | 26.42 | 25.67 | +0.000 / -0.000 |
  - Folds over training (vertices' own axis): with flips every 100, 0.2-2.2% of interior edges at iteration 1,000,
    36-40% at 1,100 before that pass, 19-21% after it (vertices move from 1,000); every 500: 55-58% -> 29-30% at 1,500. From about 2,000 on,
    27-31% whatever the interval; the last passes remove under 1.5 points. 54-67k flips per run at every 500,
    123-133k at every 100.
Takeaway: flips during training halve the folds and no more: the tangling happens in the first 100 iterations of
  vertex motion and comes back after every pass, and five times as many passes change nothing. In-surface smoothing
  removes more folds and the area blow-up but also the colour effect, at Chamfer x1.39. With the entry below: the
  colour alignment lives in e5nf's vertex positions, and those positions are not a usable vertex set for any
  triangulation tried (flips stall, ball pivoting leaves holes; ball pivoting passes the letter of step 2's rule, an
  open question in status.md). Item B does not work in either form; nothing goes to ShapeNet. Points to remeshing
  with the found colour boundaries as constraints (question for Prof. Zhong).

### 2026-12-11  connectivity_repair (plan of 11 Dec, second part, item B: update the connectivity, V fixed)
Goal: Prof. Zhong's "update the connectivity" (7 Dec), cheap test first: e5nf puts the surface in the right place
  (Chamfer x0.87, F1 0.79) and keeps the colour effect (+0.09), only its connectivity breaks (44% flipped, area x5.9):
  can the connectivity over e5nf's final vertices be repaired with V fixed, and does the effect survive?
Input: thingi_105924, patch photos and the procedural control, both starts, e5nf's final vertices (outputs/routeA2).
Config: `slurm/connectivity_repair.sbatch` (job 43654858, 09:41-09:46): `scripts/connectivity_repair.py` ->
  `photo2mesh.mesh.connectivity` (new): (flip) edge flips on the run's own faces, flips that remove folds first, then
  flips that raise the smallest angle (flip_repair_rounds; fold = an interior edge whose two faces overlap along the
  vertices' own PCA normal axis; non-manifold edges, 11-16% of MeshFlow's edges, never flip); (bpa) the same vertices
  triangulated again by Open3D ball pivoting (radii 0.5-2.8 x the start's median edge). Each repaired copy rendered on
  the 8 held-out views by TS+'s render.py with the run's own per-vertex colours (no re-fit), then
  `scripts/connectivity_repair_eval.py` -> `docs/results/2026-12-11_connectivity_repair.md`. Folds and the
  on-boundary share are measured against the GT (normal axis at each edge; projection on the surface), so they apply
  to any face list; "flipped" (against the start) only exists while the faces are the start's.
Result (patch tsdf / patch gtref / control tsdf / control gtref):
  - e5nf as trained: fold edges 57 / 59 / 56 / 57%, area x9.8 / 12.2 / 5.5 / 6.2, AR >= 10 on 26-35% of faces,
    held-out PSNR 27.95 / 29.26 / 29.46 / 29.26.
  - flips: fold edges 40 / 39 / 37 / 35%, area x8.8 / 10.7 / 5.2 / 5.8, AR >= 10 20-25%, Chamfer and F1 unchanged,
    PSNR 24.46 / 25.74 / 26.93 / 26.55 (-2.5 to -3.5 dB; on the object -4.5 to -5 dB).
  - ball pivoting: fold edges 10 / 8 / 8 / 5%, AR >= 10 1-4%, but holes: area x0.32-0.51, 13-21% of the vertices
    unreached, ~3,000 boundary edges; Chamfer 5.60 / 4.55 / 4.59 / 3.89 (start 5.40 / 3.56 / 4.67 / 3.56), NC 0.71-0.83,
    PSNR 14.0-19.9.
  - Colour-edge effect (patch minus control; TSDF / GT start): e5nf +0.087 / +0.090, after flips +0.081 / +0.082, after
    ball pivoting +0.099 / +0.096 (+0.096 / +0.093 on edges that are not folds); a5 0.000.
Notes: the colour alignment is carried by the vertex positions: every face list over e5nf's vertices keeps it. But no
  repair of the final state gives a clean mesh. The vertices moved 1.7-2.4 edge lengths (median; p95 4.1-5.8), past
  many neighbours, which local flips cannot undo (greedy flips stall: a single vertex moved 1.3-1.6 cells past its
  neighbour already leaves 3 folds in the unit test); and e5nf bunches them (nearest-neighbour distance median 0.24-0.36
  edge lengths, start 0.70-0.74; gaps up to 2.1-2.75), so a fresh triangulation leaves holes. Verdict for the
  condition "if it works": no, not after the fact.
Next: flips during training (V fixed at each pass) before the vertices get that far: connectivity_flips_training
  entry above.

### 2026-12-11  camera_check_shapenet (step 3 follow-up to item 2: ShapeNet GT starts with the pipeline's VGGT cameras)
Goal: the ShapeNet GT starts improved a little even after ICP (a5 / c5 x0.96 over 5 objects) with GT cameras, which
  Thingi never showed: does it survive the pipeline's own cameras?
Input: guitar, laptop, bench (the 3 objects whose VGGT cameras fit), GT start (MeshFlow on 4k GT samples), own
  material colours; E1bg, a5, c5 trained with the VGGT cameras mapped into the GT frame by `align/sim3.json`, as in
  the camera_check entry (held-out views keep the render cameras); 9 runs, queue 43653903 (03:36-03:52).
Config: `slurm/shapenet_vggtcam_report.sbatch` (job 43653975): `scripts/icp_chamfer.py` ->
  `outputs/icp_chamfer_shapenet_vggtcam.json`; `scripts/camera_check_report.py --start gtref` ->
  `docs/results/2026-12-11_camera_check_shapenet_gtref.md`.
Result (mean of 3; GT cameras -> VGGT cameras): pose error 0.03-0.05 RMS (cameras 3 away), 0.5-0.7 deg mean.
  - Chamfer after ICP: a5 x0.978 -> x1.023, c5 x0.970 -> x1.018 (raw a5 x0.959 -> x1.005, c5 x0.946 -> x0.993).
    Per object, a5 / c5: guitar 0.924 / 0.924 -> 1.010 / 1.021; laptop 1.023 / 1.022 -> 1.044 / 1.037; bench
    0.986 / 0.962 -> 1.015 / 0.996.
  - On the object, gain over frozen: a5 +4.71 -> +2.33 dB, c5 +3.85 -> +1.73; held-out a5 28.26 -> 24.79, c5 27.63
    -> 24.52.
  - NC after: a5 0.825 -> 0.800 (start 0.780; the bench alone rises, 0.599 -> 0.751 / 0.718); flips 0.3-2.5% per run.
Notes: a pose error of 0.03-0.05 RMS undoes the small refinement of good ShapeNet starts, as it halves the appearance
  gain. The geometry claim is unchanged and now covers ShapeNet: with the pipeline's own cameras Route A cleans the
  pipeline's start and does not refine a good mesh.
Next: pose refinement during training (question for Prof. Zhong) is what could turn the GT-camera refinement into a
  pipeline result.

### 2026-12-11  tsdf_minviews (plan of 11 Dec, item 4: TSDF min_views 2 and 3 at 24 views, for the next round)
Goal: does requiring 2 or 3 depth maps per surface voxel remove the 24-view rig's outliers (21%) without losing much
  surface, and what does it do to the MeshFlow start mesh? Step 3 keeps min_views 1 (plan: not mid-run).
Input: the 12 set B shapes, 24 views (step 1's rig), Grid renders.
Config: `slurm/tsdf_minviews.sbatch` (array 43653614, 12 tasks of 6-10 min, 00:35-03:41, behind step 3 on purpose):
  VGGT once per shape with `--keep-raw` (step 1 kept no depth maps); min_views 1 / 2 / 3 fused from that same pass
  (`tsdf.min_views`, Open3D weight threshold k - 0.5); points vs GT (protocol v1) and MeshFlow on each cloud.
  `scripts/tsdf_minviews_report.py` (run inside 43653988) -> `docs/results/2026-12-11_tsdf_minviews.md`,
  `outputs/tsdf_minviews.json`.
Result (mean over 12; min_views 1 / 2 / 3):
  - points Chamfer x100 5.43 / 4.54 / 4.67 (better than 1 on 9 / 9 of 12); F1@0.01 0.658 / 0.711 / 0.711; NC
    0.870 / 0.891 / 0.898.
  - outliers > 0.02: 21.3% / 8.2% / 5.2%; GT surface uncovered @0.02: 15.5% / 18.5% / 21.5% (GT seen by no view
    10.1%, by fewer than 2 views 13.7%, by fewer than 3 views 16.6%).
  - MeshFlow start: Chamfer 6.09 / 4.86 / 5.04 (better on 10 / 7 of 12), F1@0.01 0.518 / 0.577 / 0.575, open
    boundary 16.9 / 8.0 / 5.6 object sizes.
  - Reproduction: min_views 1 vs step 1's v24 (two VGGT passes): 6 of 12 identical, the other 6 within 0.16.
Notes: min_views 2 takes most of the outliers for 3 points of surface (about the 3.6% of the GT that only one view
  sees); min_views 3 removes more but its MeshFlow start is worse than at 2, winning only on the floater-heavy shapes
  (94668, 77949). With min_views 2 the 24-view rig beats every rig of step 1 except on coverage. 103356 keeps 24%
  outliers at every setting (agreed on by 3+ depth maps: a consistent depth error). One MeshFlow sample per setting.
Next: min_views 2 for the next round (proposed; Fahad decides: status.md). Route A's cleaning gain on TSDF starts
  should shrink with it (expected, not measured).

### 2026-12-11  routeA_shapenet (step 3: Route A on 5 ShapeNet objects with their own material colours)
Goal: step 2's variants on real objects with real (material) colours: does the TSDF-start cleaning carry over, which
  variant keeps the mesh valid, and do free vertices move edges onto the material boundaries?
Input: guitar, skateboard, laptop, lamp, bench (`configs/shapenet_shapes.txt`), 24-view rig, 8 held-out views (photos
  re-rendered in the training draw order: shapenet_heldout_fix entry); E1, E1bg, E2bg, a5, c5 x 2 starts = 50 runs.
Config: `slurm/step3_submit.sh` (00:39): pipeline 43653647 -> prep 43653648 -> queue 43653649 (3 jobs x 4 workers,
  01:28-02:49); colour-boundary check + `scripts/routeA2_report.py` + re-score check in job 43653922's allocation
  (03:05; `docs/results/2026-12-11_routeA_shapenet.md`); Sim(3) ICP: `outputs/icp_chamfer_shapenet_{gtref,tsdf}.json`.
Result: pipeline per object (VGGT cameras vs render cameras, RMS after Sim(3); points Chamfer x100; TSDF start
  Chamfer x100): guitar 0.039, 4.0, 4.2; laptop 0.047, 9.3, 10.5; bench 0.030, 6.5, 7.6; skateboard 2.705, 74.5,
  73.7 and lamp 2.028, 73.6, 77.9 (cameras failed: TSDF starts out of the means). Means over the 8 runs kept per
  variant (5 GT + 3 TSDF starts):
  | variant | on the object | gain | held-out | Chamfer x: TSDF | GT | flipped % | edge length on material boundaries |
  |---|---|---|---|---|---|---|---|
  | E1 | 16.44 | | 24.68 | 1.000 | 1.000 | 0.0 | 0.166 -> 0.166 |
  | E1bg | 17.60 | | 21.94 | 1.000 | 1.000 | 0.0 | 0.166 -> 0.166 |
  | E2bg | 25.48 | +7.88 | 32.42 | 0.310 | 0.954 | 44.4 | 0.166 -> 0.242 |
  | a5 | 20.77 | +3.16 | 25.96 | 0.589 | 0.937 | 2.1 | 0.166 -> 0.162 |
  | c5 | 19.57 | +1.97 | 26.40 | 0.402 | 0.939 | 9.4 | 0.166 -> 0.177 |
  - TSDF starts: flipped a5 4.1%, c5 19.4% (guitar 28%, bench 19%, laptop 11%), E2bg 41%. The start meshes' ICP is
    meaningless (scale 0.57-0.85, bench 14 deg: it fits the floaters), the final meshes move little under ICP
    (guitar a5 1.78 -> 1.80, c5 1.44 -> 1.43): the gain is shape change, floaters removed.
  - GT starts after ICP: a5 x0.962 (guitar 0.924, skateboard 0.962, laptop 1.023, lamp 0.914, bench 0.986), c5 x0.964
    (0.924, 0.984, 1.022, 0.927, 0.962); raw a5 x0.937, c5 x0.939; ICP scale of the starts 0.986-0.996 (MeshFlow's
    size bias). F1@0.01 up on 4 of 5 (laptop down 0.80 -> 0.78).
  - VGGT on the procedural-texture photos of the same objects (control prep): cameras fit on all five, skateboard
    0.058 and lamp 0.041 included.
  - Colour-edge effect of E2bg (share of the edge length on the material boundaries after training, own colours minus the control:
    same object, procedural texture; controls 43653653, 02:55-03:18, checks in 43653922 / 43653956): GT starts (the
    same start mesh in both) +0.051 (guitar +0.081, lamp +0.100, laptop +0.109, bench +0.012, skateboard -0.048);
    TSDF starts (own VGGT runs, different start meshes) +0.069 (guitar +0.105, laptop +0.092, bench +0.011). On the
    edges no flipped face touches (folds excluded): GT starts +0.047, TSDF starts +0.050.
Notes: on real objects the TSDF-start cleaning is stronger than on Thingi (x0.59 / x0.40 vs x0.84 / x0.73), and c5's
  shrinking flips a fifth of those faces: only a5 stays under the 5% rule. From GT starts both refine a little after
  ICP (x0.96, thin parts: guitar and lamp x0.91-0.93), where Thingi got worse (x1.04): with GT cameras only (with
  the pipeline's VGGT cameras x1.02: camera_check_shapenet entry). E2bg leads on appearance (+7.9 dB on the object) at 44% flips; a5 beats c5
  on the object (+3.2 vs +2.0), c5 beats a5 on the whole image (26.40 vs 25.96). VGGT's camera failures are the plain
  materials, not the shapes.
  Free vertices move edges onto real material boundaries as well (+0.05 on average, +0.08 to +0.11 on 3 of 5 objects,
  the patch shape's size), still only at 44% flipped faces.
Next: answered in the camera_check_shapenet entry: the small refinement does not survive the pipeline's poses.

### 2026-12-11  shapenet_heldout_fix (step 3: held-out photos in the training photos' draw order; runs re-scored)
Goal: ShapeNet's on-object PSNR came out at 12-15 dB (Thingi 23-27). Cause: the held-out photos
  (`data/scenes_heldout/<s>/images_tex`) were rendered by another process than the training photos, and pyrender
  resolves coinciding faces of different materials by a per-process set order: the guitar's headstocks are red in the
  training photos and black in the held-out ones, the laptop's palm rest grey and yellow, its screen grey and white.
  No run can reproduce materials it never saw.
Input: the 5 step 3 objects; `labels_tex` (shapenet_labels entry); the 36 finished Route A runs.
Config: `scripts/shapenet_consistent_heldout.py` via `slurm/shapenet_heldout_fix.sbatch` (in job 43653757's
  allocation, 02:33-02:35): face-index renders of the training views in two opposite draw orders; where they differ,
  labels_tex says which part showed in the training photo (a vote); a topological sort of the votes gives the part
  order; the held-out views are drawn in it (old ones in `images_tex_v1`) and copied into the prepared scene.
  `scripts/rescore_heldout.py` via `slurm/heldout_rescore.sbatch` (job 43653761's allocation, 02:35-02:42): the runs'
  gt copies swapped (`results_heldout_v1.json` keeps the old scores), TS+'s metrics.py on the saved renders.
Result: the recovered order reproduces the training photos.
  | object | parts | part pairs with ties | training views vs training photos, pixels off (max) | held-out pixels changed |
  |---|---|---|---|---|
  | guitar | 79 | 68 | 0.000% | 0.8-5.7% |
  | skateboard | 14 | 16 | 0.000% | 0.06-0.6% |
  | laptop | 18 | 25 | 0.41% (mean 0.07%) | 13-28% |
  | lamp | 14 | 29 | 0.001% | 0.00% |
  | bench | 138 | 146 | 0.015% | 3.8-10.4% |
  Held-out PSNR before -> after (GT start): guitar E1 22.85 -> 29.38, E2bg 24.42 -> 36.63, c5 23.99 -> 32.67; laptop
  E1 15.56 -> 23.10, E2bg 16.00 -> 30.53, c5 15.79 -> 25.94; skateboard E1 28.38 -> 28.34; lamp unchanged. Means over
  the runs kept (failed TSDF starts out), 38 of 50 runs: held-out / on the object, E1 25.79 / 17.04, E2bg 33.04 / 25.11
  (+6.52 on the object), a5 27.00 / 21.31 (+2.72), c5 27.41 / 20.16 (+1.89).
Notes: the test photos play no part in training and TS+'s gt copies are byte-identical to the scene's photos, so the
  re-scoring is exact. train.log's held-out curve of runs trained before 02:35 is still against the first photos;
  render.py re-reads the scene, so every run rendered after 02:35 is scored against the new photos directly. Thingi
  scenes are one mesh each (no cross-part ties), so step 1 and 2 numbers are unaffected.
Next: re-run `slurm/heldout_rescore.sbatch` once the queue is empty (no-op if nothing is stale); final report.

### 2026-12-11  cleanup (plan of 11 Dec, item 5: clean-up before export; "a5 + clean-up" as a variant)
Goal: test "c5's lead comes from collapsing floaters": drop zero-area faces and pieces under 1% of the area from the
  trained meshes (`photo2mesh.mesh.cleanup`) and re-render the held-out views with only the kept triangles.
Input: step 2's E1bg, a5 and c5 runs (3 set B shapes + the patch shape, both starts; 24 runs).
Config: `slurm/cleanup_render.sbatch` (job 43653670, 01:21-01:30): `scripts/export_cleanup.py prepare` -> TS+
  render.py / metrics.py on `<run>/clean` -> `export_cleanup.py score`; `<run>/cleanup.json`.
Result: only the TSDF starts with detached floaters change (no GT start, nothing on 697228).
  - 105924 TSDF: E1bg 15 of 16 pieces dropped (4.6% of the area), held-out PSNR 20.08 -> 22.05; a5 15 pieces
    (1.7%), 25.08 -> 26.83, Chamfer 4.08 -> 3.98; c5 (28.31, Chamfer 4.02) only loses 325 zero-area faces.
  - 77949 TSDF: E1bg 8 of 9 pieces (2.7%), 17.65 -> 17.85; a5 8 pieces (1.6%), 20.87 -> 21.17, Chamfer 6.34 -> 6.16;
    c5 (24.83, Chamfer 3.85) unchanged.
  - Means over the 6 procedural runs: a5 + clean-up held-out 27.02 (a5 26.67, c5 27.89), Chamfer TSDF x0.829 (a5
    x0.843, c5 x0.731); E1bg + clean-up 23.54 (23.18), x0.962.
Notes: c5's lead is partly detached floaters, which a clean-up removes as well (105924: a5 + clean-up matches c5's
  Chamfer and gets within 1.5 dB), and partly floaters attached to the surface, which only c5's shrinking removes
  (77949: Chamfer 6.16 vs 3.85). c5's collapsed floaters end as zero-area faces (276-328 per TSDF run): the
  clean-up drops them for export.
Next: keep the clean-up as the export step for every variant; the meeting summary carries the "+ clean-up" rows.

### 2026-12-11  camera_check (plan of 11 Dec, item 2: Route A with the pipeline's own VGGT cameras)
Goal: how much of the TSDF-start gain (a5 x0.84, c5 x0.73) is the GT training cameras correcting VGGT's pose error.
Input: the 3 set B TSDF starts; E1bg, a5, c5 trained with the VGGT cameras mapped into the GT frame by
  `align/sim3.json` (held-out views keep the render cameras); 9 runs, queue 43653616 (00:50-01:23); ICP and report
  run inside job 43653670's allocation: `outputs/icp_chamfer_vggtcam.json`, `docs/results/2026-12-11_camera_check.md`.
Result (mean of 3; GT cameras -> VGGT cameras): mapped pose error 0.02-0.09 RMS (cameras 3.0 away), 0.4-0.9 deg.
  - Chamfer after / before: a5 0.843 -> 0.866, c5 0.731 -> 0.752; after ICP a5 0.901 -> 0.898, c5 0.783 -> 0.786.
  - PSNR on the object: E1bg 24.90 -> 23.74, a5 26.87 -> 24.32, c5 26.73 -> 24.03 (gain over frozen +1.97 / +1.83
    -> +0.58 / +0.29 dB); held-out PSNR a5 23.60 -> 22.39, c5 26.36 -> 24.46.
Notes: the GT cameras account for ~0.02 of the Chamfer gain (15% of a5's, 8% of c5's); after ICP the gains are
  identical. The
  geometry claim is now "cleaning and denoising of the pipeline's start mesh, with its own cameras; no refinement
  of a good mesh". The appearance gain does need exact cameras: pose refinement during training is the next thing
  to try. 697228 carries most of the pose error (one camera 0.39 off) and loses most (a5 x0.88 -> x0.92).
Next: meeting summary; pose refinement as a question for the meeting.

### 2026-12-11  shapenet_labels (step 3: which material each training camera sees, for the colour-edge test)
Goal: material boundaries on the ShapeNet GT that match what the training photos show.
Input: the 5 step 3 objects, 24-view rig (`data/scenes_r24/<s>/images_tex`).
Config: `slurm/shapenet_labels.sbatch` (`render_views.py --labels --check-against`), run inside GPU job 43653616's
  allocation (CPU queue full). Writes `data/scenes_r24/<s>/labels_tex` (face index + 1 per pixel, 1554 px).
Result: the first-ray labels drew boundaries across plain surfaces (guitar body, bench slats): ShapeNet models
  hold coincident faces of different materials (the two draw orders disagree on 86-100% of drawn pixels, part
  ids; the lamp holds a full textured copy of itself), and which one shows depends on pyrender's draw order, a set
  order that changes between processes (a fresh render differs from the training photo on 0-15% of pixels; the
  laptop's palm rest turns yellow). Labels in two opposite orders, each pixel taking the order whose photo matches
  the training photo: residual mismatch 0.03% (skateboard), 0.41% (laptop), 0.10% (lamp), 0.63% (bench), 1.81%
  (guitar) of pixels in the worst view (means 0.01-0.57%). Overlays (`outputs/tmp/mb_check/`) now put boundaries
  on the visible colour changes only.
Notes: per-part labels were not enough (a textured part carries several colours); labels are per face, as
  `colour_boundary_check.material_colour_mesh` stacks them (face counts checked). An earlier code-colour encoding
  failed (pyrender's unlit output is not the vertex colour: white comes out at 148), hence black/white bit planes.
Next: colour_boundary_check on the step 3 runs when they land.

### 2026-12-11  routeA_normal_smoothing (plan of 11 Dec, item 3: (e) normal-part smoothing with a fold guard)
Goal: keep E2bg's colour-edge effect (edges sliding onto colour boundaries) without its 44% flipped faces: the
  (a)-type Laplacian on the normal part of the displacement only (sliding free), plus a guard on faces that turn
  more than 90 deg from their start normal.
Input: thingi_105924 with hard-edged colour patches and with the procedural texture (the control), both starts
  (TSDF, GT), v24 rig, 8 held-out views; 6 variants x 2 textures x 2 starts = 24 runs.
Config: `slurm/routeA2.sbatch` variants e5 (`--smooth normal_lap --smooth_kappa 0.5 --fold_guard 0.1`, random
  background), e05 (kappa 0.05), e5slow (e5 on E2bgslow), e5g60 (guard from 60 deg, `--fold_cos 0.5`), e5nf (no
  guard), E2bgfg (E2bg + guard only). Queue 43653603 (2 GPU workers, 00:18-01:12); colour check + report run inside
  another job's allocation (CPU queue full): `docs/results/2026-12-11_routeA_normal_smoothing.md`.
Result (colour-edge effect = edge share on a colour boundary, patch photos minus control; TSDF / GT start;
  E2bg +0.104 / +0.106, a5 and c5 0.000; Chamfer after / before = mean of the procedural runs, rule <= 1.05):
  - e5: effect +0.035 / +0.030, flipped 0.1%, Chamfer 1.28, NC 0.90 -> 0.72, AR >= 10 on 37% of faces.
  - e05: +0.025 / +0.014, 0.0%, Chamfer 1.26. e5g60: +0.018 / +0.015, 0.0%, 1.22.
  - e5slow: +0.006 / +0.003, 0.0%, Chamfer 0.94, held-out PSNR 27.30 (c5 27.79, a5 26.42): valid, effect gone.
  - E2bgfg: +0.064 / +0.062, 0.0%, Chamfer 1.30 (patch GT start 1.63), NC 0.60.
  - e5nf: +0.087 / +0.090, 44.5% flipped, Chamfer 0.87, F1 0.79.
Notes: the guard stops flips (0.0-0.1% in every guarded run) but not slivers: with sliding free, vertices bunch up
  and normals roughen, so every guarded run that keeps a colour effect fails the geometry rule, and the one inside
  it (e5slow) has no effect left. Valid by the fixed rule: a5, c5, e5slow; best still c5. Not run on ShapeNet (the
  plan's condition, the effect with < 5% flipped faces inside the geometry rule, is not met).
Next: decide whether a sliding term worth keeping needs a sliver guard too (an aspect-ratio or area term), or
  whether colour alignment belongs in a remeshing step rather than in vertex motion (question for the meeting).

### 2026-12-11  icp_chamfer (plan of 11 Dec, item 2, part 1: step 2's runs scored after a Sim(3) ICP alignment)
Goal: how much of the TSDF-start Chamfer gain of a5 / c5 (x0.84 / x0.73) is only a frame (pose, scale) correction.
Input: step 2's E1bg, a5 and c5 runs of the 3 set B shapes, both starts (18 runs).
Config: `scripts/icp_chamfer.py` (job 43653622, CPU): 50k mesh samples -> 100k GT samples, trimmed ICP with scale
  (`photo2mesh.eval.align.icp_sim3`, trim 0.9); start and final mesh each aligned on their own, then protocol v1.
  Output `outputs/icp_chamfer_routeA2.json`.
Result: Chamfer after / before, as is -> after ICP:
  - TSDF starts: a5 105924 0.875 -> 0.939, 697228 0.881 -> 0.934, 77949 0.775 -> 0.830 (mean 0.844 -> 0.901);
    c5 0.861 -> 0.914, 0.863 -> 0.909, 0.470 -> 0.528 (mean 0.731 -> 0.784).
  - GT starts: a5 mean 1.014 -> 1.049, c5 1.008 -> 1.042 (all six runs >= 1.024 after ICP).
  - ICP on the start meshes is near identity (scale 0.97-0.99, rotation 0.2-0.8 deg, shift 0.2-1.2%), except
    77949's TSDF start: scale 0.81, 2.6 deg, 10% shift. Its floaters are more than the 10% the trim drops and pull
    the fit; once c5 has removed them, the final mesh's ICP is near identity again (0.95, 0.8 deg, 2.9%).
Notes: after ICP about a third of a5's TSDF-start gain and a fifth of c5's is gone (half and a third on the two
  shapes without the floater problem); the rest is shape change beyond a similarity. ICP with scale also removes
  MeshFlow's size bias (its meshes are ~4% too large; ICP scale ~0.98 even on the GT starts), which TS+ with GT
  cameras partly corrects. From the GT starts both end slightly further from the surface after ICP: no refinement.
  The VGGT-camera runs (part 2, camera_check entry) test the cameras directly.
Next: camera_check report (job 43653635).

### 2026-12-11  shapenet_prep (step 3 prep on the glTF copy of ShapeNet: download, screen, render)
Goal: 5 ShapeNet objects with real material colours for step 3 (plan of 10 Dec; plan of 11 Dec, item 1).
Input: `ShapeNet/shapenetcore-gltf` at d3e10fa344251d791219519742fc552a2e2be153 (the approval covers this repo, not
  `ShapeNet/ShapeNetCore`, which still answers "not in the authorized list"); 10 synsets x 80 models (seed 0):
  bench, camera, faucet, guitar, lamp, laptop, mug, pistol, rocket, skateboard.
Config: `sbatch slurm/shapenet_prep.sbatch` (job 43653609, mdt12, CPU, 00:26-00:37): `scripts/shapenet_gltf_download.py`
  (337 s), `scripts/shapenet_screen.py` one process per synset, then `--merge`; renders by `prep_dataset.py` (24-view
  rig and 8 held-out views, `--preset grid --masks`, own materials drawn opaque, two-sided). Screen rule as fixed on
  10 Dec (>= 3 colour groups, CIELAB dE >= 25 apart, each >= 5% of the area; enclosed surface <= 1%), plus one new
  rule: transparent materials (alpha < 242/255) on at most 1% of the area, since the renders draw them opaque.
Result: 83 of 800 eligible (rejections overlap: fewer than 3 colour groups 602, enclosed > 1% 379, transparent > 1%
  110). Eligible per synset: skateboard 25, guitar 22, laptop 21, bench 6, rocket 5, camera 2, lamp 2, faucet, mug
  and pistol 0. Pick (best per synset by colour groups, then unseen share; the top 5 synsets): guitar e0d17200,
  skateboard e7c330f4, laptop 3e9af28e, lamp 4ac2d95b, bench 1bace34d (`configs/shapenet_shapes.txt`; appended to
  `configs/eval_exclusion_shapenet.txt`). 240 (lamp) to 36,900 (guitar) faces; none watertight.
Notes: the glTF materials are flat PBR colours, no textures. The per-synset passes ranked an unseen share of exactly
  0.0 last (`or 1.0`); the merge read the CSV as text and ranked right, so the picks are unaffected (fixed). The
  procedural control renders needed a new subdivision (`render_views.py --refine edges`): trimesh's subdivide_to_size
  blew the guitar's slivers up to a 7.2 GB vertex buffer (43653651); with edges it is 4.3M faces (43653673).
Next: step 3 runs (routeA_shapenet entry, to come).

### 2026-12-10  routeA2 (step 2 of the plan of 10 Dec: Route A variants on the 24-view rig)
- Goal: every option of the plan on the same set B shapes, with the 24-view rig and both start meshes, plus one shape
  with hard-edged colour patches. Same metrics as before, plus held-out PSNR over iterations. The best variant comes
  from a rule fixed before the runs (status.md, 10 Dec).
- Command: `slurm/routeA2_submit.sh`, with RIG=v24, TOKENS="105924 697228 77949 105924p" and 12 VARIANTS.
  - Prep: 43643774.
  - Runs 0-29: 43643775, 8 at a time.
  - Runs 30-45: 43643898, 4 per GPU (`slurm/routeA2_packed.sbatch`), when only one GPU was free.
  - Runs 46-95: 43644147, through a queue (`slurm/routeA2_queue.sbatch`), 4 per GPU on whichever GPUs came free
    (one L40S, two H200).
  - Report: 43643776 (CPU), rerun as 43644904 with the two additions below. Output:
    `docs/results/2026-12-10_routeA2.md` and `outputs/routeA2_summary.json`.
  - Report checks on the first runs: 43643807 (held-out error split at the true silhouette) and 43643825 (in-surface
    colour-boundary test, with the procedural runs as control).
  - Flip location: `scripts/flip_location.py` -> `outputs/routeA2_flip_location_{tsdf,gtref}.txt`.
- Data:
  - Shapes: thingi_105924, thingi_697228 and thingi_77949 with the procedural texture, plus thingi_105924 re-rendered
    with hard-edged colour patches.
  - Views: 24 training views (`data/scenes_r24`) and 8 held-out views (`data/scenes_heldout`), which no run trains on.
  - Start meshes: MeshFlow (seed 0) on an FPS pick of 4,096 points, either of the 24-view TSDF cloud (the pipeline)
    or of clean GT samples (reference).
- Config: TS+ from the start mesh, faces fixed, 30k iterations. Variants: E1, E1bg, E2, E2bg, E2bgslow, (a) and (c)
  at kappa 0.05 and 0.5, (b), and Large Steps at lr 3e-2 and 3e-3 (set-up table in the report). All 96 runs were
  evaluated; none failed.
- Result, mean over the 6 procedural runs. Gain = held-out PSNR minus that of the frozen run with the same background.
  Chamfer is after / before.

  | variant | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | Chamfer after / before | flipped % | area / start |
  |---|---|---|---|---|---|---|---|
  | E1 (frozen) | 26.48 | 0.00 | 22.86 | 24 | 1.000 | 0.0 | 1.00 |
  | E1bg (frozen, random bg) | 23.18 | 0.00 | 24.87 | 68 | 1.000 | 0.0 | 1.00 |
  | E2 | 30.46 | 3.98 | 25.98 | 8 | 4.118 | 44.1 | 14.40 |
  | E2bg | 31.52 | 8.34 | 27.14 | 11 | 1.049 | 43.9 | 6.13 |
  | E2bgslow | 28.30 | 5.12 | 26.92 | 49 | 0.887 | 36.4 | 3.41 |
  | a05 | 25.46 | 2.29 | 26.97 | 69 | 0.947 | 0.0 | 1.01 |
  | a5 | 26.67 | 3.50 | 27.16 | 64 | 0.929 | 0.6 | 1.03 |
  | b | 24.65 | 1.48 | 26.81 | 75 | 1.166 | 1.3 | 2.11 |
  | c05 | 26.18 | 3.00 | 24.34 | 47 | 0.932 | 2.8 | 0.80 |
  | **c5 (best)** | **27.89** | **4.72** | 26.89 | 55 | 0.870 | 3.2 | 0.90 |
  | ls3e2 | 27.28 | 4.11 | 24.62 | 40 | 1.374 | 20.9 | 2.33 |
  | ls3e3 | 26.89 | 3.72 | 25.70 | 56 | 1.253 | 0.6 | 1.12 |

- Best by the rule: c5. Valid: a05, a5, c05 and c5.
  - a5 is ahead of c5 on the object in 6 of 6 runs (by 0.27 dB), and flips fewer faces.
  - c5 wins on the whole image from the TSDF starts, by collapsing the start mesh's floaters (their area goes to
    x0.00-0.43; about half of their faces flip as they shrink). Weighted by area, 0.1-2.3% of c5's surface is flipped.
- E1 vs E1bg: E1's white background hides the leftover triangles. E1 is 3.3 dB higher than E1bg on the whole image,
  but 2.0 dB lower on the object (6 of 6 runs).
- Colour patches:
  - With free vertices (E2, E2bg), mesh edges move onto the colour boundaries. Patch minus control is +0.08 to +0.11 of
    the edge length, and +0.06 to +0.09 counting only edges that no flipped face touches.
  - Every smoothing option removes the effect (within ±0.004).
- Report additions after the first report:
  - The colour-boundary test also gives the on-boundary share over the edges that no flipped face touches
    (`colour_boundary_check.py`, `tsplus_mesh_eval.edge_samples(return_edges=True)`, `tests/test_colour_boundary.py`).
  - The Chamfer-over-iterations table counts the runs that never get below their start. The old median iteration of
    750 for E2 mixed 0 (those runs) with 1,500 (the others).
- Takeaway:
  - Vertex motion helps the render: +2.0-2.3 dB on the object, with or without smoothing.
  - The mesh needs a smoothing term to stay valid. But the terms that stop the folding also stop edges from sliding
    onto colour boundaries.
  - From the clean starts no variant improves the geometry. From the pipeline's TSDF starts, c5 and a5 do (x0.73 and
    x0.84).
- Next: step 3 on ShapeNet, with E1, E1bg, c5 and a5, once access arrives. Not tried: smoothing only the normal
  direction, so that vertices can still slide along the surface.

### 2026-12-10  shapenet_screen (step 3 prep while ShapeNet access is pending; stand-in checks only)
- Goal: pick step 3's 5 ShapeNet objects by the plan's criteria as soon as access arrives:
  - different categories;
  - clearly different part colours;
  - no hidden interior parts;
  - the 24-view rig.
  `prep_dataset.py` only picked at random.
- New: `scripts/shapenet_screen.py` (render env, CPU job). Per candidate model, in the renders' frame:
  - colour groups: face colours as the renders bake them, grouped in CIELAB; groups of at least 5% of the area, at
    least 25 apart;
  - enclosed share: surface that none of 100 cameras on a sphere sees (pyrender depth test);
  - unseen share for the 24-view rig;
  - faces and parts;
  - a thumbnail and a contact sheet per synset, and a suggested pick (`pick.txt`).
  `prep_dataset.py --ids pick.txt` renders the picked objects and appends them to
  `configs/eval_exclusion_shapenet.txt` (the list MeshFlow training must drop).
- Found and fixed on the way (both would have hit step 3):
  1. `render_views.baked_copy` painted a material without UVs in default grey (trimesh's `to_color()` drops the
     material colour). Untextured ShapeNet parts are common. It now uses the material's flat colour.
  2. pyrender always culls back faces in depth-only passes, whatever the flags (`renderer.py`,
     `_bind_and_draw_primitive`), and its shaders do not light back faces. A mesh with inconsistent winding (common in
     ShapeNet) would show holes, or dark faces with `SKIP_CULL_FACES`. New `render_views.two_sided` draws every face
     with both windings; `--two-sided` is on for ShapeNet in `prep_dataset.py`. Thingi10K scenes are unaffected (no
     flag; STL winding is consistent).
- Check: jobs 43643798 (before the fixes) and 43643802 (after), on stand-ins in a ShapeNet layout:

  | stand-in | colour groups | enclosed | unseen by the rig |
  |---|---|---|---|
  | inner box sealed in an outer box with flipped winding | 80% / 20% | 0.198 (expected 0.200) | 0.324 (expected 0.333) |
  | three separate boxes, red / green / blue | 3 x 33% | 0 | 0 |
  | two-colour textured cube | 50% / 49% | 0 | 0.154 (the bottom face: the -10 degree ring sits above it) |
  | empty file | recorded as an error | | |

  Before the fixes, the flat colours came out grey (1 group) and the sealed box counted as seen.
  - Thumbnails of the flipped-winding box render solid and lit.
  - Tests: 61 pass, 6 of them new: Lab conversion, colour groups, depth test, sphere poses, baked flat colour,
    two-sided faces, exclusion list.
- Not available: ShapeNet's official train/val/test split file is not in the Hugging Face repo (55 synset zips,
  README, DATA.md). The exclusion list is the guard against training on evaluation objects.
- Data job for when access arrives: `slurm/shapenet_prep.sbatch` (CPU) runs three stages:
  - download (pinned revision 73b692a; the only job that downloads, so it does not source `common.sh`);
  - screen;
  - render the pick with the 24-view rig and the 8 held-out views.
  Compute nodes reach huggingface.co (check job, HTTP 200).
- Stand-in run 43643815 (screen + render, paths redirected to `outputs/tmp/screen_check`): picked the three boxes,
  rendered 24 + 8 views with masks and GT, and wrote the exclusion list and the shape list. The renders show the
  material colours from every ring.

### 2026-12-10  rigs (step 1 of the plan of 10 Dec: set B at 8 / 12 / 24 / 30 views, and the rig for steps 2 and 3)
- Command: `slurm/rigs.sbatch`, array 43643556 with one task per shape. Task 0 was rerun as 43643676 after the VGGT
  warm-up fix (ad2dc21). Report: `scripts/rig_report.py` (43643598, CPU) -> `docs/results/2026-12-10_rigs.md` and
  `outputs/rig_report.json`.
- Data: the 12 set B shapes (`configs/step5_shapes.txt`), rendered on the Grid (`render_views.py --preset grid`):
  - `data/scenes_r24`: 3 rings x 8 at 50, 20 and -10 degrees. The 8- and 12-view rigs are subsets of it.
  - `data/scenes_r30`: 3 rings x 10.
- GPUs: 8 shapes ran on an H200 (gmsap), 4 on an L40S.
- Config: default (VGGT fp32, known focal, TSDF with `min_views: 1`, 1M points, camera alignment), protocol v1.
  MeshFlow (seed 0) on an FPS pick of 4,096 points of each cloud gives the Route A start mesh.
- Result (mean over the 12 shapes):

  | rig | Chamfer | F1@0.01 | NC | outliers > 0.02 (%) | unobserved GT surface (%) | TSDF open boundary | MeshFlow start Chamfer | VGGT time / 8 views | GPU peak (GB) |
  |---|---|---|---|---|---|---|---|---|---|
  | 8 views | 5.12 | 0.558 | 0.825 | 13.7 | 23.4 | 32.1 | 5.42 | 1.00 | 7.9 |
  | 12 views | 4.83 | 0.644 | 0.859 | 15.0 | 12.7 | 40.6 | 5.42 | 1.72 | 8.1 |
  | 24 views | 5.39 | 0.662 | 0.871 | 21.3 | 10.1 | 56.9 | 6.03 | 4.84 | 8.7 |
  | 30 views | 6.06 | 0.562 | 0.858 | 27.1 | 10.1 | 66.5 | 7.02 | 6.96 | 9.0 |

- Rig: 24 views, by the fixed rule. 30 views lose to 24 on Chamfer, on F1@0.01 and on Chamfer for 11 of the 12 shapes.
  Paired, 24 minus 12 views:
  - Chamfer +0.55 ± 0.33;
  - F1@0.01 level;
  - outliers +6.3 points;
  - unobserved surface -2.6 points.
  This is flagged for Fahad in `docs/status.md`.
- At 30 views VGGT's camera RMS is above 0.05 on 7 of 12 shapes; at the other rigs it is on at most 1. VGGT's training
  config samples 2 to 24 images per scene.
- Reproduction: same cameras as set B, Grid instead of Mac renders.
  - Mean Chamfer changes by -0.45 (8 views) and -0.47 (12 views), and by up to 2.5 on one shape.
  - Check jobs 43643762, 43643764 and 43643765, on thingi_77949 and thingi_697228 at 12 views:
    - On the Mac renders, today's code reproduces the 6 Dec numbers exactly on an L40S, and within 0.1 on an H200.
    - On the Grid renders it gives today's numbers on both GPUs.
  - So the images cause the change, through VGGT's cameras: on thingi_697228 at 12 views the camera RMS goes from
    0.022 to 0.115.
  - Check outputs: `outputs/thingi_{77949,697228}_{chk12old,chk12old_h200,chk12new_l40s}`.
- VGGT timing: the first VGGT process in a job paid about 3 s more. An untimed one-image pass fixes it (ad2dc21).
- Takeaway: 24 views give the most coverage, while 30 views break VGGT's cameras. Neither beats 12 views on Chamfer,
  because the TSDF keeps the errors of every view, so outliers rise with the number of views.

### 2026-12-10  routeA2_smoke (step 2 smoke tests: every variant path, 2,000 iterations, before the array)
- Command: `slurm/routeA2_smoke.sbatch`. Job 43643607 (H200 via reqp, training only), 43643633 (+ TS+ render.py and
  metrics.py, `tsplus_mesh_eval.py`, the patch branch of the eval, `routeA2_report.py`), 43643646 (after the fixes below).
- Data: thingi_77949; start = the first Route A's TSDF-start mesh (MeshFlow seed 0 on an FPS pick of 4,096 points of
  `thingi_77949_grid12r3`); 12 train views of `data/scenes_r24` with alpha masks; the 8 held-out views. Vertices free
  from 1,000 at TS+'s vertex lr (no freeze, no x0.1: functional test, not the array's settings).
- Result at 2,000 iterations (start: Chamfer 5.08, F1@0.01 0.220, NC 0.840):

  | variant | held-out PSNR (render.py) | curve PSNR at 2k (1x) | Chamfer | F1@0.01 | NC | flipped % | area / start | max move |
  |---|---|---|---|---|---|---|---|---|
  | E1 (frozen, white bg) | 20.32 | 18.22 | 5.08 | 0.220 | 0.840 | 0.0 | 1.00 | 0 |
  | E1bg (frozen, random bg) | 20.74 | 20.03 | 5.08 | 0.220 | 0.840 | 0.0 | 1.00 | 0 |
  | E2bg | 26.08 | 29.05 | 3.64 | 0.648 | 0.810 | 33.5 | 5.50 | 0.268 |
  | (a) kappa 0.05 | 21.12 | 20.65 | 4.67 | 0.481 | 0.835 | 0.2 | - | 0.084 |
  | (b) normal-only (Adam on t) | 24.68 | 25.81 | 4.88 | 0.400 | 0.400 | 5.3 | 4.10 | 0.963 |
  | (c) kappa 0.05 | 20.82 | 20.18 | 4.08 | 0.347 | 0.910 | 6.9 | 0.71 | 0.224 |
  | (d) Large Steps, lr 3e-2 | 23.46 | 23.51 | 5.56 | 0.331 | 0.809 | 17.7 | 1.92 | 0.969 |

  All runs: V, T and faces unchanged; Large Steps round trip 6e-7 (cholespy); lambda of (a) and (c) 5.9e-4.
- What the smoke test changed before the array (rows in `docs/decisions.md`):
  1. The random background alone, vertices frozen, gave +3.3 dB held-out PSNR at 500 iterations (16.39 -> 19.71): new
     baseline E1bg (frozen, random background); the report scores each variant against the frozen run with the same
     background.
  2. (b) first projected Adam's 3D step on n0, which lets a consistent tangential gradient push a vertex along n0.
     Now V = V0 + t n0 with Adam on t. The far mover stayed (0.961 -> 0.963): 86 vertices moved > 5 median edges
     (E2bg: 5), partly crease or junction vertices (planarity of the normal tensor 0.57-0.76; median vertex 0.98) whose
     principal axis is one plane's normal, partly flat ones. Their faces are 5% of the faces but 25% of the area, so
     NC (area-weighted samples) drops to 0.40. Kept as (b); a normal-space version (2 directions at creases) is a
     follow-up if (b) looks useful.
  3. The curve disagreed with render.py + metrics.py by -3.0 to +2.1 dB, with the sign depending on the variant. Two
     causes: render.py renders at 4x supersampling (training: 1x until 20k), the smaller one (<= 0.4 dB here); and,
     mainly, TS+ reloads a saved model with an opacity floor of 0.9999 (`load_parameters`, solid triangles) while in
     training the floor is 0 until 5k and only reaches 0.9999 at 24k. So before 24k the trained state is a
     semi-transparent soup: frozen E1 scored 1.9 dB lower than its solid mesh, E2bg 2.9 dB higher (transparency hides
     its folds). Curve points now render as render.py renders a checkpoint (4x, floor 0.9999): the held-out PSNR the
     solid mesh would get if training stopped there; the as-trained value is kept as `test_psnr_train_state`.
  4. E2bg's geometry got better within 1,000 moving iterations (Chamfer 5.08 -> 3.64, F1 0.22 -> 0.65) while the mesh
     crumpled (area x5.5, 33.5% flipped). The first Route A's E2 ended at Chamfer 35.4 after 30k. The runs now save
     their vertices every 500 iterations (`curve_vertices.npz`) and the eval scores each (`geometry_curve`): Chamfer
     over iterations, not only at 30k.
  5. Large Steps at the paper's step size moves vertices by 19% of the object size in 1,000 iterations (17.7% flipped):
     far too large for a start this close; ls3e3 is the x0.1 row.
  6. Report bug fixed (curve averaging), report options `--figdir` / `--summary` for tests.
- Takeaway: every path runs; the array gets E1bg, a corrected (b), 4x curve points and geometry curves.

### 2026-12-10  render_grid (renders on the Grid that match the Mac renders; step 1 of the plan of 10 Dec)
- Goal: render the 24 / 30-view and held-out rigs on the Grid with the same look as every earlier scene (Mac renders).
- Env: `.envs/render` (`slurm/setup_render_env.sbatch`): pyrender 0.1.45 on OSMesa from conda-forge mesalib 24.3.4
  (25.x has no OSMesa: Mesa 25.1 removed it; first build 43643409 failed for that reason), PyOpenGL 3.1.7,
  trimesh 4.10.1, numpy 2.2.6 (as `.envs/p2m`).
- Check: view 0 and 13 of thingi_77949 / 105924 / 697228 at the Mac settings vs `data/scenes_low` (jobs 43643482,
  43643487, 43643536). Same cameras and texture, but OSMesa's images are 1.57x darker: Mac = 1.57 x Grid^0.95 per
  channel (residual 1 level of 255), i.e. the Mac's light came out about 3x brighter in linear terms; and OSMesa has no
  multisampling (binary alpha). Sweep of light / ambient and supersampling: light 9, ambient 0.9 (3x the nominal 3 and
  0.3) gives interior |diff| 1.2 levels (signed +0.3); silhouette band 14.2 / 7.9 / 5.8 levels at 1x / 2x / 3x
  supersampling. sRGB encoding instead of a brighter light: interior 11 levels and too little saturation, rejected.
- Adopted: `render_views.py --preset grid` (light 9, ambient 0.9, 3x3 supersampling). On all 12 set B shapes (36 views of
  the new `data/scenes_r24` vs `data/scenes_low`): interior |diff| 1.34 levels (worst view 2.3), signed +0.58,
  silhouette band 6.4, whole image 0.51. Alpha masks (second render on black) have fractional edges.
- Also: `--texture patches` (24 Voronoi cells of a fixed palette, hard edges, faces subdivided to 0.008); thingi_105924
  subdivides to 17.5M faces (11.5 GB peak at render time: its long CAD triangles split 4^k times).
- Takeaway: the 8- and 12-view rows of the rig table use the same cameras and (to 1-2 levels) the same images as the
  earlier set B runs, so they double as a reproduction check.

### 2026-12-10  routeA_tsplus (Route A: TS+ from the MeshFlow mesh, topology fixed)
- Command: `slurm/tsplus_routeA.sbatch` per shape (jobs 43643044-46; first try 43642793-95 failed at scene load,
  Pillow 12, fixed in 1d5b96e); report job 43643047 (`scripts/tsplus_report.py`); `scripts/tsplus_normal_check.py`.
- Data: thingi_105924 / 697228 / 77949, 12-view three-ring rig, 12 train / 12 held-out GT views; MeshFlow start meshes
  from the TSDF cloud and from clean GT points (FPS 4,096, seed 0); TS+ fcde03d defaults, 30k iterations,
  densify / prune / clean-up off; E1 frozen vertices, E2 vertices move.
- Result: held-out PSNR E1 → E2 20.57 → 23.37 (TSDF start), 22.08 → 27.51 (GT-points start); Chamfer 5.52 → 35.41 and
  3.16 → 4.24; NC 0.873 → 0.684 and 0.948 → 0.815; 45-47% faces flipped; AR ≥ 10 0.3-1.6% → 23.6-28.5%; area 7-69x
  GT. V/T/faces unchanged in 12 / 12 runs; 2.6-5.0 min, about 1 GiB per run. Vertex motion mostly Adam noise (move
  0.78-1.30x the pure-noise reference; neighbour cos -0.01 to 0.02 for GT-points starts, 0.06-0.14 for TSDF starts);
  no systematic move toward creases. Metric3D normals fine (cos 0.97-0.98).
- Takeaway: moving vertices helps the renders but scrambles the mesh. A smoothing term that stops incoherent motion
  is required before Route A can be judged. Report: `docs/results/2026-12-10_routeA_tsplus.md`.

### 2026-12-10  runtime_mac_vs_grid (set B runtime, Mac vs Grid; Prof. Zhong's question of 7 Dec)
Goal: compare the Mac's time for the 24 set B runs (12 shapes x 8 views / 12 views over three rings) with the Grid's.
Input: logs only. Mac: `outputs/mac_archive` (mem_guard seconds, dense_queue/status.tsv, file times). Grid: file times of
the set B runs (jobs 43616847, 43616848).
Config: no runs. Command: `python scripts/runtime_mac_vs_grid.py` (CPU, seconds).
Result: Grid 898 s of runs, 922 s of job time (15 min 22 s). Mac 809 s logged, about 881 s (14.7 min) with its unlogged
stages filled by its own means. VGGT 1.5x (8 views) and 1.8x (12 views) faster on the L40S. CPU stages 1.2-1.9x slower
on the Grid node. Report: `docs/results/2026-12-10_mac_vs_grid_runtime.md`.
Notes / what I saw: the earlier "24 runs, 14 min" was 22 runs in 13 min 43 s plus 2 runs in a test job (corrected in
status.md and the setb_grid entry). On the Grid, 12 views take only 1.5 s more than 8, so most of VGGT's 13-15 s is
reloading the checkpoint in every run. Two heavy GT meshes (thingi_1146183, thingi_103356) dominate the scoring on both
machines.
Next: nothing needed. If set B is rerun often: load VGGT once per job, score on CPU nodes.

### 2026-12-06  setb_grid (set B reproduction on the Grid, step 4)
Goal: check that the Grid gives the Mac's numbers (Fahad's 6 Dec plan, step 4).
Input: 12 set B shapes; (a) 8 views 0,2,4,6,9,11,13,15 from data/scenes (= Mac `_dense`); (b) 12 views over three
rings, + 17,19,21,23 from data/scenes_low (= Mac `_v12r3`). Renders byte-identical to the Mac's.
Config: default.yaml (VGGT fp32, known focal, TSDF, 1M points, camera alignment), protocol v1 + exact-distance
outliers (ds_report.score_new). Command: `sbatch slurm/setb_points.sbatch` (job 43616848, 13 min 43 s on one L40S
for 22 runs; thingi_84620's 2 runs were in test job 43616847, 1 min 39 s; corrected 10 Dec: 24 runs = 15 min 22 s), then `scripts/grid_compare.py`, `slurm/cd_spread.sbatch` (CPU, `scripts/cd_subsample_spread.py`).
Result: 8 views Grid / Mac: Chamfer 5.58 / 5.58, F1@0.01 0.469 / 0.469, recall all @0.02 0.682 / 0.682, outliers
> 0.02 23.9 / 23.9%. 12 views three rings: 5.30 / 5.29, 0.570 / 0.570, 0.797 / 0.797, 17.3 / 17.4%. Per shape 23 of
24 Chamfer differences <= 0.10; thingi_1146183 8 views -0.17.
Notes / what I saw: VGGT cameras and focal agree to float precision; fused pixels differ < 0.01%, TSDF faces ~0.1%;
Grid-vs-Mac cloud distance = the noise floor of two halves of one cloud. Chamfer std over 20 picks of the 5k cloud
points is 0.01-0.10, so <= 0.1 is pick noise. 1146183: an outlier blob at the min_part (1% of faces) threshold is
kept on the Mac and dropped on the Grid (Grid better). Also found: open3d loaded after trimesh (not only torch)
segfaults at exit on glibc 2.17; fixed with an env sitecustomize that loads open3d first (46 tests pass).
Report: docs/results/2026-12-06_setb_grid_vs_mac.md.
Next: merge after Fahad approves; Triangle Splatting on our shapes after MeshFlow.

### 2026-12-06  ts_garden  (Triangle Splatting+ and Triangle Splatting on Mip-NeRF 360 garden; Grid, L40S)
Goal: step 5 of the Grid plan: set up both methods in their own envs, train on garden, compare; find TS+'s mesh
  initialisation, densification and pruning (for starting it later from a MeshFlow mesh).
Command: `VARIANT=tsplus|ts sbatch slurm/ts_setup.sbatch` (CPU builds), `sbatch slurm/get_mipnerf360_garden.sbatch`,
  `VARIANT=tsplus|ts sbatch slurm/ts_garden.sbatch` (jobs 43616771 TS+, 43616715 TS; alh4).
Input: Mip-NeRF 360 garden, images_4, --eval (24 test views). TS+ @ fcde03d, TS @ 4699df9; authors' garden flags.
Config: TS+ torch 2.6.0+cu124 (paper env: 2.7.1, needs glibc 2.28), TS torch 2.4.0+cu124; nvcc 12.4; Metric3D eb5b6fa.
Result (PSNR / SSIM / LPIPS; train time; peak GPU; V; T; triangles per vertex):
  TS+: 25.14 / 0.779 / 0.226; 33.7 min (incl. Metric3D normals); 22.8 GiB; 2.19M V; 0.97M T; 1.32
  TS:  27.19 / 0.863 / 0.106; 58.9 min; 20.6 GiB; 13.6M V (soup); 4.52M T; 1.00
  TS paper garden: 27.20 / 0.863 / 0.106 (reproduced). TS+ paper: 360 average only, 25.21 / 0.742 / 0.294.
Notes / what I saw:
  - TS+ is ~2 dB below TS: the price of opaque, connected triangles. TS+ trains in half the time.
  - TS+ output is far from a connected surface (1.32 triangles per vertex; a closed mesh has ~6).
  - TS+ initial mesh = all faces of the Delaunay tetrahedralisation of the SfM points; densify = 1-to-4 midpoint
    splits (500-13000), pruning every 500 from 4000, plus a hard-coded final clean-up (report section 6).
  - Build fixes: gcc 9 vs nvcc 12.4 (conda gcc 12 for the Delaunay module), Metric3D needs mmengine + mmcv 1.x.
  - Report: docs/results/2026-12-06_grid_setup.md sections 5-6; figure docs/results/figures/2026-12-06_ts_garden_renders.jpg.
Next: set B reproduction once the data is copied; then plan the MeshFlow-initialised TS+ adapter with Prof. Zhong.

### 2026-12-06  grid_setup  (Wayne State Grid: env, checkpoints, GPU smoke test; branch grid/setup)
Goal: move the pipeline to the Grid (main machine from now on); steps 1-3 of Fahad's 6 Dec plan.
Command: `sbatch slurm/setup_env.sbatch` (jobs 43616589, 43616643, 43616648; mdtp), `hf download` x2 (pinned revisions),
  `sbatch slurm/check_gpu.sbatch` (job 43616653, alh4, L40S).
Input: VGGT's own `examples/kitchen` (8 photos); a 20k-point unit sphere for MeshFlow. No project data on the Grid yet.
Config: default.yaml + new keys: `device: cuda`, `points.vggt_ckpt: ckpt/vggt`, `points.vggt_dtype: fp32`.
Result: 43 tests pass. VGGT fp32 145 s (with cold 5 GB checkpoint read), bf16 10 s, peak GPU 7.0 / 8.8 GB.
  MeshFlow fp32 on the sphere: 544 V, 1,101 F, radius 1.005 ± 0.003, sampling 9.7 s + extraction 2.1 s.
Notes / what I saw:
  - Grid = CentOS 7, glibc 2.17: torch 2.6.0+cu124 (newest pip wheel that installs), Open3D 0.20.0 from conda-forge
    (no pip wheel), everything else `--only-binary :all:`.
  - torch imported before open3d -> segfault at process exit (libstdc++ thread-local destructor fallback on glibc
    2.17). Fixed by importing open3d first in `photo2mesh/__init__.py`; regression test added.
  - VS Code node mdt25 has 1 CPU / 5 GB: conda's solver was OOM-killed there; env builds run as CPU jobs.
  - Report: docs/results/2026-12-06_grid_setup.md (includes the list of files to copy from the Mac).
Next: Fahad copies set B scenes + Mac reference outputs; then step 4 (set B, 8 views and 12 views over three rings).

### 2026-12-01  Prof. Zhong's questions of 20 Nov (set B, no new VGGT / MeshFlow runs)
Goal: renders of the clean-GT-points meshes and why ~265 vertices score Chamfer 2.93; how the regions were labelled;
  exact 4K pick and FPS; whether outliers are unsigned; what Triangle Splatting needs.
Command: `python scripts/zhong_answers.py render|chamfer|outliers` (outliers with `--example thingi_105924`).
Result: Chamfer is on 5k surface samples (protocol.py:64), stored values reproduce < 0.001. Clean-GT-points meshes:
  Chamfer 2.93 vs a 5k sampling floor of 2.37; exact surface distance 0.65 each way; on vertices only 8.00. TSDF-input
  mesh: 6.20, GT -> mesh 3.30 (p95 12.9): holes, not too few vertices. Outliers are unsigned; 21% of set B outliers
  > 0.02 lie inside the GT (0-50% per shape; thingi_105924: fused top/bottom faces 0.02-0.05 inside). Triangle
  Splatting: CUDA 12.6 + NVIDIA only, COLMAP or Blender transforms input; only create_off.py runs on the Mac.
Report: docs/results/2026-12-01_zhong_answers.md (3 figures).
Next: Triangle Splatting on the lab GPU from our cameras (Blender format) once it is available.

### 2026-11-18  Prof. Zhong's follow-ups of 17 Nov (five items; set A 7 + set B 12, no tuning)
Goal: answer the 17 Nov email: point map vs TSDF; Gaussian thresholds by GT region; points per Gaussian; MeshFlow
  paper vs release; evaluation consistency.
Input: set A + set B, 8 default views. VGGT rerun on all 19 (scripts/pm_run.sh, under scripts/mem_guard.py, raw kept
  then deleted): 19/19 ok, worst pressure yellow once, no abort; cameras and sim3 identical to <s>_dense on 19/19.
Config: default. Scored at exactly 1M points, seed 0 (with replacement for the unfused clouds, 0.42M-1.07M pixels).
Result:
  1. Set B, (a) point head / (b) unprojected depth (known focal) / (c) TSDF: Chamfer 8.12 / 6.07 / 5.58; outliers
     > 0.02 56.3 / 31.2 / 23.9%; recall all @0.02 0.430 / 0.740 / 0.682; NC 0.832 / 0.826 / 0.809; offset +0.018 /
     +0.011 / +0.007. Fusion: Chamfer 12/12 better, outliers 12/12 better, recall 0/12.
  2. Gap points' precision by region (12 opacity x size settings): thin 2-5%, boundary 15-25%, rest 19-32%,
     unobserved 29-41%. 83% of the unobserved region is TSDF gap. Size <= 0.01: precision +5, fill 46 -> 17%. Current
     o 0.5 / a 0.05 has the best Chamfer (5.32). o 0.5 / a 0.05 reproduces the dense gap fill exactly (64,779 points
     on thingi_94668).
  3. Mean points per Gaussian = n / N = 1M / ~12k (mean over shapes 83). Equal totals: opacity / fixed k / area / disk
     Chamfer 5.80 / 5.73 / 5.73 / 5.83; precision 64.0 / 65.5 / 58.4 / 64.3%; NN CV 0.68 / 0.67 / 0.56 / 0.79; gap filled
     45.7 / 45.4 / 50.6 / 41.0% (set B, k = 83). Outlier rate: 28% (largest axis 0.5-1%) -> 71% (3-5%); 40% (0 views
     see the centre) -> 0.6% (8 views). 87% of gap points come from centres no view sees.
  4. docs/meshflow_public_vs_paper.md.
  5. docs/eval_protocol.md section 6 (scripts/eval_audit.py): 297 point scores consistent, six labelled exceptions;
     the 19 Nov views report header wording fixed (the TSDF clouds have 1M points for any view count).
Notes / what I saw: fusion trades coverage for consistency; no Gaussian threshold rescues the gap points, which are
  guesses in unseen surface; the allocation rule matters little (fixed k marginally best).
Report: docs/results/2026-11-19_zhong_followups.md (+ figures 2026-11-19_regions.png, 2026-11-19_outliers_vs_gaussian.png).
Next: Friday meeting.

### 2026-11-19  12 views over three rings; GT-free joint fit of depth scale and focal (set B)
Goal: cover top and bottom with one rig; test whether a joint depth + focal fit removes VGGT's bias without GT.
Input: set B (12); data/scenes_low rig (20 / 50 / -10 deg rings). 12-view ids 0,2,4,6,9,11,13,15,17,19,21,23.
  VGGT under scripts/mem_guard.py: 12 twelve-view runs (one red abort on thingi_94668 after swap reached ~6 GB, rerun
  alone ok; lowest free 10%) + 12 default reruns with raw.npz (deleted after fitting).
Config: scripts/views_focal_run.sh; scripts/depth_scale.py --joint (k and phi, eps 0.005, tuned on pencilpot);
  tsdf_points.py --depth-scale --focal-scale; reference intrinsics=predicted.
Result: 12 views / 3 rings: Chamfer 5.29 (default 5.58, 16 views 5.88), recall all @0.02 0.797, F1@0.01 0.570,
  outliers > 0.02 17.4%, gap filled 40%. Joint fit: Chamfer 7.91, outliers > 0.02 52.6%; phi = VGGT's own focal.
Notes: placement beats view count; the focal cannot be fitted from VGGT's own outputs. Report:
  docs/results/2026-11-19_views_focal.md.

### 2026-11-18  Depth scale correction (GT-free) and low views (set B); supplementary Section A
Goal: remove VGGT's outward depth bias without GT; test whether low views fill the unseen gaps.
Input: set B (12), 8 views; pencilpot for tuning only. VGGT reruns under scripts/mem_guard.py (36 runs: 12 default with
  raw.npz kept until fitted, 24 low-view; worst pressure yellow, lowest free 19%, no abort). raw.npz deleted.
Config: scripts/depth_scale.py (global k, eps 0.005 chosen on pencilpot; per-view k also), tsdf_points.py --depth-scale;
  scripts/low_views_run.sh (-10 deg ring rendered into data/scenes_low; low A = 20 + -10 deg, low B = 50 + 20 + -10 deg).
Result: depth scale, set B: k 0.995-1.037; Chamfer 5.58 -> 5.80 (global) / 5.91 (per view), F1@0.01 0.469 -> 0.500,
  outliers > 0.01 49.8 -> 45.6%, > 0.02 23.9 -> 24.8%, offset +0.0065 -> -0.0022; ICP with scale bound 4.68 / 7.0%.
  Low views: GT gap filled 36% (A) / 27% (B) vs 22% for 16 views; recall all @0.02 0.682 -> 0.712 / 0.725; Chamfer
  5.83 / 5.64.
Notes: depth fit overcorrects and breaks thin parts in the TSDF (thingi_77949); not adopted. Low views help undersides
  but cost the top with only 8 views. One report run scored thingi_1146183's low-view clouds while VGGT ran (CPU only,
  no memory issue). methods.md section 8 now quotes supplementary Section A; paper model != released checkpoint.
  Report: docs/results/2026-11-18_depth_scale.md.

### 2026-11-17  Friday follow-ups: ICP alignment check, confidence ablation (set B)
Goal: split TSDF outliers into alignment vs depth error; test whether lower VGGT confidence thresholds fill the gaps.
Input: set B (12), 8 views; VGGT rerun per shape under scripts/mem_guard.py (raw.npz deleted after scoring; one abort
  on the first try because I started headless Chrome at the same time, rerun alone: 12/12 ok, never red).
Config: ICP: scripts/icp_check.py (trimmed ICP vs GT, rigid and with scale; diagnostic only). Ablation:
  scripts/conf_ablation.sh, points.conf_percentile 50 / 30 / 10 and 10 with fg_erode 0; 1M points each.
Result: ICP rigid: outliers > 0.02 23.9% -> 17.3%, with scale -> 7.0% (scale 0.970, < 1 on 12/12); camera RMS 0.7% of
  the orbit radius. Fused VGGT pixels sit outside the GT (median +0.012, 80% outside); TSDF cloud +0.0065.
  conf 30 = conf 10 = conf 50 on 11/12 shapes (50th percentile over all pixels is the background value 1.0); set B
  Chamfer 5.58 / 5.57 / 5.57; no erosion 5.78. GT gap filled: conf 10 2%, all foreground 4%, gap fill 46%.
Notes: outliers come from a VGGT depth bias (~1% too short), not alignment; gaps are occluded surface (99.4% of gap
  points behind fused depth in some view), so no pixel filter reaches them. Corrected the 18 Nov outlier report and
  methods.md. docs/methods.pdf exported. Report: docs/results/2026-11-17_conf_ablation.md.

### 2026-11-15  dense_default + views_8_12_16 + gapfill figure  (block of 15 Nov)
Goal: (1) dense output (1M) as the default, gap fill at the same density; (2) 12 and 16 VGGT views on the laptop;
  (3) MeshFlow vertex control; (4) pictures; (5) docs/results/2026-11-15_dense.md.
Command: make_dense_queue.py (200 jobs, 23:20 to 23:28, all ok); views pilot via scripts/views_run.sh (memory guard)
  on pencilpot + thingi_103356/77949/593381, then make_views_queue.py (32 jobs, 23:39 to 00:04, all ok);
  fig_gapfill.py. Report: docs/results/2026-11-15_dense.md (scripts/dense_report.py).
Config: points.tsdf.n_points 1,000,000 (new default); resample_tsdf.py resamples tex_v3's fused surface (identical
  metrics to a fresh run); gap fill 3-10% with 1M kernel samples; views: 12 = 0,1,2,4,5,6,9,10,11,13,14,15, 16 = all,
  518 px (img_size option added, not needed); mem_guard.py kills a run at critical pressure or < 5% free.
Result (set B points): dense TSDF 5.59 / F1@0.01 0.469 / F1@0.02 0.708 / R_all@0.02 0.682 / cov 77%; dense gap fill
  5.31 / 0.466 / 0.732 / 0.827 / 85%. Views 8/12/16: CD 5.59/5.63/5.85, F1@0.01 0.469/0.509/0.552, F1@0.02
  0.708/0.747/0.757, NC 0.809/0.826/0.832. Memory: worst yellow, lowest free 13%, swap up to 6 GB, no abort.
  MeshFlow num_verts: not supported by the checkpoint (no cond_proj weights).
Takeaway: the dense gap-filled cloud is the best output; more views help F1/NC/recall but add floaters (Chamfer);
  vertex control is not available in the public MeshFlow.
Next: pilot TSDF min_views 2 for 12/16 views on pencilpot; gap fill on 16-view clouds; dataset access.

### 2026-11-14  gap_fill  (TSDF points + Gaussian-kernel points only where the TSDF surface is missing)
Goal: Next-up item 1: add kernel points only in the TSDF's gaps, instead of the raw union that hurt MeshFlow.
Command: `python scripts/make_fill_queue.py` then scripts/overnight.sh with QUEUE_DIR=outputs/fill_queue
  (22:42 to 23:03, 139/139 ok, 19 MeshFlow). Report: docs/results/2026-11-14_gap_fill.md (scripts/fill_report.py).
Input: dev + set A + set B, existing aligned `_tex_v3` (200k) and `_gsk` (200k kernel samples); no new VGGT or 3DGS.
Config: keep kernel samples whose distance to the nearest TSDF point is in (lo, hi] x the TSDF cloud's extent
  (src/photo2mesh/points/fill.py, no GT). `_tfill` 3-10% (primary), `_tfill2` 2-5%; chosen on pencilpot only
  (pilot grid: also 2-4%, 5-10%, and a neighbour-count filter, which made pencilpot worse).
Pre-check (GT, analysis only): only 15-40% of kernel points in TSDF gaps (> 3%) lie within 2% of the GT; opacity,
  size and flatness of the source Gaussian do not separate them (AUC 0.4-0.6).
Result (points vs GT, set B): TSDF 5.61 / F1@0.01 0.469 / F1@0.02 0.708 / NC 0.809 / cov 76% / R_all@0.02 0.677;
  fill 3-10%: 5.34 / 0.465 / 0.732 / 0.808 / 82% / 0.794 (+20k points); fill 2-5%: 5.36 / 0.467 / 0.731 / 0.803 /
  83% / 0.817 (+55k). Set A fill 3-10%: Chamfer 5.42 vs 5.58. MeshFlow on fill 3-10% (set B): 6.70 vs 6.24, NC 0.773.
Takeaway: the gap-filled cloud is the best point cloud so far (Chamfer, F1@0.02, coverage, recall; F1@0.01 -0.004),
  but a worse MeshFlow input. The best cloud and the best MeshFlow input are now different clouds.
Next: decide with Prof. Zhong whether the points default becomes TSDF + gap fill; dataset access; 16 views.

### 2026-11-13  fps_input  (MeshFlow on exactly 4,096 farthest-point-sampled points vs its own random pick)
Goal: MeshFlow keeps a random 4,096 of our 200k points (network input fixed at 4,096). Hand it exactly 4,096
  FPS points so it keeps all of them; also from the TSDF + Gaussian-kernel union.
Command: `python scripts/make_fps_queue.py` then scripts/overnight.sh with QUEUE_DIR=outputs/fps_queue
  (00:01 to 01:55, 242/242 ok, 102 MeshFlow runs). Report: docs/results/2026-11-13_fps_input.md (scripts/fps_report.py).
Input: dev + set A (seeds 42, 7, 123) + set B (seed 42); existing aligned clouds `_tex_v3` (200k) and `_gsk` (200k).
Config: `_fps` FPS 4,096 of TSDF; `_uni` TSDF + kernels (400k), MeshFlow's random pick; `_fpsu` FPS 4,096 of the
  union. Baseline: the existing `_tex_v3` meshes. Plus scripts/meshflow_input_stats.py (what MeshFlow sees at 32^3).
Result: set A 3-seed mean Chamfer / F1@0.02 / #V: random 5.83 / 0.709 / 740; FPS 5.88 / 0.701 / 3,786;
  union random 8.00 / 0.534 / 1,770; union FPS 6.31 / 0.611 / 3,816. Set B seed 42: random 6.24 / 0.598 / 933;
  FPS 6.31 / 0.602 / 3,862 (NC 0.830 vs 0.819); union random 7.17; union FPS 6.49 / 0.572 / 3,707.
Notes / what I saw:
  - FPS covers more 32^3 cells (set B 1,425 -> 1,692; GT cells hit 0.57 -> 0.64) with the same off-surface share.
  - MeshFlow keeps nearly every token on FPS input (3,862 ± 107 vertices): evenly spread points are probably out of
    its training distribution (its inference code only conditions on random surface samples).
  - FPS on the union covers 79% of GT cells but keeps ~48% off-surface points (the kernels' stray samples).
Takeaway: FPS does not make the meshes more accurate and quadruples the vertex count; keep MeshFlow's random pick.
  The union hurts MeshFlow either way until the kernels are cleaned.
Next: TSDF + kernels only where the TSDF surface is missing (points side); dataset access.

### 2026-11-12  points_v1  (points first: TSDF density sweep, Gaussian kernel sampling; protocol v1 on the clouds)
Goal: Prof. Zhong's new direction (9 Nov): the point cloud is the main output. Score every points stage directly
  against the GT, sweep the TSDF density, and sample points from the Gaussian kernels (not just centres).
Command: `python scripts/make_points_queue.py` then scripts/overnight.sh with QUEUE_DIR=outputs/points_queue
  (21:20 to 23:12, 866 jobs, 864 ok). Report: docs/results/2026-11-12_points.md (scripts/points_report.py).
Input: dev pencilpot + set A (7) + set B (12), 8 VGGT views, known focal. One new VGGT pass per shape (`_tdraw`,
  raw depth kept until its TSDF cells were done, then deleted).
Config: TSDF voxel 0.005 / 0.0025 / 0.00125 x object size, truncation 6 voxels, 200k or 1M points
  (`scripts/tsdf_points.py`); Gaussian kernels (`scripts/gaussian_kernel_points.py`): 200k samples from the
  trained 3DGS (same Gaussians as `_gs`), Gaussian picked by opacity (`_gsk`) or opacity x area (`_gska`), 2 sigma
  truncation, normal = source centre's PCA normal. Scoring: new F1@0.005 and all-points recall (density-sensitive).
Result (points vs GT, set B mean ± std):
  TSDF v3 (0.005, 200k): CD 5.61 ± 1.79, HD 21.7, F1@0.01 0.469, F1@0.02 0.708, NC 0.809, coverage 76%.
  filtered (v2): CD 8.37, F1@0.01 0.379, NC 0.810, coverage 43%. Centres: CD 5.74, F1@0.01 0.256, NC 0.769, 11.5k pts.
  kernels: CD 5.80, F1@0.01 0.393 (vs centres +0.137, 12/12), NC 0.761, coverage 80% (opacity x area 83%).
  Sweep: 0.0025 F1@0.01 0.480, NC 0.754, 5.7 s, 4.4 GB; 0.00125 F1@0.01 0.447, NC 0.708, 27 s, 12.7-14.1 GB.
  1M vs 200k at 0.005: protocol metrics equal, all-points recall @0.01 0.473 -> 0.485, +0.3 s.
  MeshFlow (secondary, set B CD): 6.24 (v3) / 6.16 (0.0025) / 6.72 (0.00125) / 6.66 (kernels).
Notes / what I saw:
  - VGGT is 19-20 s per object; fusion at 0.005 is 1 s. Peak 14.1 GB at voxel 0.00125 / 1M: run one at a time only.
  - 18 of 19 sweep clouds byte-identical to tex_v3. wheel_76903: same xyz and normals, one colour 1/255 off, from
    the faster small-piece removal (old function reproduces tex_v3 exactly; checked with a VGGT rerun).
  - A macOS update snapshot took disk space (21 -> 12 GB free, back to 19 GB); runner min disk is now an env var.
Takeaway: the depth maps, not the fusion grid or the point count, limit the cloud. TSDF at 0.005 stays the
  default; 1M points is a cheap dense option; Gaussian kernels beat centres everywhere and beat TSDF on thin shapes.
Next: TSDF + kernel union; dataset access; 16 views on the lab GPU.

### 2026-11-09  v3_headline + gaussians_v1  (points stage v3 = TSDF default; Gaussian centres; protocol v1)
Goal: (1) make TSDF fusion the default points stage (Fahad's decision) and rerun the headline, keeping the v2 filtered
  points as the comparison row; (2) decision 5: Gaussian centres vs TSDF points vs filtered points as MeshFlow input.
Command: `python scripts/make_v3_queue.py headline` (00:26 to 01:16, 135/135 ok) and `... gaussians` (01:21 to 01:45,
  114/114 ok), both with scripts/overnight.sh. Report: docs/results/2026-11-09_v3_gaussians.md (scripts/v3_report.py).
Input: dev pencilpot + set A (MeshFlow seeds 42/7/123) + set B (seed 42); Gaussians on set A and set B (seed 42).
Config: points.fusion: tsdf (voxel 0.5% of size, truncation 6 voxels, min 1 view, no multi-view filter). Gaussians:
  scripts/gaussian_points.py: VGGT cameras (known focal) + 100k points of the v3 cloud -> binary COLMAP -> msplat
  1.1.4 (Metal), 7,000 iterations, white background, keep_crs -> centres with opacity >= 0.5 and largest axis <= 5% of
  the object. Init size chosen on pencilpot by mesh F1 (20k init: CD 7.89 / F1 0.40; 100k: 6.91 / 0.60).
Result (mean ± std over shapes):
  v3 headline set B: CD 6.24 ± 1.87, HD 22.7, NC 0.819, F1@0.01 0.335, F1@0.02 0.598, #V 933, size 1.09 (12/12 better
    than v2: 9.58 / 0.436 / 1,440); set A: CD 5.98, F1@0.02 0.688; set A 3-seed mean CD 5.83 (v2 10.23). Dev pencilpot 7.12.
  Gaussian centres set B: CD 6.44 ± 1.73, NC 0.736, F1@0.02 0.581, #V 2,920, size 1.16 (vs TSDF: CD better on 4/12,
    F1 on 6/12); set A: CD 6.34, NC 0.706, F1@0.02 0.586, #V 3,116 (vs TSDF better on 1/7). Points: ~12k centres,
    σ 1.7-1.9% of L, bias -0.4 to -0.6% (inside the surface). msplat: 10 ± 1 s per object, 26k Gaussians, peak 0.6 GB.
Notes / what I saw:
  - Every v3 cloud was byte-identical to the 7 Nov TSDF run (cmp per shape): the default is reproducible.
  - msplat densifies little on 8 views at 518 px (20k init -> 16k Gaussians); training is not bit-reproducible
    (16.0k vs 16.2k Gaussians with the same settings).
  - Gaussian centres keep coverage like TSDF, but are noisier and offset inwards; per the robustness run, noise is
    what drives MeshFlow's vertex count and size, which matches the 3x vertices.
Takeaway: TSDF stays the default (set B Chamfer 6.24, F1@0.02 0.60); Gaussian centres match it on Chamfer but give
  worse normals and 3x the vertices. Both beat the old filtered points by about a third in Chamfer.
Next: unseen surface (views from below vs mesher completion), 16 views on the lab GPU.

### 2026-11-07  robustness_v1  (Experiments A and B; 600 jobs, 136 MeshFlow runs; protocol v1, seed 42)
Goal: (A) which corruption explains the points-to-mesh gap: MeshFlow on clean GT samples corrupted on purpose, plus
  the same statistics on the real clouds; (B) better points without a GPU: TSDF fusion of the 8 VGGT depth maps, and
  the VGGT point head vs depth unprojection.
Command: `python scripts/make_robustness_queue.py`, then `QUEUE_DIR=outputs/robustness_queue ... scripts/overnight.sh`
  (12:23 to 15:02, 600/600 ok). Report: docs/results/2026-11-08_robustness.md (regenerated by scripts/robustness_report.py).
Input: A on set A (7 shapes); B on set A and set B (12, clean test set); pencilpot = dev (tuned TSDF; not in means).
Config: corruptions (scripts/corrupt_points.py) of the 200k clean samples: noise 0.25/0.5/1/2% of L, outliers
  1/5/10% uniform in the bbox, missing 10/25/50% in 4 patches, rig visibility (8 views), VGGT coverage mask, mask +
  VGGT noise/bias. Statistics (eval/robustness.py): noise = 1.4826 MAD of signed offsets, bias = median offset,
  outliers = >5% of L off, coverage = GT surface within 1% of the cloud's footprint. TSDF (scripts/tsdf_points.py):
  every eroded pixel, no multi-view filter, Open3D VoxelBlockGrid, voxel 0.5% of size, truncation 6 voxels, min 1 view.
Result (mean ± std over shapes):
  A, MeshFlow on corrupted clean points (set A; clean CD 2.74, F1@0.02 0.979, #V 256): noise 1% CD 3.25 / F1 0.913 /
    #V 1,247 / size 1.05; noise 2% CD 3.84 / #V 1,718 / size 1.09; outliers 10% (4.4% measured) CD 7.08 / F1 0.605;
    missing 10/25/50% CD 3.11 / 4.41 / 7.26, F1 0.948 / 0.865 / 0.699, #V ~300-390.
  Real filtered clouds: noise 1.0% of L, bias +0.3-0.6%, outliers 0.3-0.6%, coverage 40% (A) / 43% (B); the 8 cameras see 75%.
  Decomposition (set A, CD): clean 2.74, rig-visible 4.59 (+24% of gap), VGGT coverage 8.21 (+48%), + VGGT noise/bias
    8.55 (+4%), real 10.32 (+23%). Spearman over 19 real clouds: missing surface vs CD +0.78 (p<0.001), noise +0.25.
  B, TSDF vs filtered: set B CD 9.58 -> 6.24 ± 1.87, F1@0.02 0.436 -> 0.598, NC 0.806 -> 0.819, #V 1,440 -> 933
    (12/12 better on CD and F1); set A CD 10.32 -> 5.98, F1 0.473 -> 0.688 (7/7 CD). Relaxed control (no multi-view
    filter, no fusion): set A CD 12.03 ± 11.33, set B 9.98, size 1.15-1.22: unstable.
  B, point head vs depth (VGGT focal, set A): mesh CD 11.91 vs 11.77, F1 0.391 vs 0.406.
  Dev pencilpot: TSDF CD 7.05 vs filtered 10.25.
Notes / what I saw:
  - Open3D 0.20 on Apple silicon: the legacy ScalableTSDFVolume integrates nothing; the tensor VoxelBlockGrid works
    (its default weight threshold 3 hides surfaces seen by < 4 views). Its output order changes every run, so the mesh
    is put in canonical order before sampling (reruns byte-identical). macOS wheel needs `brew install libusb`.
  - VGGT on MPS is deterministic: reruns byte-identical to last night's clouds on all 19 shapes.
  - Two zsh word-splitting slips during dev (`set -- $c`) wrote clean copies into folders with spaces; caught by the
    statistics, deleted, redone in bash. Use bash for loops.
Takeaway: missing surface, not noise, explains most of the gap; my multi-view filter caused half of it. TSDF fusion on
  the CPU restores the surface and cuts set B Chamfer by a third (9.58 -> 6.24) on every shape.
Next: TSDF as default (after OK), Gaussian centres with msplat, unseen-surface question for Prof. Zhong.

### 2026-11-07  overnight_v2  (215 jobs, steps 1-5; protocol v1; pencilpot = dev shape, excluded from means)
Goal: full pipeline on all shapes with the v2 defaults: results with spread, clean-input upper bound, seed variance,
  grey vs textured, and a clean test set of 12 new shapes.
Command: `python scripts/make_overnight_queue.py` then `nohup caffeinate -is scripts/overnight.sh` (01:27 to 02:53, 86 min,
  215/215 jobs ok, no memory waits; free memory stayed 76-85%).
Input: set A = 7 original shapes (not used for tuning), set B = 12 new Thingi10K shapes (configs/step5_shapes.txt, picked
  automatically: clean, 1k-20k faces, not flat), dev = pencilpot (used to tune the filters). Textured, 8 views.
Config: points default v2 (known focal, multi-view >= 2 within 1%, 2 px erosion, 200k cap); MeshFlow hybrid, 28 steps,
  guidance 1.0, seed 42 (+ 7 and 123 on set A). Full tables: docs/results/2026-11-07_overnight.md.
Result (mean ± std over shapes; CD/HD x100 MeshFlow definition, F1 in the [-0.5, 0.5] frame):
  pipeline mesh  set B: CD 9.58 ± 2.98, HD 29.1, NC 0.806, F1@0.01 0.235, F1@0.02 0.436 ± 0.141, #V 1,440, size 1.06
  pipeline mesh  set A: CD 10.32 ± 3.73, HD 28.0, NC 0.769, F1@0.01 0.298, F1@0.02 0.473 ± 0.181, #V 1,682, size 1.05
  VGGT focal     set A: CD 11.77, NC 0.774, F1@0.02 0.406, #V 739, size 1.10 (known focal is better on 6 of 7 shapes)
  points stage   set B: CD 8.37, NC 0.810, F1@0.02 0.560 | set A: CD 9.32, NC 0.800, F1@0.02 0.559
  upper bound (MeshFlow on clean GT samples) set B: CD 2.93, NC 0.941, F1@0.02 0.979, #V 265 | set A: CD 2.74, F1@0.02 0.979, #V 256
  CD floor (perfect mesh): set B 2.37, set A 2.26. Dev pencilpot (not in means): CD 10.25, F1@0.02 0.305, #V 918.
  seed spread (set A): std across seeds vs across shapes: CD 0.30 vs 3.53, F1@0.02 0.022 vs 0.176, #V 553 vs 1,061.
  grey vs textured (shackbot, presents, wheel): textured better by +0.50 points F1@0.02 and +0.38 mesh F1@0.02.
  Time per mesh 51 s, VGGT (8 views) ~25 s.
Notes / what I saw:
  - The test set (B) is no worse than set A: tuning the filters on pencilpot did not overfit.
  - MeshFlow on clean input is near the sampling floor (CD 2.9 vs 2.4). The pipeline sits at ~10: the VGGT points are the
    bottleneck. Noisy input also gives 5-6x more vertices (ratio of means 6.6x set A, 5.4x set B) and lower triangle
    quality (G 0.49 vs 0.54-0.57).
  - VGGT's focal was short on 18 of 19 shapes (mean ratio 0.93; set B 12 of 12).
  - Grey renders: VGGT camera poses failed on presents and wheel (camera fit error 2.4 on a rig of radius 3, vs 0.013-0.020
    textured). Symmetric shapes look the same from different sides; texture breaks the symmetry. Shackbot grey was worse
    but did not fail (0.061 vs 0.032). Dev pencilpot (asymmetric): grey better on F1, slightly worse on CD.
  - Meshes are 5-6% too large on both sets; MeshFlow alone adds 1-2% (clean input), so most of it comes from the cloud.
  - Housekeeping found on the way: re-rendering grey overwrote the scene's gt_transform.json "texture" field. Fixed:
    texture and seed now live in <images folder>/render.json; gt_transform.json keeps geometry and cameras only.
Takeaway: the pipeline works and generalises to new shapes (set B CD 9.6, NC 0.81, F1@0.02 0.44, ~1,440 verts); the
  remaining gap to the clean-input upper bound (CD 2.9, F1@0.02 0.98) is almost all in the VGGT points.
Next: points-stage quality (depth noise, size bias); 16 views on the lab GPU; Gaussian centres vs interpolated points.

### 2026-11-07  pencilpot_299291_tex_v2  (Part A: 8 views + floater fixes; protocol v1)
Goal: 8-view VGGT (Mac memory rule) with an edge-pixel fix, confirmed on pencilpot against the old 16-view run.
Command: `python scripts/run_points.py --images data/scenes/pencilpot_299291/images_tex --run pencilpot_299291_tex_v2 --keep-raw`,
  variants with `--reuse-raw --raw-from pencilpot_299291_tex_v2 --set ...`, then `scripts/align.py` (cameras only) and
  `scripts/mesh_eval.py --seed {42,7,123}` (MeshFlow hybrid: DiT on MPS, extraction on CPU).
Input: views 0,2,4,6 (20 deg ring) + 9,11,13,15 (50 deg ring), textured. VGGT: 28 s, peak 15.2 GB (16 views: ~19 GB).
Findings on the way:
  1. VGGT underestimates the focal length on these renders: 0.924x (8 views textured), 0.938x (16 textured), 1.014x (grey),
     0.972x (wheel). A short focal spreads unprojected points sideways; this was the ~6% "scale" ICP used to absorb, and
     with camera-only alignment (protocol v1) it ruins the cloud: 83% of points > 0.03 from GT. With the known render focal
     (as EXIF would give), 44%. It also explains the earlier grey-vs-textured result (grey had the right focal).
  2. The depth-discontinuity (edge pixel) filter alone barely helps (floaters 13.6% -> 13.2%, diagnostic ICP view):
     most floaters are not silhouette flying pixels.
  3. Multi-view consistency (keep a pixel only if >= 2 other views see the same depth within 1%) removes the halo:
     cloud max radius 1.45 -> 1.02-1.05 (GT 1.00). Plus 2 px foreground erosion (the silhouette rim).
  Filter thresholds were chosen on this shape only, using the GT for diagnosis; the same settings are used everywhere.
Result (MeshFlow, protocol v1, mean of seeds 42/7/123; size = mesh max extent / GT):
  | input | CD | HD | NC | F1@0.01 | F1@0.02 | #V (range) | size |
  | old: 16 views, VGGT focal, no filter      | 10.64 | 37.3 | 0.791 | 0.147 | 0.318 | 2691-3815 | 1.35 |
  | 8 v, VGGT focal, no filter (seed 42 only) | 19.22 | 48.3 | 0.664 | 0.096 | 0.203 | 3905      | 1.34 |
  | 8 v, known focal                          |  9.49 | 30.4 | 0.797 | 0.170 | 0.336 | 1782-3494 | 1.22 |
  | 8 v, known focal + mv>=2 + erode 2 (NEW DEFAULT) | 10.02 | 31.0 | 0.786 | 0.148 | 0.339 | 918-2429 | 1.06 |
  | 8 v, VGGT focal + mv>=2 + erode 2 (seed 42 only) | 12.50 | 32.7 | 0.792 | 0.047 | 0.157 | 2369 | 1.10 |
  | 8 v, known focal + mv>=1 + erode 2        |  9.91 | 30.2 | 0.833 | 0.129 | 0.294 | 1386-3960 | 1.07 |
  CD floor (perfect mesh) for pencilpot: 2.79. Seed spread of the old run: CD 8.4-13.3.
  Hybrid timing: 50.5-51.6 s per mesh (sampling + extraction) vs ~83 s all-MPS and ~92 s all-CPU; CPU extraction from the
  same latents gives an identical mesh (vertices within 8e-7). Peak RSS 9-11 GB.
Takeaway: the 8-view default beats the old 16-view run on CD (10.0 vs 10.6), HD (31 vs 37) and size (1.06 vs 1.35), ties
  on F1 and NC; differences in CD are within seed spread. The big lever is the focal length, then multi-view consistency.
  All meshes are still far from the GT-input upper bound (CD ~3 on clean input): VGGT depth quality is the bottleneck.
Next: overnight queue on all 8 shapes with this default (and the VGGT-focal variant for honesty).

### 2026-11-07  points_table_v1  (VGGT points vs GT, all scenes; grey vs textured)
Goal: stage-1 numbers for every scene, and Fahad's grey vs textured evidence on pencilpot.
Command: `python scripts/points_table.py --runs pencilpot_299291_grey_v1 --suffix tex_v1` (aligns each run, then scores)
Input: VGGT v1 runs (16 views), capped at 200k points. Config: default.yaml; camera Umeyama + sim3 ICP; n=100k, tau=0.01.
Result:
Points stage vs GT (n=100000, tau=0.01, GT in unit sphere)

| run | #points | chamfer | normal_cons | normal_outward | precision | recall | f1 | f1_ceiling | camera_rms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pencilpot_299291_grey_v1 | 200,000 | 5.21e-03 | 0.846 | 0.894 | 0.667 | 0.544 | 0.600 | 0.928 | 0.019 |
| cryptex_105686_tex_v1 | 200,000 | 1.93e-03 | 0.747 | 0.831 | 0.539 | 0.579 | 0.558 | 0.966 | 0.019 |
| cylinder_472094_tex_v1 | 200,000 | 1.16e-02 | 0.803 | 0.837 | 0.510 | 0.724 | 0.599 | 1.000 | 0.025 |
| monsterring_1356640_tex_v1 | 200,000 | 2.34e-02 | 0.785 | 0.934 | 0.785 | 0.633 | 0.701 | 0.958 | 0.014 |
| nsphere_186199_tex_v1 | 200,000 | 1.27e-02 | 0.757 | 0.851 | 0.545 | 0.507 | 0.525 | 0.993 | 0.033 |
| pencilpot_299291_tex_v1 | 200,000 | 7.68e-03 | 0.837 | 0.879 | 0.617 | 0.528 | 0.569 | 0.928 | 0.015 |
| presents_98021_tex_v1 | 200,000 | 6.24e-03 | 0.800 | 0.862 | 0.704 | 0.647 | 0.674 | 0.956 | 0.016 |
| shackbot_94155_tex_v1 | 200,000 | 2.08e-02 | 0.768 | 0.878 | 0.555 | 0.534 | 0.544 | 0.974 | 0.027 |
| wheel_76903_tex_v1 | 200,000 | 1.00e-02 | 0.791 | 0.931 | 0.875 | 0.651 | 0.747 | 0.958 | 0.011 |

Notes / what I saw:
  - Grey vs textured (pencilpot): textured is NOT better. chamfer 0.0077 vs 0.0052 grey, F1 0.569 vs 0.600, NC 0.837 vs 0.846.
    One shape and one run each, so this is weak evidence. Possible reasons: shading already gives VGGT enough features on
    this shape, or the smooth sine pattern adds little. Worth a second shape before drawing a conclusion.
  - F1 is 0.53-0.75 against a ceiling of 0.93-1.00. Recall (0.51-0.72) is limited by unseen surfaces; precision by floaters.
  - Chamfer varies 12x across shapes (0.002-0.023) and is dominated by floaters (squared distances); not a fair shape-to-shape
    comparison until the floater fix.
  - Normals point outward 83-93% of the time; wrong ones are mostly noisy points (see vggt_v1 entry).
Takeaway: stage 1 works on every shape, but floaters dominate the error; the depth-edge filter is the next lever.
Next: floater fix (waiting on the view-count answer), then rerun this table.

### 2026-11-07  pencilpot_299291_tex_v1 / ablation  (what limits MeshFlow: input or mesher?)
Goal: find the cause of the spikes, split and shrink in the first MeshFlow mesh.
Command: `python scripts/bench_meshflow.py --points <input>.ply --device mps --out outputs/pencilpot_299291_tex_v1/ablation/<name>`
Input (all in the GT frame, MeshFlow resamples 4096 points from each):
  (a) VGGT points as is (200k cap); (b) DIAGNOSTIC ONLY, not a result: the same with floaters removed using the GT (points > 0.03 from the
  GT surface dropped, 6.3% of points); (c) 200k clean GT surface samples (upper bound for the mesher).
Config: real checkpoint, fp32, MPS, 28 steps, seed 42, guidance 1.0. Scored after rigid ICP (no scale), n=100k, tau=0.01.
Result:
  (a) VGGT as is:         chamfer=0.0334  nc=0.731  f1=0.088  verts=3770 faces=11763  size vs GT 0.86  spikes
  (b) DIAGNOSTIC ONLY (GT-cleaned): chamfer=0.0115  nc=0.884  f1=0.369  verts=1442 faces=7449   size vs GT 0.98  no spikes; split at mouth, ragged holes
  (c) GT samples:         chamfer=0.0004  nc=0.955  f1=0.488  verts=361  faces=746    size vs GT 1.02  clean low-poly mesh
  Picture: outputs/pencilpot_299291_tex_v1/ablation/compare_inputs.png
Notes / what I saw:
  - The VGGT cloud has a halo of floaters (max radius 1.47 vs 1.00 for GT; extents 2.2 vs 1.7). MeshFlow fits the whole
    cloud into its unit sphere, so the real surface shrinks (~0.86), and floaters among the 4096 samples become spikes.
  - Local density filters do not remove the halo (statistical k=32 std=0.5 still leaves max radius 1.25, and loses 6.5% of
    the surface). Floaters are dense: most likely flying pixels at depth edges (silhouettes). Fix belongs in the VGGT
    stage: drop pixels at depth discontinuities or erode the foreground mask. That needs a VGGT rerun.
  - With clean input, MeshFlow is good (chamfer 4e-4, NC 0.955), but F1@0.01 is only 0.49: flat facets of a lightweight
    mesh sit > 0.01 from a curved surface. F1 at this tau penalises exactly the lightweight meshes we want (metric question).
Takeaway: the input stage, not MeshFlow, is the bottleneck now. This is evidence for the stage-wise ablation argument.
Next: depth-edge filter in run_points.py + VGGT rerun (view count pending Fahad's answer), then MeshFlow on all scenes.

### 2026-11-07  pencilpot_299291_tex_v1 / meshflow CPU vs MPS  (real checkpoint, timing)
Goal: CPU vs MPS timing of CVPR MeshFlow on the Mac (rerun after the crash, one process per device).
Command: `python scripts/bench_meshflow.py --points outputs/pencilpot_299291_tex_v1/align/points_aligned.ply --device {mps,cpu} --out outputs/pencilpot_299291_tex_v1/mesh_bench`
Input: VGGT textured pencilpot, aligned, capped at 200k points (the crash run used the 2M cloud).
Config: real checkpoint, fp32, 28 steps, seed 42, guidance 1.0.
Result:
  | device | load | sampling (28 steps) | per step | decode+extract | total | peak RSS | verts / faces |
  | MPS    | 9.5 s | 50.7 s | 1.81 s | 32.7 s | ~93 s  | 5.5 GB | 3770 / 11763 |
  | CPU    | 7.4 s | 90.8 s | 3.24 s | 1.6 s  | ~100 s | 10.1 GB | 3558 / 22208 |
  Scores after rigid ICP: MPS chamfer=0.0334 f1=0.088; CPU chamfer=0.0284 f1=0.100; crash-run (2M input) chamfer=0.0308 f1=0.131.
Notes / what I saw: MPS is 1.8x faster for the DiT, but mesh extraction is 20x slower on MPS, so totals are similar.
  Best option on the Mac: DiT on MPS, decode/extract on CPU (~62 s expected; not implemented yet).
  CPU and MPS meshes differ for the same seed (different devices draw different noise), and the mesh changes a lot with the
  4096-point resample of the input (1752 vs 3770 verts). Seed-to-seed variance must be measured before comparing numbers.
  The guidance 2.5 vs 1.0 check is still not done (it was the pass running during the crash).
Next: see the ablation entry above.

### 2026-11-07  pencilpot_299291_tex_v1 / meshflow_mps  (first real MeshFlow mesh)
Goal: first run of CVPR MeshFlow with the real checkpoint on a VGGT point cloud; CPU vs MPS timing.
Command: `python scripts/bench_meshflow.py --points outputs/pencilpot_299291_tex_v1/align/points_aligned.ply --device mps --out outputs/pencilpot_299291_tex_v1/mesh_bench --check-cfg`
Input: VGGT points (textured pencilpot, 16 views, 2.06M points), aligned to the GT frame. MeshFlow resamples 4096 points itself.
Config: ckpt/meshflow/meshflow (real config: DiT width 1536, 16 layers; VAE 1024 wide, 8+8 layers; 4096 latents).
  fp32 (no half precision off CUDA), 28 steps, seed 42, guidance_scale 1.0 (no reference image).
Result: verts=1752 faces=9640, not watertight. vs GT (unit sphere, n=100k, tau=0.01):
  as output: chamfer=0.0395 nc=0.662 f1=0.027 | after rigid ICP (3.4 deg, 0.21 shift): chamfer=0.0308 nc=0.737 f1=0.131.
  time: not recorded (the Mac crashed before the timing JSON was written; see next entry). CPU run never started.
Notes / what I saw: the shape is clearly recognisable (eye holes, ears, mouth, open top), so the pipeline works end to end.
  But: long spike triangles, a horizontal split through the mouth, ~13% smaller than GT, and 9640 faces on 1752 verts
  (5.5 faces per vertex vs ~2 for a clean closed mesh). Picture: outputs/pencilpot_299291_tex_v1/mesh_bench/compare_gt_meshflow_points.png
Next: CPU vs MPS timing again (one process at a time); oracle-input ablation to see whether noisy VGGT points cause the artefacts.

### 2026-11-07  CRASH: kernel panic from memory exhaustion (~00:15)
What happened: the Mac (24 GB) froze and restarted (watchdog timeout, memory and swap exhausted, disk ~96% full).
  Sequence: VGGT batch of 8 scenes x 16 views (each process ~19 GB peak, one at a time), then the pencilpot textured VGGT
  rerun, then MeshFlow (4.5 GB checkpoint) on MPS. The MeshFlow run wrote its mesh at 00:11 and crashed during the second
  pass that --check-cfg adds (guidance 2.5, which doubles the batch). Swap was already ~15 GB used during the VGGT batch.
Lost: MeshFlow timing JSON, the CPU timing run, the guidance 2.5 vs 1.0 check. Nothing in data/ or the repo was lost.
Takeaway: 16-view VGGT plus MeshFlow does not fit this Mac back to back. New "Mac memory rules" in CLAUDE.md:
  one heavy job at a time, VGGT at most 8 views, cap saved points, check memory before each run.

### 2026-11-07  vggt_v1 batch  (8 scenes, 16 views, render v1)
Goal: VGGT points for every test scene with the v1 camera setup; pencilpot both grey and textured.
Command: `scripts/vggt_batch.sh` (one process per scene, sequential) -> outputs/vggt_batch.tsv
Input: data/scenes/<scene>/images_tex (and images_grey for pencilpot), 16 views at 518 px.
Config: default.yaml (conf_percentile 50, with the fixed floor bound), depth unprojection, fp32 on MPS.
Result (points kept / seconds / peak memory GB):
  pencilpot grey 2.04M / 56 / 18.4, pencilpot tex 2.06M / 55 / 19.2, cryptex 1.88M / 55 / 18.8, cylinder 0.95M / 45 / 17.1,
  monsterring 2.04M / 57 / 19.1, nsphere 1.66M / 61 / 18.4, presents 2.04M / 65 / 19.0, shackbot 1.93M / 62 / 18.3, wheel 2.04M / 56 / 18.9.
  pencilpot grey vs GT (aligned): chamfer=0.00524 nc=0.847 f1=0.599 (precision 0.668, recall 0.544), normals outward 89%.
  Camera alignment is accurate: VGGT camera centres fit the GT rig to 0.015-0.019 RMS (rig radius 3); ICP then moves < 0.4 deg.
  Textured scores and the full table: pending (scripts/points_table.py; run lost to my own cleanup mistake, then the crash).
Notes / what I saw: 16 views needs ~19 GB, too close to the 24 GB limit (see the crash entry).
  Wrong-sign normals (11%) grow with distance from the surface (8% within 0.01, 39% beyond 0.03): noise, not an orientation bug.
  F1 at tau=0.01 with 100k samples is capped below 1 even for a perfect reconstruction (0.93-1.00 by shape), because
  sample spacing is close to tau. points_table.py reports this ceiling next to each F1.
Next: points table (grey vs textured), then MeshFlow on every scene.

### 2026-11-06  pencilpot_v1  (first VGGT run; confidence-filter bug)
Goal: first VGGT run on the Mac (render v0: 12 views, single ring, grey).
Command: `python scripts/run_points.py --images data/scenes/pencilpot_299291/images --run pencilpot_v1`
Result: 4.3 min including the 5 GB weight download; peak ~21 GB. Kept 3.11M of 3.22M pixels: 56% were white background.
Notes / what I saw: bug. VGGT gives background confidence exactly 1.0; with >50% background the 50th percentile is 1.0
  and `conf >= 1.0` kept everything. Fixed (floor is now a strict bound, with tests): 1.49M points, white share 56% -> 8%.
  run_points.py now saves raw.npz and has --reuse-raw for re-filtering without VGGT.
Next: re-render with the v1 camera setup and texture (decided by Fahad).

### 2026-11-06  meshflow_mac_smoke (random weights)
Goal: check that CVPR MeshFlow runs on the MacBook (M4 Pro, 24 GB) before the lab GPU is available.
Input: synthetic noisy sphere point cloud (20k pts, no faces), as a stand-in for points.ply.
Config: real checkpoint is gated on HF (facebook/meshflow, access requested), so this used a hand-made
  config.yaml + empty model.pth (random init). Small: 512 latents, width 384, 2 layers. Full-size guess:
  4096 latents, width 1152, DiT 24 layers, VAE 8+8 layers. fp32, 4 steps. Script: scratchpad smoke_meshflow.py.
Result:
  - from_pretrained -> run -> to_trimesh works on CPU and on MPS (no CUDA-only deps; plain SDPA attention).
  - Full size, DiT: CPU 3.3 s/step, MPS 1.7 s/step. VAE decode: CPU 0.9 s, MPS 0.5 s. Peak RSS ~4.7 GB.
  - End-to-end with random weights: CPU 105 s, MPS 737 s, dominated by extract_mesh on millions of junk
    faces (untrained adjacency). Expect this to be much smaller with real weights; recheck.
  - Bug found and fixed: MeshFlow's from_pretrained forces CPU whenever CUDA is absent, so "mps" was
    silently ignored. Adapter (meshflow_cvpr.py) now calls pipeline.to(device) after loading.
Notes / what I saw: half precision is disabled off-CUDA (autocast warns and falls back to fp32; harmless).
  Estimate for a real 28-step run on MPS: ~50 s DiT + decode/extract. Fine for small Mac tests.
Next: get HF access -> `hf auth login` -> `hf download facebook/meshflow --local-dir ckpt/meshflow`,
  rerun on a real point cloud, compare CPU vs MPS extract_mesh time.
