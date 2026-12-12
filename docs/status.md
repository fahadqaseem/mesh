# Status

Snapshot, rewritten at the end of every work block. Last updated: Fri 2026-12-11, 22:33 (plan after the meeting:
all four tasks done; waiting for Fahad's pick of the test model).
Last meeting: Fri 11 Dec, 1 pm. Meeting page (private): https://claude.ai/artifact/CeJXaEkMiMb3xq9dT7izGq
(slug 5e49d8a2-06f0-4073-80d6-665c234194a2, version 1797004062-75c6), built from
`docs/results/2026-12-11_meeting_summary.md` by `scripts/summary_page.py`.
Test model candidates (private page, task 4): https://claude.ai/artifact/3R4BsqioiJTC89Pob5R8Ek
(slug 138e1799-505b-41dc-99b5-c6f0187856d9, version 1797039950-dcab), built by `scripts/objaverse_page.py`.

## Decisions of the meeting of 11 Dec (Prof. Zhong; rows in `docs/decisions.md`)
- **New main direction (a quick paper): make Mesh Splatting anisotropic, inside the method** (Held et al., CVPR 2026,
  arXiv 2512.06818, meshsplatting.github.io). The MeshFlow pipeline continues in parallel.
- **Datasets:** Objaverse first, Smithsonian scans and RWTT for detail. ShapeNet and Thingi10K are dropped. No procedural
  random colours: untextured models are rendered plain grey.
- **TS+ keeps fixed, known cameras** (its default). My reading: no pose refinement during training.
- **One test model across all experiments.**
- **Every mesh is exported as OBJ for MeshLab, under `outputs/meshlab/`.**
- **Correction:** the Route A start meshes used an FPS pick of 4,096 points as MeshFlow's input (about 3,900 vertices),
  against the decisions of 13 and 16 Nov. MeshFlow's default random pick is the standard from now on.

## Now: plan after the meeting (Fahad, 11 Dec), in order, commit and push after each
1. **Mesh Splatting on its own data** (official code `meshsplatting/mesh-splatting` at 2a810a6, linked from the
   project page): env `.envs/meshsplat` ready (taichi 1.7.1 stands in for gstaichi, whose wheels all need glibc 2.27;
   meshsplat_setup entry). Notes from the code: `docs/meshsplatting_notes.md`: (a) stage 1 is an indexed set of
   triangles with per-vertex SH colour and opacity (a triangle's opacity is the minimum of its vertices) and one global
   window sharpness annealed 1 -> 0.0001; (b) stage 2 is effrdel: SciPy (Qhull) 3D Delaunay of the vertices, then the
   Delaunay triangles whose dual Voronoi edge hits stage 1's soup (C++ BVH + Taichi Möller-Trumbore), once at
   iteration 11,000; 3D only (Qhull and the circumcentres are N-D, the rest is not, and in 6D the dual of a triangle is
   not a segment); (c) losses per stage (photometric; opacity < 5k; 2DGS and Metric3D normals > 5k; mono depth; vertex
   depth > 12k); no ground-truth meshes in its data. **Garden run done (job 43683069, one H200,
   30.1 min):** PSNR 24.71 / SSIM 0.762 / LPIPS 0.217 (paper 24.70 / 0.762 / 0.217; TS+ 25.14 / 0.779 / 0.226); peak
   GPU 25.2 GiB; 3.03M vertices, 6.29M faces (V/F 0.48 as in the paper); Table 3's connectivity reproduced (54% of the
   faces touch 4 or more others: 2.0M non-manifold edges, 19.5%); edge median 0.75% of the scene radius (TS+ 1.53%);
   aspect ratio median 1.90, 47% >= 2 (TS+ 1.36, 26%). OBJ `outputs/meshlab/garden_meshsplat_43683069.obj`. Two
   earlier tries stopped before training (a smoke test that could not pass; taichi 1.7.1's pip check), both fixed.
2. **Done:** the Dec 6 TS+ garden mesh as OBJ (`outputs/meshlab/garden_tsplus_43616771.obj`, 130 MiB): 2.19 M vertices,
   0.97 M faces, a near-soup (91% boundary edges, 529k components); edge median 1.5% of the scene radius (16.6 px in
   the nearest camera); aspect ratio median 1.36, 26% >= 2 (`docs/results/2026-12-11_tsplus_garden_mesh.md`).
3. **Done:** MeshFlow check (`docs/results/2026-12-11_meshflow_default_pick.md`, OBJ in `outputs/meshlab/`). Its own
   examples (3 gallery clouds of the facebook/meshflow Space; the repo has none): 118-439 vertices, none watertight.
   Start meshes rebuilt with the default random pick: 0.12-0.14x the vertices of the FPS ones (mean 495 vs 3,863 on
   the Route A Thingi starts, 561 vs 3,928 on set B, 439 vs 2,958 on ShapeNet) at about the same Chamfer (median
   per-start ratio default / FPS 1.01, 1.04, 0.89). With FPS, MeshFlow kept about one vertex per input point.
4. **Done:** 5 Objaverse candidates on the page above, Fire Hydrant recommended (Owl, Birkenstock sandal, Fire
   extinguisher, Gargoyle statue; all CC BY 4.0 photogrammetry, 29k-160k faces). Smithsonian (CC0; web GLBs
   Draco-compressed; the one scan tested has no colour map) and RWTT (568 models, 41 GB in 7 zips, single models by range
   requests, full-resolution textures) can both be downloaded (`docs/results/2026-12-11_objaverse_candidates.md`).
   Downloaded: Objaverse metadata (577 MB) and 14 GLBs (85 MiB) only.
MeshFlow retraining is not started yet (Fahad).

## What works

- **Whole pipeline on the Grid:** render -> VGGT -> TSDF -> alignment -> points vs GT -> MeshFlow -> protocol v1.
- **Grid renders match the Mac renders** (`render_views.py --preset grid`); ShapeNet glTF objects with their own
  materials (opaque, two-sided), with the procedural texture (`--refine edges`), as face-index labels matched to
  the photos (`--labels --check-against`), and held-out views in the training photos' draw order
  (`scripts/shapenet_consistent_heldout.py`; finished runs re-scored by `scripts/rescore_heldout.py`).
- **Slurm:** GPU jobs on galhp (L40S) or gmsap (H200); CPU jobs on mdtp without mdt25. When the CPU queue is full,
  short CPU steps run inside one of our running jobs (`srun --jobid=<raw job id> --overlap`; an array task's raw
  id from `squeue -o %A`; set SLURM_SUBMIT_DIR before sourcing `slurm/common.sh`). The scratchpad in /tmp is local to
  the login node: pass files to such steps by their paths in the repo.
- **Route A:** TS+ from the MeshFlow mesh with fixed faces; variants E1/E2, random background, slow vertices, (a)-(e);
  training cameras from GT or from the pipeline's VGGT run.
- **Measurements:** held-out PSNR (whole image and on the object), Chamfer, flips, Sim(3)-ICP Chamfer,
  colour-boundary test with a control, clean-up re-render; **mesh statistics** for any indexed mesh
  (`mesh_stats.mesh_report`: counts, boundary and non-manifold edges, components, valence, edge length vs median /
  bounding box / scene radius / nearest camera in pixels, by camera distance, aspect ratio R/2r).
- **OBJ for MeshLab** from a TS+ or Mesh Splatting state dict or any mesh file (`scripts/mesh_export.py`,
  `slurm/mesh_export.sbatch`), with vertex colours.
- **Mesh Splatting env** (`.envs/meshsplat`, `slurm/meshsplat_setup.sbatch`); garden job with priors (Metric3D
  ViT-small normals as its own script, Depth Anything v2 Large depth), training, rendering, metrics, statistics, OBJ.
- **Objaverse:** shortlist from metadata (`scripts/objaverse_candidates.py`), inspection and renders with the files'
  own textures (`scripts/objaverse_inspect.py`), candidates page (`scripts/objaverse_page.py`).

## Blocked

- **Nothing blocked.** All four tasks are done; the next experiments wait for Fahad's pick of the test model.

## Next 3 steps

1. After Fahad's pick: render the test model on the 24-view rig with its own texture (plain grey if untextured).
2. TS+, Mesh Splatting and the MeshFlow pipeline (default pick) on it, every mesh as OBJ under `outputs/meshlab/`,
   with the same statistics (`mesh_stats`, `scripts/mesh_stats_table.py`).
3. Where anisotropy can enter Mesh Splatting (stage-1 triangle shape, the restricted Delaunay step, a shape term in
   stage 3), from `docs/meshsplatting_notes.md` and the garden mesh's statistics.

Keep `outputs/tmp/`: `mb_check/`, `screen_check/` and `smoke/` there are cited in the log (179 MB in all).

## Open questions

- **For Fahad:**
  - **Pick the test model** (page above). My recommendation: the Fire Hydrant (smooth body with small sharp parts,
    real paint, 90k faces).
  - Mesh Splatting's garden mesh is not a manifold (19.5% of its edges have 3 or more faces; the paper's Table 3
    shows the same). For simulation, CAD and printing: a manifold constraint inside "anisotropic Mesh Splatting", or
    a repair step after it?
  - The Objaverse GLBs carry 1024 px textures (Sketchfab lists 2k-8k originals). Enough for renders at 518-1297 px?
    If not: the originals from Sketchfab (an account) or RWTT models (full resolution).
  - "TS+ keeps fixed, known cameras": recorded as my reading, no pose refinement during training. Correct?
  - CLAUDE.md's "Decisions so far" and "Current task" still describe the MeshFlow + HD-PEA plan (not edited: it is
    the project brief). Update it to the new main direction?
  - From before, still open: step 2's rule ranks by whole-image held-out PSNR, which favours c5 through the
    background; rank by PSNR on the object? And a clause for methods that change the faces (e.g. area / start >= 0.9
    and no new boundary edges) before ball pivoting or similar is compared again?
- **For Prof. Zhong:** colour alignment as a remeshing step (resample the surface with the colour boundaries the vertices
  found as constraints) rather than vertex motion: still open. MeshFlow retraining: deferred (Fahad: not started yet).

## Current numbers
Mip-NeRF 360 garden, 11 Dec (`docs/meshsplatting_notes.md`): Mesh Splatting PSNR 24.71 / SSIM 0.762 / LPIPS 0.217
(paper 24.70 / 0.762 / 0.217), 3.03M vertices, 6.29M faces, 42.7% boundary edges, 19.5% non-manifold edges; TS+ (6 Dec)
25.14 / 0.779 / 0.226, 2.19M vertices, 0.97M faces, 90.7% boundary edges.

Points vs GT, protocol v1, mean over the 12 set B shapes:
Grid renders, 10 Dec (`docs/results/2026-12-10_rigs.md`; default config, TSDF 1M points): 24 views (the rig from now
on) Chamfer 5.39, F1@0.01 0.662, NC 0.871, outliers > 0.02 21.3%, unobserved 10.1%; 12 views 4.83 / 0.644 / 0.859 /
15.0% / 12.7%. 24 views with TSDF min_views 2 (11 Dec, item 4; proposed for the next round): 4.54 / 0.711 / 0.891 /
8.2%, uncovered 18.5% (15.5% at min_views 1). The table below is the Mac-era record (8 views unless noted).
Dense output is the default since 15 Nov (1M points). "Recall all" = share of the GT surface within tau of any point.
| points stage | set | Chamfer | F1@0.01 | F1@0.02 | recall all @0.01 | recall all @0.02 | NC | coverage | #points |
|---|---|---|---|---|---|---|---|---|---|
| TSDF + gap fill, 1M base (best) | B (12) | 5.31 ± 1.54 | 0.466 | 0.732 | 0.550 | 0.827 | 0.808 | 85% | 1.10M |
| TSDF, 1M (default) | B (12) | 5.59 ± 1.80 | 0.469 | 0.708 | 0.485 | 0.682 | 0.809 | 77% | 1M |
| TSDF, 200k (previous default) | B (12) | 5.61 ± 1.79 | 0.469 | 0.708 | 0.473 | 0.677 | 0.809 | 76% | 200k |
| TSDF + gap fill, 1M base (best) | A (7) | 5.39 ± 1.74 | 0.510 | 0.763 | 0.578 | 0.830 | 0.800 | 84% | 1.06M |
| TSDF, 1M (default) | A (7) | 5.56 ± 1.91 | 0.516 | 0.751 | 0.532 | 0.735 | 0.801 | 77% | 1M |
| Gaussian kernels | B (12) | 5.80 ± 1.39 | 0.393 | 0.680 | 0.534 | 0.770 | 0.761 | 80% | 200k |
| filtered points (v2) | B (12) | 8.37 ± 3.03 | 0.379 | 0.560 | - | - | 0.810 | 43% | 186k |
- Secondary, MeshFlow on TSDF points (seed 42): set B Chamfer 6.24, F1@0.02 0.598, #V 933 (MeshFlow keeps a random 4,096
  either way, so 1M vs 200k does not change its input distribution); upper bound on clean GT points 2.93 / 0.979 / 265.

## Dec 7 decisions (Prof. Zhong; recorded 10 Dec, rows in `docs/decisions.md`)
- **Route A first:** the MeshFlow mesh is the start of Triangle Splatting+, with densification, periodic pruning and the
  final clean-up off (adapter design: `docs/ts_plus_meshflow_adapter.md`).
- **The vertices move; the vertex count stays fixed.**
- **Next step after Route A: a shape smoothing term.**
- **MeshFlow retraining** with our own training code and a flexible input resolution is needed.
- **ShapeNet with 20 to 30 views** per object, on the Grid.
- **Fallback, only if Route A shows no improvement:** dense TS+, then simplification.
- **Working paper title:** "Anisotropic Triangle Splatting".

## Grid move (6 Dec; `grid/setup` merged into main on 6 Dec)
- **The Wayne State Grid is now the main machine; all six steps of Fahad's plan are done.** Reports:
  `docs/results/2026-12-06_grid_setup.md` (steps 1-3, 5) and `docs/results/2026-12-06_setb_grid_vs_mac.md` (step 4).
  - Conda env `~/mesh/.envs/p2m`: torch 2.6.0+cu124, Open3D 0.20.0 (conda-forge). 46 tests pass.
  - Device configurable, default `cuda`; MPS paths removed; msplat 3DGS scripts marked legacy.
  - VGGT-1B and MeshFlow checkpoints in `ckpt/`, pinned to Hugging Face commits; L40S smoke test passes.
- **Set B reproduces the Mac** (24 runs, 15 min 22 s of job time on one L40S: 22 runs in 13 min 43 s plus 2 in a
  test job; the Mac took about the same, ~14.7 min: `docs/results/2026-12-10_mac_vs_grid_runtime.md`):
  - 8 views: Chamfer 5.58 vs 5.58, F1@0.01 0.469 vs 0.469, outliers > 0.02 23.9% vs 23.9%.
  - 12 views over three rings: Chamfer 5.30 vs 5.29, F1@0.01 0.570 vs 0.570, outliers 17.3% vs 17.4%.
  - 23 of 24 per-shape Chamfer differences <= 0.10 (the 5k-point pick alone moves Chamfer by 0.01-0.10 std).
    thingi_1146183 at 8 views: -0.17, an outlier blob right at the 1% small-component threshold, kept on the Mac and
    dropped on the Grid.
- **Triangle Splatting+ and Triangle Splatting run on the Grid** (own envs; builds as CPU jobs). Garden, one L40S:
  - TS reproduces its paper: PSNR 27.19 vs 27.20; 58.9 min; 4.5M triangles as a soup.
  - TS+: PSNR 25.14 (paper's 360 average 25.21); 33.7 min; 2.2M vertices, 0.97M triangles, 1.32 triangles per vertex.
  - Where TS+ builds, densifies and prunes its mesh: grid_setup report section 6.
- **Found and fixed:** on glibc 2.17, open3d loaded after torch or trimesh segfaults at exit. photo2mesh and the env's
  sitecustomize load open3d first; regression tests guard both orders.

## Nov 20 decisions (Prof. Zhong, meeting of Fri 20 Nov; recorded 2 Dec)
- **Core pipeline, no 3DGS before the mesher:** photos -> VGGT -> TSDF -> dense points -> MeshFlow / HD-PEA.
- **Gaussians in the points stage only if surface-constrained:** Gaussian Surfels (Dai et al. 2024), not free 3DGS.
- **Gaussian gap fill is off the main path** (kept as a documented ablation, not the default).
- **Triangle Splatting after MeshFlow is the proposed contribution.**
- **Next data:** 20 to 30 views per object; ShapeNet next.
- **MeshFlow retraining at ~10K input points.** The public repo has no training code, so this needs the training code
  (or our own training loop) first.
- **Compute:** Triangle Splatting is not blocked. Until January, GPU work runs on the Wayne State Grid (NVIDIA GPUs);
  lab GPU access comes in January. Grid setup: `docs/grid_triangle_splatting.md`.

## Earlier blocks (newest first; history, not the current state)
- **Plan of 11 Dec, second part (Fahad, 08:15), all done by 10:50** (summary of the snapshot of that time):
  A. **a5 is the main Route A variant:** recorded; c5 stays as a comparison.
  B. **Updating the connectivity (Prof. Zhong, 7 Dec): done, it does not work** (`docs/results/2026-12-11_connectivity_repair.md`;
     connectivity_repair and connectivity_flips_training entries; page section 7). Means of the control runs:
     - Repair of e5nf's final mesh, V fixed: edge flips leave folds on 17.7% of faces (e5nf 44.0%), area x5.5, held-out
       PSNR -2.6 dB; ball pivoting the same vertices: folds on 1.6%, but holes (area x0.46, NC 0.80, PSNR 19.5).
     - Edge flips during training, every 500 and (my extra) every 100 iterations: folds on 17% of faces, area x8.1-8.7,
       colour effect +0.06 (e5nf +0.09). The folds appear within 100 iterations of vertex motion and come back after
       every pass. With in-surface smoothing: folds 11%, area x1.41, but the effect is gone (+0.01), Chamfer x1.39.
     - The colour alignment sits in e5nf's vertex positions (every face list keeps +0.08 to +0.10), which are bunched,
       not a usable vertex set. Nothing goes to ShapeNet. The plan made the in-training flips conditional on the repair
       working; I ran them anyway as a cheap check (12 runs, 17 minutes).
  C. **min_views 2 as the TSDF default: done** (`configs/default.yaml`, `fusion.py`; `docs/results/2026-12-11_minviews2_rerun.md`;
     minviews2_rerun entry; page section 8).
     - Points, 12 set B shapes: Chamfer 5.39 -> 4.54, outliers 21.3% -> 8.3%, uncovered 15.5% -> 18.4%, MeshFlow start
       6.03 -> 4.85 (item 4 reproduced; bit-identical on the 10 shapes that ran on an H200 both times).
     - Route A, TSDF starts, 3 procedural shapes: start 6.04 -> 4.13 (77949 8.19 -> 3.01), as good as c5 from the old
       start (4.14). a5 still improves it (x0.89, was x0.84; F1 up on every shape; 0.5% flipped); c5's extra cleaning
       is gone (x0.92, was x0.73). a5 now leads c5 on Chamfer (3.71 vs 3.82) and on the object (27.23 vs 26.99 dB);
       c5 keeps the higher whole-image PSNR (29.19 vs 28.02, background pixels).
- **Prof. Zhong's questions of 20 Nov, `docs/results/2026-12-01_zhong_answers.md`:**
  1. Renders of MeshFlow on clean GT points vs GT vs TSDF input (12 set B shapes). Chamfer is on 5k surface samples
     (`protocol.py:64`), not vertices; 2.93 = 2.37 sampling floor + 0.56; exact surface distance 0.65% each way; on
     vertices it would be 8.00. The TSDF-input mesh's 6.20 comes from holes (GT -> mesh p95 12.9).
  2. Region labelling documented (rule, threshold, file:line); figure priority unobserved > thin > boundary.
  3. 4K pick = `default_rng(0).choice(1M, 4096, replace=False)` on the area-uniform TSDF cloud; FPS = our exact NumPy
     greedy FPS from the point farthest from the centroid (`fps.py:7-31`).
  4. Outliers are unsigned; 21% of set B outliers > 0.02 lie inside the GT (thingi_105924: 50%, sunken top/bottom faces).
  5. Triangle Splatting: CUDA 12.6 / NVIDIA only, COLMAP or Blender input; only `create_off.py` runs on the Mac. Runs on
     the Wayne State Grid (setup: `docs/grid_triangle_splatting.md`).
- **Prof. Zhong's five follow-ups (email 17 Nov), `docs/results/2026-11-19_zhong_followups.md`:**
  1. Point map vs TSDF (same pixels, same alignment, 1M points): TSDF fusion improves consistency (set B Chamfer
     6.07 -> 5.58 and outliers > 0.02 31% -> 24%, both 12/12; offset halved) but costs coverage (recall all 0.740 ->
     0.682, 0/12). VGGT's point head is worst everywhere (Chamfer 8.12; it carries VGGT's short focal).
  2. Gap points by GT region: precision thin 2-5%, boundary 15-25%, unobserved 29-41%; the TSDF gap is mostly unseen
     surface (83% of the unobserved region). No opacity / size threshold helps; current thresholds have the best Chamfer.
  3. ~83 points per Gaussian = n / N (1M / ~12k), whatever the weights. Allocation rule barely matters at equal totals;
     fixed k marginally best, area weighting most uniform but least precise; outliers grow with Gaussian size and fall
     with the number of views that see the centre, but 87% of gap points come from unseen centres.
  4. `docs/meshflow_public_vs_paper.md` (point count, encoder, vertex control, DiT size differ; training data unstated).
  5. `docs/eval_protocol.md` section 6: all 297 point scores of 16-19 Nov consistent; six labelled exceptions.
- **19 Nov block (run 17 Nov evening), `docs/results/2026-11-19_views_focal.md`:**
  - 12 views over three rings (4 at 50, 4 at 20, 4 at -10 deg): set B Chamfer 5.29 (default 5.58, 16 views 5.88),
    recall all @0.02 0.797 (12/12 better), F1@0.01 0.570, outliers > 0.02 17.4%, 40% of the current gap filled.
    Best photo-only cloud so far; laptop-safe one scene at a time (one guard abort after swap built up, rerun ok).
  - GT-free joint fit of depth scale and focal: fails (Chamfer 7.91, 0/12 better). The fit always returns VGGT's own
    focal, a self-consistent but 4-11% short focal; it cannot be corrected from VGGT's outputs. Known focal stays.
- **Follow-ups of 17 Nov (afternoon), `docs/results/2026-11-18_depth_scale.md`:**
  - MeshFlow supplementary Section A read and quoted in `docs/methods.md` section 8 (PDF regenerated; the PDF of the
    paper is local only, `docs/papers/` is gitignored). The paper's model (32,768 points -> Shape2VecSet-like encoder ->
    2048 tokens + vertex count, 427M DiT, ~600k artist meshes) is not the released checkpoint (4,096 voxelised points as
    RoPE positions, no encoder, no vertex-count input, 895.6M DiT = arXiv appendix §F). The main paper calls the
    32,768-point encoder its "initial design" but never says it was dropped; the earlier "abandoned" wording is removed.
    The loss equations were checked verbatim against the arXiv source.
  - GT-free depth scale (multi-view agreement, tuned on pencilpot): confirms depth too short (k up to 1.037) but
    overcorrects; set B Chamfer 5.58 -> 5.80, F1@0.01 +0.03, outliers > 0.01 -4.2, > 0.02 +0.8. Not adopted. ICP bound:
    4.68. Suspect next: VGGT's focal (4-11% short) vs its depth.
  - Low views (-10 deg ring): fill 27-36% of the GT gap (16 usual views: 22%), recall all @0.02 +0.03 / +0.04, but 8
    views cannot cover top and bottom: mean Chamfer +0.06 / +0.25, big swings per shape.
- **Friday follow-ups (17 Nov), `docs/results/2026-11-17_conf_ablation.md`; `docs/methods.pdf` exported for attaching.**
  - Alignment check (ICP vs GT, diagnostic only): camera centres fit to 0.7% of the orbit radius; rigid ICP lowers set B
    outliers > 0.02 only from 23.9% to 17.3%; ICP with scale to 7.0%, but its scale (0.970, < 1 on 12 of 12) absorbs an
    outward surface offset, not a camera error. The fused VGGT depth pixels already sit outside the GT (median +0.012
    of the object size, 80% outside); the TSDF cloud +0.0065. **The outliers are a VGGT depth bias (~1% too short), not
    alignment.**
  - Confidence ablation: conf_percentile 30 and 10 fuse exactly the same pixels as 50 on 11 of 12 shapes (the
    percentile over all pixels is the background value 1.0; VGGT's own foreground decides). Fusing every foreground
    pixel (no erosion) fills 4% of the GT gap and worsens Chamfer by 0.20; gap fill fills 46%. **Extra depth pixels do not
    fill the gaps; the gaps are occluded surface** (99.4% of gap points lie behind fused depth in some view).
  - Corrections: the 18 Nov outlier report said gap points sit on low-confidence filtered pixels (wrong, fixed);
    methods.md now says the percentile is inert.
- **Block of 16 Nov (for Prof. Zhong, due Fri 20 Nov 1 PM): all four tasks done.**
  - Task A, `docs/methods.md`: every stage from the code with file:line references; NOT VERIFIED where code cannot show it
    (Open3D's marching cubes and TSDF weighting, msplat internals, set B selection script, MeshFlow's training loss and
    the CVPR supplementary). The 4,096 vs 32,768 discrepancy: the 32,768 points are in the paper's main text (§3.4,
    arXiv v2) as the "initial design"; the released model conditions on 4,096 points voxelised at 32^3. (Superseded
    17 Nov afternoon: Section A read, see above.)
    Also corrected: MeshFlow's generation noise does not depend on the input pick (13 Nov report said it did).
  - Task B, `docs/results/2026-11-17_equal_count.md`: at exactly 1M points each, gap fill keeps its gains (set B Chamfer
    5.33 vs 5.58, recall all @0.02 0.825 vs 0.682) but adds outliers on every shape (> 0.02: 24.0% to 28.0%). The TSDF
    cloud itself has 24% of its points beyond 0.02.
  - Task C, `docs/results/2026-11-18_outliers.md` + figure: 78% of gap points are > 0.02 off the GT; no Gaussian property
    separates them (AUC <= 0.62); 91.5% lie where no view has fused depth (the filtered low-confidence pixels), so
    multi-view checks see little. Free space + silhouette is the only filter that improves both (set B outliers -0.7
    points, Chamfer -0.05); opacity / scale thresholds only delete points.
  - Task D, `docs/results/2026-11-19_seeded_4k.md`: seeded random, FPS and curvature-weighted FPS give the same mesh
    accuracy (set B Chamfer 6.20 / 6.20 / 6.47); FPS variants give ~3,900 vertices; seeded random is the clean baseline.
- **Block of 15 Nov done** (`docs/results/2026-11-15_dense.md`, summary on top):
  - Dense output (1M points) is the default; the dense gap-filled cloud is the best cloud: set B Chamfer 5.31 (was
    5.61), recall all @0.02 0.827 (was 0.677), coverage 85% (was 76%).
  - 12 and 16 VGGT views run safely on the laptop (memory guard, 40 runs, never red, lowest free 13%). 16 views: set B
    F1@0.01 0.469 to 0.552, NC 0.809 to 0.832, recall up on 12 of 12; but Chamfer 5.59 to 5.85 (far floaters). Default
    stays at 8 views until TSDF min_views is piloted for more views.
  - Skipped: MeshFlow vertex control (the public checkpoint has no trained num_verts layer: config lacks
    use_proj_cond_on_temb and model.pth has no t_embedder.cond_proj weights).
  - Picture: `docs/results/figures/2026-11-15_gapfill_compare.png` (TSDF vs gap fill on the 3 hardest set B shapes).
- **Gap filling (14 Nov, 139/139 ok): best point cloud so far.** TSDF points plus the Gaussian-kernel samples that lie
  3-10% from the TSDF cloud (~20k added, no GT used): set B Chamfer 5.61 to 5.34 (better on 8 of 12), F1@0.02 0.708 to
  0.732, coverage 76% to 82%, all-points recall @0.02 +0.12 (12 of 12); F1@0.01 -0.004. As a MeshFlow input it is
  worse (6.24 to 6.70), so MeshFlow keeps the plain TSDF cloud. Report: `docs/results/2026-11-14_gap_fill.md`.
- **FPS input test (13 Nov, 242/242 ok):** handing MeshFlow exactly 4,096 farthest-point-sampled TSDF points (so its
  random pick keeps all of them) gives the same accuracy (set A 3 seeds Chamfer 5.88 vs 5.83; set B 6.31 vs 6.24) but
  ~3,800 vertices instead of 740 to 933: MeshFlow keeps nearly every token on evenly spread input. The TSDF + kernel
  union is worse with either pick. MeshFlow's random pick stays. Report: `docs/results/2026-11-13_fps_input.md`.
- **New direction (Prof. Zhong, 9 Nov): points side only; the point cloud is the main output.** Every points stage is
  now scored directly against the GT (Chamfer, Hausdorff, F1@0.005/0.01/0.02, NC, coverage, #points, plus a
  density-sensitive all-points recall); MeshFlow meshes are a secondary row. Report:
  `docs/results/2026-11-12_points.md` (866 jobs, 864 ok; the 2 not-ok jobs are a harmless 1/255 colour difference on
  wheel_76903, explained there).
- **TSDF density sweep:** finer voxels do not help with 8 views (0.0025: F1 about the same, NC 0.81 to 0.75; 0.00125:
  worse everywhere, 27 s, up to 14 GB). 1M points instead of 200k is cheap (+0.3 s) but only raises the all-points recall.
  The depth maps are the limit, not the fusion grid. The default stays at voxel 0.005 / 200k.
- **Gaussian kernel sampling** (`scripts/gaussian_kernel_points.py`): beats Gaussian centres on every shape and gives the
  highest coverage, trails TSDF on average, but wins on the thin shapes where TSDF is worst.
- **`docs/pipeline_explained.md`**: how each figure column was made; MeshFlow keeps 4,096 random points, voxelises at
  32^3, and its vertex count comes from generation (no QEM).
- **Dataset prep** (`scripts/prep_dataset.py`, ShapeNetCore v2 and Toys4K): written and tested on stand-in files; the
  real datasets are gated (see Blocked).
