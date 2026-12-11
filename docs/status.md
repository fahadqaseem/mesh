# Status

Snapshot, rewritten at the end of every work block. Last updated: Fri 2026-12-11, 01:05 (overnight block under way).
Next meeting: Fri 11 Dec, 1 pm.

## Now (11 Dec, night): plan of 11 Dec (`docs/decisions.md`)

ShapeNet access came through for the glTF copy only (`ShapeNet/shapenetcore-gltf`; `ShapeNet/ShapeNetCore` still
refuses), so step 3 runs on it. All six items are under way; job ids and outputs: `docs/experiments.md` → Next up.

1. **Step 3, ShapeNet:** 5 objects by the fixed screen: guitar, skateboard, laptop, lamp, bench (83 of 800 eligible;
   figure `docs/results/figures/2026-12-11_shapenet_objects.jpg`). Pipeline → 50 Route A runs (E1, E1bg, c5, a5, E2bg
   x 2 starts) → report; control runs on the same objects with the procedural texture (E2bg). Waiting for GPUs.
2. **Fair-camera check:** the ICP part is done.
   - After a Sim(3) ICP, the TSDF-start Chamfer gains shrink: a5 x0.84 → x0.90, c5 x0.73 → x0.78.
   - From the GT starts both end slightly worse after ICP (x1.04-1.05): no refinement there.
   - The VGGT-camera runs are training (since 00:50).
3. **(e) normal-part smoothing with a fold guard:** 16 of 24 runs done (procedural shape; patch shape to come).
   - The guard brings flipped faces from 44% to 0%.
   - But the guarded runs end further from the surface (Chamfer x1.10-1.41, NC 0.63-0.78), except e5slow
     (x0.87 from TSDF, x1.01 from GT).
   - Without the guard (e5nf) Chamfer improves most (x0.78 TSDF, x0.96 GT: the first variant below a clean start),
     but 44% of the faces flip.
4. **TSDF min_views 1 / 2 / 3:** 2 of 12 shapes done (first shape: outliers 1.5% / 0.4% at min_views 2 / 3); kept
   behind the other GPU jobs on purpose.
5. **Clean-up before export:** module, tests and render job ready; waits for a GPU. E1bg + clean-up is in as a
   baseline: how much of c5's whole-image lead the clean-up alone gives.
6. **Meeting summary:** `scripts/meeting_summary.py` builds it from the outputs; compact c5 vs a5 figure done
   (`docs/results/figures/2026-12-11_c5_vs_a5.jpg`). Due 11 am.

## What works

- **Whole pipeline on the Grid:** render → VGGT → TSDF → alignment → points vs GT → MeshFlow → protocol v1. Set B
  reproduces the Mac (6 Dec).
- **Grid renders match the Mac renders** (`render_views.py --preset grid`, `.envs/render`); ShapeNet glTF objects with
  their own materials (opaque, two-sided) and with the procedural texture (`--refine edges` for long thin faces).
- **Slurm:** GPU jobs on galhp (L40S) or gmsap (H200) with the gpu QOS; CPU jobs on mdtp without mdt25. Route A runs
  share GPUs through a queue (`slurm/routeA2_queue.sbatch`), whose workers now run a frozen copy of the run script.
- **Route A:** TS+ from the MeshFlow mesh with fixed faces; variants E1/E2, random background, slow vertices, (a)-(d),
  and now (e) with a fold guard; training cameras from GT or from the pipeline's VGGT run (camera variant B).
- **Measurements:** held-out PSNR (whole image and on the object), Chamfer over iterations, flips, Sim(3)-ICP Chamfer,
  colour-boundary test with a control (patch cells, or the GT's own material colours for ShapeNet), clean-up re-render.

## Blocked

- **GPUs:** galhp and gmsap are full tonight; our jobs wait in line (step 3's pipeline was next after another user's
  two jobs at 00:54). Everything is submitted with dependencies, so it runs as GPUs free up.

## Next 3 steps

1. As results land: the (e) report (does it keep the colour-edge effect with < 5% flipped? if yes, ShapeNet runs);
   the camera-check report; the clean-up rows.
2. Step 3 report and the ShapeNet colour-edge effect against its control.
3. The meeting summary by 11 am, in the repo and as a private artifact page.

## Open questions

The open questions of 10 Dec are settled by the plan of 11 Dec (c5 and a5 both through step 3; normal-only
smoothing now; 24 views; the Grid render preset that matches the Mac).
- **For Prof. Zhong, at the meeting: MeshFlow retraining** (`docs/meshflow_training_plan.md` section 7): targets as
  modelled or remeshed at a budget; ShapeNet only or with Objaverse; GPUs now or the lab workstation; what "flexible
  input resolution" means (input points tied to the vertex budget, or the dense cloud read independently of it).
- **For Fahad, after tonight:** whether the next round's TSDF uses min_views 2 or 3 (item 4's table), and whether
  (e) replaces a5/c5 if it keeps the colour edges.

## Current numbers (points vs GT, protocol v1, mean over the 12 set B shapes)
Grid renders, 10 Dec (`docs/results/2026-12-10_rigs.md`; default config, TSDF 1M points): 24 views (the rig from now
on) Chamfer 5.39, F1@0.01 0.662, NC 0.871, outliers > 0.02 21.3%, unobserved 10.1%; 12 views 4.83 / 0.644 / 0.859 /
15.0% / 12.7%. The table below is the Mac-era record (8 views unless noted).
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
