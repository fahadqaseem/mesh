# photo2mesh: summary for the meeting of Fri 11 Dec 2026

*Built by `scripts/meeting_summary.py` on Fri 11 Dec, 03:54 from the run outputs; sections 7 and 8 (items B and C of the second plan of 11 Dec) added by hand at 10:20 and 10:55; since this morning a5 is the main Route A variant and min_views 2 the TSDF default (Fahad); "pending" = the job has not finished. Full reports: `docs/results/2026-12-10_rigs.md`, `2026-12-10_routeA2.md`, `2026-12-11_*.md`.*

<!-- interp -->
- **Rig:** 24 views kept: best F1 (0.66) and NC (0.87), least uncovered surface (16%); it carries more outliers
  (21%), which the MeshFlow start inherits (Chamfer 6.0 vs 5.4 at 8 / 12 views).
- **TSDF min_views (item 4, for the next round):** fusing the same depth maps with min_views 2 removes most of them:
  outliers 21% -> 8%, points Chamfer 5.43 -> 4.54, MeshFlow start Chamfer 6.09 -> 4.86 (better on 10 of 12 shapes),
  for 3 points more uncovered surface (15.5% -> 18.5%). min_views 3 cuts more outliers (5%) but loses more surface
  (21.5%) and gives a worse MeshFlow start (5.04). Proposed: 24 views + min_views 2, which beats every rig of step 1
  except on coverage. Step 3 kept min_views 1.
- **min_views 2, now the default (item C of the second plan of 11 Dec):** the rerun on the 12 shapes gives item 4's
  numbers again (MeshFlow start Chamfer 6.03 -> 4.85). From the new TSDF starts the start alone matches c5's old
  result (Chamfer 4.13 vs 4.14); a5 still improves it (x0.89, was x0.84; 0.5% flipped) while c5's extra cleaning is
  gone (x0.92, was x0.73). a5 now leads c5 on Chamfer (3.71 vs 3.82) and on the object (27.23 vs 26.99 dB; c5 keeps
  a higher whole-image PSNR from the background). What Route A adds to these starts is denoising (section 8).
- **Route A, step 2:** c5 is the best by the rule fixed before the runs, a5 a close second. On the object: a5 27.16 dB
  (+2.29 over frozen), c5 26.89 (+2.02), E2bg 27.14 (+2.27) but with 44% flipped faces. Chamfer after / before:
  TSDF starts a5 x0.84, c5 x0.73; GT starts x1.01 both.
- **Geometry claim, now that check 2 is in: cleaning and denoising of the pipeline's start mesh, with the pipeline's
  own cameras; no refinement of a good mesh.** With VGGT cameras the TSDF-start gains hold (a5 x0.87, c5 x0.75;
  after Sim(3) ICP x0.90 / x0.79, identical to GT cameras), so the GT cameras explain 15% of a5's gain and 8% of
  c5's. The appearance gain does need exact cameras: +1.97 -> +0.58 dB on the object for a5 (section 5). On
  ShapeNet the GT starts improve a little even after ICP with GT cameras (x0.96), but not with the pipeline's VGGT
  cameras (x1.02 on the 3 objects whose cameras fit, against x0.97-0.98 with GT cameras on the same 3): the claim
  holds on ShapeNet too, and that refinement, like the appearance gain, needs exact cameras (section 6).
- **Clean-up before export (item 5):** dropping zero-area faces and pieces under 1% of the area only changes the
  TSDF starts with detached floaters. On 105924, a5 + clean-up matches c5's Chamfer (3.98 vs 4.02) and gets within
  1.5 dB; on 77949 the floaters are attached to the surface and only c5's shrinking removes them (Chamfer 6.16 vs
  3.85). Mean: a5 + clean-up 27.02 dB held-out, x0.83 Chamfer (TSDF); c5 27.89, x0.73. So c5's lead is partly
  floaters any clean-up removes, partly attached ones only c5 removes.
- **Colour edges:** only free vertices (E2bg) move mesh edges onto colour boundaries (+0.10 edge share on the patch
  shape), at 44% flipped faces; a5 and c5 show none. (e) with a fold guard stops the flips and keeps a third of the
  effect (+0.03), but the vertices bunch into slivers (Chamfer x1.28, NC 0.72), so it fails the rule and was not run
  on ShapeNet (section 4).
- **Updating the connectivity (item B of the second plan of 11 Dec, thingi_105924):** repairing e5nf's faces with
  the vertices fixed gives no usable mesh. Edge flips on the final mesh leave folds on 18% of the faces (e5nf 44%);
  ball pivoting the same vertices leaves holes (area x0.46, NC 0.80). Flips during training, every 500 or every 100
  iterations, halve the folds and no more (17% of faces): they appear within the first 100 iterations of vertex
  motion and come back after every pass. Adding in-surface smoothing spreads the vertices again and the colour effect
  goes with it (+0.01, Chamfer x1.39). The effect (+0.08 to +0.10 with every face list) sits in the vertex
  positions, which are bunched and no longer a usable vertex set (section 7).
- **ShapeNet (step 3), set-up:** 5 objects with their own material colours (guitar, skateboard, laptop, lamp, bench);
  all 50 runs and the 10 procedural-texture controls done. ShapeNet's coincident faces of different
  materials needed two fixes: material boundaries from face-index renders matched to the training photos, and
  held-out photos re-rendered in the training photos' draw order (the first ones showed materials no run could see,
  e.g. black headstocks instead of red, and on-object PSNR came out at 12-15 dB; every run re-scored, renders
  unchanged). VGGT's cameras failed on the plain skateboard and lamp (RMS 2.7 / 2.0), so their TSDF starts stay out
  of the means; with a procedural texture painted on, VGGT's cameras work on both (0.06 / 0.04): the failure is the
  plain materials, not the shape.
- **ShapeNet, results** (8 runs per variant: 5 GT + 3 TSDF starts): from the TSDF starts Route A cleans far more than
  on Thingi (Chamfer a5 x0.59, c5 x0.40, E2bg x0.31; the starts carry floaters and fused parts), but c5 flips 19% of
  their faces (Thingi 3%) and a5 4%, so on real objects only a5 stays under the 5% rule. From GT starts both improve
  a little even after ICP (a5 x0.96, c5 x0.96; guitar and lamp x0.91-0.93, laptop none), unlike Thingi (x1.04 after
  ICP), but only with GT cameras: with the pipeline's VGGT cameras the same starts end at x1.02 (guitar x0.92 ->
  x1.01-1.02). On the object: a5 +3.2 dB, c5 +2.0,
  E2bg +7.9 (44% flipped).
- **ShapeNet, colour edges:** free vertices (E2bg) move edges onto the real material boundaries too: +0.05 edge share
  on the boundaries over the control from the GT starts (same start mesh; guitar, lamp, laptop +0.08 to +0.11, as
  large as the patch shape's +0.10; bench +0.01, skateboard -0.05), and +0.05 on the edges no flipped face touches,
  so it is not folds piling up on the boundaries. a5 and c5 show none (0.162 and 0.177 from 0.166). As on Thingi, it
  comes only with free vertices and 44% flipped faces.
- **For Prof. Zhong:** the MeshFlow training questions; is colour alignment a remeshing step rather than vertex
  motion (every sliding variant degrades the mesh, and updating the connectivity with the vertices fixed does not
  rescue it: section 7); pose refinement during training (the appearance gain and the
  small refinement of good starts both need exact cameras); a5 or
  c5 for real objects (c5 cleans more but flips 19% of faces on ShapeNet's TSDF starts); what the points stage should
  do for objects with plain materials (VGGT's cameras fail on the plain skateboard and lamp, and work once a texture
  is painted on).
<!-- /interp -->

## 1. Rig (step 1): dense points vs GT, 12 set B shapes

Mean ± SD over the shapes. Outliers: points further than 0.02 from the GT surface. Uncovered: GT surface with no point within 0.02. Seen by no view: a property of the rig.

| rig | Chamfer x100 | F1@0.01 | NC | outliers % | uncovered % | seen by no view % | MeshFlow start: Chamfer |
|---|---|---|---|---|---|---|---|
| 8 views (12) | 5.12 ± 1.85 | 0.558 ± 0.200 | 0.825 ± 0.024 | 13.7 ± 14.5 | 25.7 ± 13.7 | 23.4 ± 8.9 | 5.42 ± 2.06 |
| 12 views (12) | 4.83 ± 1.94 | 0.644 ± 0.221 | 0.859 ± 0.034 | 15.0 ± 11.6 | 19.3 ± 13.8 | 12.7 ± 9.0 | 5.42 ± 2.12 |
| **24 views (kept)** (12) | 5.39 ± 1.97 | 0.662 ± 0.183 | 0.871 ± 0.033 | 21.3 ± 10.3 | 15.5 ± 12.3 | 10.1 ± 7.7 | 6.03 ± 2.19 |
| 30 views (12) | 6.06 ± 2.24 | 0.562 ± 0.193 | 0.858 ± 0.039 | 27.1 ± 13.7 | 17.7 ± 15.2 | 10.1 ± 7.5 | 7.02 ± 2.84 |
| 24 views, new VGGT pass, TSDF min_views 1 (as step 1) (12) | 5.43 ± 1.97 | 0.658 ± 0.185 | 0.870 ± 0.032 | 21.3 ± 10.3 | 15.5 ± 12.3 | 10.1 ± 7.7 | 6.09 ± 2.29 |
| 24 views, new VGGT pass, TSDF min_views 2 (12) | 4.54 ± 1.77 | 0.711 ± 0.200 | 0.891 ± 0.031 | 8.2 ± 7.8 | 18.5 ± 12.0 | 10.1 ± 7.7 | 4.86 ± 1.72 |
| 24 views, new VGGT pass, TSDF min_views 3 (12) | 4.67 ± 1.83 | 0.711 ± 0.199 | 0.898 ± 0.031 | 5.2 ± 7.0 | 21.5 ± 10.9 | 10.1 ± 7.7 | 5.04 ± 1.86 |

## 2. Route A variants (step 2): Triangle Splatting+ from the MeshFlow mesh, faces fixed

3 Thingi10K shapes (procedural texture) x 2 start meshes: MeshFlow on the pipeline's TSDF points (TSDF) or on clean GT points (GT); 24 training views, 8 held-out views. PSNR on the object: held-out pixels inside the GT silhouette; gain: paired against the frozen run with the same background (E1, or E1bg for the random-background variants). Clean-up (item 5): faces of near-zero area and pieces under 1% of the area dropped from the final mesh, then rendered again.

| variant | PSNR on the object | gain on the object | held-out PSNR | error outside the object % | Chamfer after / before: TSDF start | GT start | flipped faces % | area / start |
|---|---|---|---|---|---|---|---|---|
| E1: vertices frozen (6) | 22.86 | +0.00 | 26.48 | 24 | 1.000 | 1.000 | 0.0 | 1.00 |
| E1 + random background (vertices frozen) (6) | 24.87 | +0.00 | 23.18 | 68 | 1.000 | 1.000 | 0.0 | 1.00 |
| E1bg + clean-up (start mesh, floaters dropped) (6) | 24.87 | -0.00 | 23.54 | 67 | 0.962 | 1.000 | 0.0 | 0.99 |
| E2: vertices move (TS+ default) (6) | 25.98 | +3.12 | 30.46 | 8 | 6.913 | 1.324 | 44.1 | 14.40 |
| E2 + random background (6) | 27.14 | +2.27 | 31.52 | 11 | 0.770 | 1.328 | 43.9 | 6.13 |
| + vertex lr x0.1, frozen until 5k (6) | 26.92 | +2.05 | 28.30 | 49 | 0.703 | 1.072 | 36.4 | 3.41 |
| (a) Laplacian of V - V0, kappa 0.5 (6) | 27.16 | +2.29 | 26.67 | 64 | 0.843 | 1.014 | 0.6 | 1.03 |
| **(a) + clean-up** (6) | 27.16 | +2.29 | 27.02 | 61 | 0.829 | 1.014 | 0.6 | 1.03 |
| (c) umbrella Laplacian of V, kappa 0.5 (6) | 26.89 | +2.02 | 27.89 | 55 | 0.731 | 1.008 | 3.2 | 0.90 |
| **(c) + clean-up** (6) | 26.89 | +2.02 | 27.89 | 55 | 0.731 | 1.008 | 2.6 | 0.90 |
| (b) normal-only motion (6) | 26.81 | +1.94 | 24.65 | 75 | 0.944 | 1.387 | 1.3 | 2.11 |
| (d) Large Steps, lr 3e-3 (6) | 25.70 | +0.83 | 26.89 | 56 | 0.934 | 1.571 | 0.6 | 1.12 |

## 3. Before / after: c5 and a5 from the pipeline's TSDF start meshes

![c5 vs a5, before / after](figures/2026-12-11_c5_vs_a5.jpg)

Full figures with zooms and E2bg: [c5](figures/2026-12-10_routeA2_before_after.jpg), [a5](figures/2026-12-11_routeA2_a5_before_after.jpg).

## 4. Colour patches: do mesh edges move onto colour boundaries? (thingi_105924)

The same shape rendered with hard-edged colour patches, and with the procedural texture as the control. Effect = share of edge length on a colour boundary after training, patch photos minus control (both measured against the patch boundaries; vertices projected onto the GT surface first, so only sliding counts). Before training the share is 0.046-0.048. (e) = item 3: the Laplacian of the normal part of the displacement only, sliding free, with a fold guard (penalty once a face turns more than 90 degrees from its start normal).

| variant | effect: TSDF start | GT start | flipped faces % (patch runs: TSDF / GT) | Chamfer after / before (patch runs) | held-out PSNR (patch runs) |
|---|---|---|---|---|---|
| E1 + random background (vertices frozen) | -0.002 | +0.000 | 0.0 / 0.0 | 1.000 / 1.000 | 17.76 / 22.60 |
| E2: vertices move (TS+ default) | +0.075 | +0.103 | 45.8 / 45.7 | 5.530 / 1.171 | 30.21 / 31.55 |
| E2 + random background | +0.104 | +0.106 | 44.6 / 44.8 | 0.809 / 1.156 | 33.15 / 32.73 |
| + vertex lr x0.1, frozen until 5k | +0.024 | +0.033 | 34.1 / 38.7 | 0.775 / 1.048 | 25.98 / 27.11 |
| (a) Laplacian of V - V0, kappa 0.5 | +0.000 | -0.000 | 1.2 / 0.6 | 0.826 / 1.019 | 21.53 / 24.30 |
| (c) umbrella Laplacian of V, kappa 0.5 | +0.000 | -0.000 | 5.4 / 0.5 | 0.782 / 1.020 | 23.85 / 23.90 |
| (e) normal-part Laplacian, kappa 0.5, fold guard | +0.035 | +0.030 | 0.1 / 0.1 | 0.859 / 1.351 | 24.77 / 24.56 |
| (e) normal-part Laplacian, kappa 0.05, fold guard | +0.025 | +0.014 | 0.0 / 0.0 | 0.850 / 1.318 | 21.36 / 22.17 |
| (e) kappa 0.5, fold guard, on E2bgslow | +0.006 | +0.003 | 0.0 / 0.0 | 0.771 / 1.030 | 23.35 / 23.92 |
| (e) kappa 0.5, fold guard from 60 degrees | +0.018 | +0.015 | 0.0 / 0.0 | 0.846 / 1.312 | 23.91 / 23.49 |
| (e) kappa 0.5, no fold guard | +0.087 | +0.090 | 43.6 / 45.0 | 0.683 / 0.995 | 27.95 / 29.26 |
| E2 + random background + fold guard only | +0.064 | +0.062 | 0.0 / 0.0 | 1.039 / 1.625 | 29.44 / 29.49 |

## 5. Fair-camera check (item 2): are the TSDF-start gains the GT cameras fixing VGGT's pose error?

TSDF starts, 3 shapes. GT: step 2's runs (the render cameras). VGGT: the same runs trained with the pipeline's own VGGT cameras, mapped into the GT frame by its Sim(3) alignment (held-out views keep GT cameras). After ICP: start and final mesh each moved onto the GT by their own best similarity (trimmed ICP with scale) before scoring, so a pure frame correction no longer counts.

Mapped VGGT training cameras vs GT, mean over the shapes: centre error RMS 0.044 (cameras 3.0 from the object), rotation 0.55 deg mean, 3.76 max.

| variant | training cameras | PSNR on the object | held-out PSNR | Chamfer after / before | after ICP | flipped % |
|---|---|---|---|---|---|---|
| E1bg (3) | GT | 24.90 | 19.53 | 1.000 | 1.000 | 0.0 |
| E1bg (3) | VGGT | 23.74 | 19.47 | 1.000 | 1.000 | 0.0 |
| a5 (3) | GT | 26.87 | 23.60 | 0.843 | 0.901 | 0.9 |
| a5 (3) | VGGT | 24.32 | 22.39 | 0.866 | 0.898 | 0.7 |
| c5 (3) | GT | 26.73 | 26.36 | 0.731 | 0.783 | 6.0 |
| c5 (3) | VGGT | 24.03 | 24.46 | 0.752 | 0.786 | 5.6 |

GT starts (no floaters), GT cameras, for reference: Chamfer after / before as is / after ICP: a5 1.014 / 1.049, c5 1.008 / 1.042.

## 6. ShapeNet (step 3): own material colours

Objects (the screen's pick, 83 of 800 candidates in 10 categories eligible): guitar (e0d172), skateboard (e7c330), laptop (3e9af2), lamp (4ac2d9), bench (1bace3). Route A runs finished: 50 of 50 (E1, E1bg, E2bg, a5, c5 x 2 starts); control runs (procedural texture, E2bg): 10 of 10.

Cameras sit 3.0 from the object; on set B the mapped VGGT cameras are within 0.05 RMS.

| object | VGGT cameras vs render cameras: RMS after Sim(3) | points: Chamfer x100 | points within 0.02 % | MeshFlow start (TSDF): Chamfer x100 | TSDF start used | VGGT cameras on the procedural-texture photos: RMS |
|---|---|---|---|---|---|---|
| guitar (e0d172) | 0.039 | 4.0 | 79 | 4.2 | yes | 0.063 |
| skateboard (e7c330) | 2.705 | 74.5 | 0 | 73.7 | **no**: cameras failed | 0.058 |
| laptop (3e9af2) | 0.047 | 9.3 | 45 | 10.5 | yes | 0.039 |
| lamp (4ac2d9) | 2.028 | 73.6 | 0 | 77.9 | **no**: cameras failed | 0.041 |
| bench (1bace3) | 0.030 | 6.5 | 65 | 7.6 | yes | 0.031 |

Held-out photos: re-rendered in the training photos' draw order and every run scored again (the first ones came from another process and showed other materials where faces coincide, e.g. the guitar's headstocks black instead of red; `docs/experiments.md`, shapenet_heldout_fix).

| variant | PSNR on the object | gain on the object | held-out PSNR | Chamfer after / before: TSDF | GT | flipped % | edge length on a material boundary: before / after |
|---|---|---|---|---|---|---|---|
| E1: vertices frozen (8) | 16.44 | +0.00 | 24.68 | 1.000 | 1.000 | 0.0 | 0.166 / 0.166 |
| E1 + random background (vertices frozen) (8) | 17.60 | +0.00 | 21.94 | 1.000 | 1.000 | 0.0 | 0.166 / 0.166 |
| E2 + random background (8) | 25.48 | +7.88 | 32.42 | 0.310 | 0.954 | 44.4 | 0.166 / 0.242 |
| (a) Laplacian of V - V0, kappa 0.5 (8) | 20.77 | +3.16 | 25.96 | 0.589 | 0.937 | 2.1 | 0.166 / 0.162 |
| (c) umbrella Laplacian of V, kappa 0.5 (8) | 19.57 | +1.97 | 26.40 | 0.402 | 0.939 | 9.4 | 0.166 / 0.177 |

Colour-edge effect of free vertices (E2bg) on real material colours: share of the edge length on the material boundaries after training, own colours minus the control (same object, procedural texture). GT starts (the same start mesh in both): +0.051 over 5 objects (range -0.048 to +0.109; on the edges no flipped face touches +0.047). TSDF starts (each from its own VGGT run, so the start meshes differ): +0.069 over 3 objects (range +0.011 to +0.105; on the edges no flipped face touches +0.050).

GT starts per object (MeshFlow on 4k GT samples): Chamfer after / before, raw and after a Sim(3) ICP of each mesh onto the GT (`scripts/icp_chamfer.py`: what survives it is shape change, not frame or size). The last two columns are the same runs trained with the pipeline's VGGT cameras.

| object | GT start: Chamfer x100 (ICP scale) | a5: raw / after ICP | c5: raw / after ICP | E2bg: raw | F1@0.01: start / a5 / c5 | a5, VGGT cameras: raw / after ICP | c5, VGGT cameras: raw / after ICP |
|---|---|---|---|---|---|---|---|
| guitar (e0d172) | 1.76 (0.990) | 0.918 / 0.924 | 0.903 / 0.924 | 0.786 | 0.72 / 0.77 / 0.79 | 0.993 / 1.010 | 0.992 / 1.021 |
| skateboard (e7c330) | 1.48 (0.994) | 0.940 / 0.962 | 0.967 / 0.984 | 0.925 | 0.86 / 0.93 / 0.92 | n/a: cameras failed | n/a: cameras failed |
| laptop (3e9af2) | 3.10 (0.995) | 0.989 / 1.023 | 0.990 / 1.022 | 1.185 | 0.80 / 0.78 / 0.78 | 1.014 / 1.044 | 1.000 / 1.037 |
| lamp (4ac2d9) | 1.38 (0.996) | 0.870 / 0.914 | 0.891 / 0.927 | 0.999 | 0.84 / 0.91 / 0.89 | n/a: cameras failed | n/a: cameras failed |
| bench (1bace3) | 2.03 (0.986) | 0.970 / 0.986 | 0.946 / 0.962 | 0.874 | 0.89 / 0.97 / 0.97 | 1.008 / 1.015 | 0.987 / 0.996 |

![ShapeNet before / after: TSDF starts of the guitar, the laptop and the bench, whose VGGT cameras fit](figures/2026-12-11_routeA_shapenet_before_after_cameras_ok.jpg)

Full figure with the skateboard and the lamp, whose TSDF starts are not the object (cameras failed): [before / after](figures/2026-12-11_routeA_shapenet_before_after.jpg).

## 7. Updating the connectivity (item B of the second plan of 11 Dec): e5nf's vertices, faces repaired

e5nf (normal-part Laplacian, no fold guard) puts the surface in the right place (Chamfer x0.87, F1 0.79) and keeps
the colour-edge effect (+0.09), but folds 44% of its faces. Can the connectivity be repaired with the vertices fixed,
after training (edge flips; the same vertices triangulated again by ball pivoting) or during it (edge flips every
500 or 100 iterations, V fixed at each pass)? Shape thingi_105924, patch photos and the procedural control, both
starts. Means of the 2 control runs; faces on two or more folds stand in for flipped faces, since new faces have no
start orientation (fold = an interior edge whose two faces overlap, seen along the GT normal). Report:
`docs/results/2026-12-11_connectivity_repair.md`.

| mesh | faces on >= 2 folds % | area / start | AR >= 10 % | Chamfer after / start | NC | F1@0.01 | held-out PSNR | PSNR on the object | colour-edge effect: TSDF / GT start |
|---|---|---|---|---|---|---|---|---|---|
| start mesh | 0.4 | 1.00 | 0.6 | 1.000 | 0.904 | 0.530 | - | - | -0.002 / +0.000 |
| e5nf as trained | 44.0 | 5.86 | 33.1 | 0.871 | 0.904 | 0.787 | 29.36 | 25.95 | +0.087 / +0.090 |
| e5nf, then edge flips | 17.7 | 5.49 | 22.4 | 0.883 | 0.892 | 0.777 | 26.74 | 23.00 | +0.081 / +0.082 |
| e5nf, then ball pivoting (same vertices) | 1.6 | 0.46 (holes) | 2.4 | 1.038 | 0.797 | 0.556 | 19.53 | 15.11 | +0.099 / +0.096 |
| e5nf + flips every 500 iterations | 17.1 | 8.13 | 17.3 | 0.938 | 0.859 | 0.720 | 27.04 | 25.32 | +0.060 / +0.066 |
| e5nf + flips every 100 iterations | 16.8 | 8.71 | 16.6 | 0.956 | 0.847 | 0.689 | 27.08 | 25.20 | +0.061 / +0.057 |
| e5nf + flips every 500 + in-surface smoothing | 10.9 | 1.41 | 5.3 | 1.391 | 0.817 | 0.549 | 23.41 | 23.29 | +0.005 / +0.010 |
| a5 (main variant) | 0.8 | 1.07 | 1.8 | 0.947 | 0.910 | 0.583 | 26.42 | 25.67 | +0.000 / -0.000 |

![Fold edges over training: e5nf 57%, flips every 500 29%, every 100 28%, with in-surface smoothing 12%, a5 2.5%](figures/2026-12-11_connectivity_folds.png)

- **After training:** the vertices moved 1.7-2.4 edge lengths (median), past their neighbours, which local flips
  cannot undo; and they bunch (nearest neighbour 0.24-0.36 edge lengths at the median, start 0.70-0.74), so a fresh
  triangulation leaves holes (13-21% of the vertices not reached). Ball pivoting passes the letter of step 2's rule
  (folds 1.6%, Chamfer x1.04) only because the rule was written for fixed faces, which cannot open holes; it covers
  46% of the start's area, so it is not counted.
- **During training:** the folds appear within the first 100 iterations of vertex motion (0.2-2.2% of the edges at
  iteration 1,000, 36-40% at 1,100). Each early pass halves them, they come back before the next one, and from
  iteration 2,000 they stay at 27-31% whatever the interval: five times as many passes change nothing. The plan made
  this step conditional on the repair working; it ran anyway as a cheap check, with flips every 100 as an extra.
- **In-surface smoothing** spreads the vertices again (area x1.41, folds on 11% of faces), and the colour effect goes
  with it (+0.01).
- **Reading:** the colour alignment lives in the vertex positions (every face list over e5nf's vertices keeps it),
  and those positions are not a usable vertex set for any triangulation tried. A case for treating colour alignment
  as a remeshing step (resample the surface with the colour boundaries the vertices found as constraints) rather
  than vertex motion plus connectivity updates.

## 8. min_views 2 as the TSDF default (item C of the second plan of 11 Dec): points and Route A's TSDF starts again

min_views 2 is the TSDF default since this morning. The 24-view points of the 12 set B shapes and Route A's TSDF
starts (E1bg, a5, c5; GT cameras, as step 2) were rerun with it. Report: `docs/results/2026-12-11_minviews2_rerun.md`.

Points, mean of the 12 set B shapes (identical to item 4's min_views 2 runs on the 10 shapes that ran on the same GPU
type):

| measure | min_views 1 (step 1) | min_views 2 (default now) | shapes better with min_views 2 |
|---|---|---|---|
| points Chamfer x100 | 5.39 | 4.54 | 9 of 12 |
| points F1@0.01 | 0.662 | 0.715 | 11 of 12 |
| points NC | 0.871 | 0.891 | 12 of 12 |
| outliers > 0.02 (%) | 21.3 | 8.3 | 11 of 12 |
| GT surface uncovered (%) | 15.5 | 18.4 | 1 of 12 |
| MeshFlow start: Chamfer x100 | 6.03 | 4.85 | 10 of 12 |
| MeshFlow start: F1@0.01 | 0.490 | 0.581 | 9 of 12 |

Route A from the TSDF starts, mean of the 3 procedural-texture shapes (min_views 1 -> min_views 2):

| variant | start Chamfer x100 | Chamfer after x100 | after / start | flipped % | held-out PSNR | PSNR on the object |
|---|---|---|---|---|---|---|
| E1bg (frozen) | 6.04 -> 4.13 | 6.04 -> 4.13 | 1.000 -> 1.000 | 0.0 -> 0.0 | 19.53 -> 22.82 | 24.90 -> 24.77 |
| a5 (main) | 6.04 -> 4.13 | 5.03 -> 3.71 | 0.843 -> 0.893 | 0.9 -> 0.5 | 23.60 -> 28.02 | 26.87 -> 27.23 |
| c5 | 6.04 -> 4.13 | 4.14 -> 3.82 | 0.731 -> 0.915 | 6.0 -> 3.0 | 26.36 -> 29.19 | 26.73 -> 26.99 |

- **The new start alone is as good as c5's result from the old start** (Chamfer 4.13 vs 4.14). On 77949 the
  attached floaters that only c5 removed are gone before MeshFlow (start 8.19 -> 3.01; c5's old result 3.85).
- **a5 still improves the cleaner starts** (x0.89; F1@0.01 up on every shape: 0.46 -> 0.54, 0.57 -> 0.69, 0.84 ->
  0.89; 0.5% flipped), while **c5's extra cleaning is gone** (x0.92). a5 now leads c5 on Chamfer (3 of the 4 runs
  with the patch shape) and on the object (4 of 4). c5 keeps the higher whole-image held-out PSNR (29.19 vs 28.02),
  so step 2's rule alone would still pick it; with a5 ahead on the object, that lead is in the background pixels.
- **Reading:** min_views 2 now does before MeshFlow most of what c5's shrinking did after it. What Route A adds to
  these starts, about 11% of the Chamfer for a5, is denoising of the surface, not floater removal. Not rerun:
  ShapeNet's TSDF starts (c5 flipped 19% there) and the VGGT-camera variant.
