# photo2mesh: summary for the meeting of Fri 11 Dec 2026

*Built by `scripts/meeting_summary.py` on Fri 11 Dec, 01:31 from the run outputs; "pending" = the job has not finished. Full reports: `docs/results/2026-12-10_rigs.md`, `2026-12-10_routeA2.md`, `2026-12-11_*.md`.*

<!-- interp -->
- **Rig:** 24 views kept: best F1 (0.66) and NC (0.87), least uncovered surface (16%); it carries more outliers
  (21%), which the MeshFlow start inherits (Chamfer 6.0 vs 5.4 at 8 / 12 views). TSDF min_views 2 / 3 (item 4) is
  for the next round: pending.
- **Route A, step 2:** c5 is the best by the rule fixed before the runs, a5 a close second. On the object: a5 27.16 dB
  (+2.29 over frozen), c5 26.89 (+2.02), E2bg 27.14 (+2.27) but with 44% flipped faces. Chamfer after / before:
  TSDF starts a5 x0.84, c5 x0.73; GT starts x1.01 both.
- **Geometry claim, now that check 2 is in: cleaning and denoising of the pipeline's start mesh, with the pipeline's
  own cameras; no refinement of a good mesh.** With VGGT cameras the TSDF-start gains hold (a5 x0.87, c5 x0.75;
  after Sim(3) ICP x0.90 / x0.79, identical to GT cameras), so the GT cameras explain 15% of a5's gain and 8% of
  c5's. The
  appearance gain does need exact cameras: +1.97 -> +0.58 dB on the object for a5 (section 5).
- **Clean-up before export (item 5):** dropping zero-area faces and pieces under 1% of the area only changes the
  TSDF starts with detached floaters. On 105924, a5 + clean-up matches c5's Chamfer (3.98 vs 4.02) and gets within
  1.5 dB; on 77949 the floaters are attached to the surface and only c5's shrinking removes them (Chamfer 6.16 vs
  3.85). Mean: a5 + clean-up 27.02 dB held-out, x0.83 Chamfer (TSDF); c5 27.89, x0.73. So c5's lead is partly
  floaters any clean-up removes, partly attached ones only c5 removes.
- **Colour edges:** only free vertices (E2bg) move mesh edges onto colour boundaries (+0.10 edge share on the patch
  shape), at 44% flipped faces; a5 and c5 show none. (e) with a fold guard stops the flips and keeps a third of the
  effect (+0.03), but the vertices bunch into slivers (Chamfer x1.28, NC 0.72), so it fails the rule and was not run
  on ShapeNet (section 4).
- **ShapeNet (step 3):** 5 objects with their own material colours; material boundaries from face-index renders
  matched to the training photos (ShapeNet's coincident faces made ray-cast boundaries wrong). VGGT's cameras
  failed on the skateboard and the lamp (plain, near-symmetric), so their TSDF starts are not the object and stay
  out of the means. Route A results: pending (section 6).
- **For Prof. Zhong:** the MeshFlow training questions; is colour alignment a remeshing step rather than vertex
  motion (every sliding variant degrades the mesh); pose refinement during training for the appearance gain; what
  the points stage should do for plain, symmetric objects.
<!-- /interp -->

## 1. Rig (step 1): dense points vs GT, 12 set B shapes

Mean ± SD over the shapes. Outliers: points further than 0.02 from the GT surface. Uncovered: GT surface with no point within 0.02. Seen by no view: a property of the rig.

| rig | Chamfer x100 | F1@0.01 | NC | outliers % | uncovered % | seen by no view % | MeshFlow start: Chamfer |
|---|---|---|---|---|---|---|---|
| 8 views (12) | 5.12 ± 1.85 | 0.558 ± 0.200 | 0.825 ± 0.024 | 13.7 ± 14.5 | 25.7 ± 13.7 | 23.4 ± 8.9 | 5.42 ± 2.06 |
| 12 views (12) | 4.83 ± 1.94 | 0.644 ± 0.221 | 0.859 ± 0.034 | 15.0 ± 11.6 | 19.3 ± 13.8 | 12.7 ± 9.0 | 5.42 ± 2.12 |
| **24 views (kept)** (12) | 5.39 ± 1.97 | 0.662 ± 0.183 | 0.871 ± 0.033 | 21.3 ± 10.3 | 15.5 ± 12.3 | 10.1 ± 7.7 | 6.03 ± 2.19 |
| 30 views (12) | 6.06 ± 2.24 | 0.562 ± 0.193 | 0.858 ± 0.039 | 27.1 ± 13.7 | 17.7 ± 15.2 | 10.1 ± 7.5 | 7.02 ± 2.84 |
| 24 views, TSDF min_views 2 and 3 (item 4) | pending | | | | | | |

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

Objects (the screen's pick, 83 of 800 candidates in 10 categories eligible): guitar (e0d172), skateboard (e7c330), laptop (3e9af2), lamp (4ac2d9), bench (1bace3). Route A runs finished: 0 of 50 (E1, E1bg, E2bg, a5, c5 x 2 starts); control runs (procedural texture, E2bg): 0 of 10.

Cameras sit 3.0 from the object; on set B the mapped VGGT cameras are within 0.05 RMS.

| object | VGGT cameras vs render cameras: RMS after Sim(3) | points: Chamfer x100 | points within 0.02 % | MeshFlow start (TSDF): Chamfer x100 | TSDF start used |
|---|---|---|---|---|---|
| guitar (e0d172) | 0.039 | 4.0 | 79 | pending | yes |
| skateboard (e7c330) | 2.705 | 74.5 | 0 | pending | **no**: cameras failed |
| laptop (3e9af2) | 0.047 | 9.3 | 45 | pending | yes |
| lamp (4ac2d9) | 2.028 | 73.6 | 0 | pending | **no**: cameras failed |
| bench (1bace3) | 0.030 | 6.5 | 65 | pending | yes |


