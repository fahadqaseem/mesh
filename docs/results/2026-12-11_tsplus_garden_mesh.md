# TS+ garden mesh as OBJ, with counts and edge statistics (task 2 of the plan after the meeting of 11 Dec)

Fri 11 Dec 2026. Source: our TS+ (Triangle Splatting+) run on Mip-NeRF 360 garden of 6 Dec (job 43616771, L40S,
`images_4` at 1297 x 840, 30k iterations; held-out PSNR 25.14, SSIM 0.779, LPIPS 0.226; train 2,022 s, peak GPU
memory 22.8 GiB; `outputs/ts_garden/tsplus_43616771/stats.json`).

## Command

```
ARGS="--state outputs/ts_garden/tsplus_43616771/point_cloud/iteration_30000/point_cloud_state_dict.pt \
      --cameras outputs/ts_garden/tsplus_43616771/cameras.json --train-width 1297 \
      --out outputs/meshlab/garden_tsplus_43616771.obj --json outputs/ts_garden/tsplus_43616771/mesh_stats.json" \
  sbatch slurm/mesh_export.sbatch            # job 43682514, mdt52, 37 s, 1.0 GB RSS
```

`scripts/mesh_export.py` reads the saved triangles (`triangles_points`, `_triangle_indices`) and writes the vertices
the faces use, with the colour TS+'s own `create_ply.py` gives them (SH DC: `clip(0.282 * dc + 0.5)`), as
`v x y z r g b` lines. Statistics: `src/photo2mesh/eval/mesh_stats.py` `mesh_report` (tests in
`tests/test_mesh_stats.py`, 8 pass). The first export (job 43681258) used the focal length of cameras.json, which is
at the COLMAP width (5,187 px), for the pixel column: about 4x too large. `--train-width 1297` rescales it (job
43681866); job 43682514 adds the edge length by distance to the nearest camera. The other numbers are the same in
all three.

## Files

- `outputs/meshlab/garden_tsplus_43616771.obj` (130 MiB, vertex colours; opens in MeshLab)
- `outputs/ts_garden/tsplus_43616771/mesh_stats.json` (every number below, plus an aspect-ratio histogram)

## Numbers

| | TS+ garden, 6 Dec |
|---|---|
| vertices (used / stored) | 2,194,592 / 2,195,261 |
| faces | 968,728 |
| V / F | 2.27 (a closed manifold mesh: about 0.5; a triangle soup: 3) |
| edges / boundary share / non-manifold | 2,659,997 / 90.7% / 0 |
| connected components | 529,172 |
| vertex valence mean / median / share <= 4 | 2.42 / 2 / 98.5% |
| zero-area faces, faces repeating a vertex | 0, 0 |
| scene radius (NeRF++: 1.1 x max camera distance from their mean) | 4.94 (bounding-box diagonal of the mesh 115.8: far background triangles) |
| edge length median (p5, p95) | 0.0756 (0.0215, 0.233) scene units = 1.5% of the radius |
| edge length CV, p95 / p5 | 0.90, 10.8 |
| edge projected in the nearest training camera, median (p5, p95) | 16.6 px (5.2, 49.3) at 1297 px width, focal 961 px |
| aspect ratio R / 2r (1 = equilateral) median, mean, p95, p99 | 1.36, 3.18, 7.99, 34.1 |
| share of faces with aspect ratio >= 1.5 / 2 / 3 / 5 / 10 / 100 | 41.7 / 25.8 / 14.8 / 8.2 / 4.0 / 0.2% |
| longest / shortest edge, median (p95) | 1.79 (4.16) |

Edge length by distance to the nearest training camera (fifths of the edges; lengths and distances over the scene
radius; `edge_length_by_camera_distance` in the JSON):

| distance to the nearest camera | 0.03-0.47 | 0.47-0.60 | 0.60-0.95 | 0.95-1.65 | 1.65-10.2 |
|---|---|---|---|---|---|
| median edge length | 0.0116 | 0.0108 | 0.0129 | 0.0199 | 0.0266 |
| median edge in that camera | 26.4 px | 19.6 px | 17.5 px | 14.2 px | 10.7 px |

## Reading

- **Not a connected mesh.** 91% of the edges are boundary edges, a vertex has 2.4 neighbours on average and the
  529,172 components hold 1.8 faces each on average: a soup with a little sharing (V/F 2.27, a pure soup is 3).
  This is TS+'s output as it is; MeshLab shows it as separate triangles.
- **How dense:** about 1 M triangles. The edge length spreads 10x between p5 and p95. It grows with the distance
  to the cameras, from 1.2% of the scene radius in the nearest fifth to 2.7% in the farthest (1.6 to 10 radii away;
  the bounding box reaches 23x the radius), but much less than the distance does: in the image the edges shrink
  from 26 px to 11 px. So the far background is finer in pixels than what lies near the cameras.
- **How isotropic:** most triangles are close to equilateral (median R/2r 1.36; longest/shortest edge 1.79), but a
  long tail is thin: a quarter have R/2r >= 2, 4% >= 10. Thin triangles are elongated in *some* direction; nothing
  here says whether that direction follows the surface (curvature-aligned anisotropy needs curvature, which a soup
  does not have).
- The same statistics for Mesh Splatting's garden mesh come with task 1 (`docs/meshsplatting_notes.md`).
