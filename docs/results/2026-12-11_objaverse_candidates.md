# Objaverse candidates for the single test model; Smithsonian and RWTT downloads (task 4, plan after 11 Dec)

Fri 11 Dec 2026. Page with the renders, Sketchfab thumbnails and all numbers (private):
https://claude.ai/artifact/3R4BsqioiJTC89Pob5R8Ek (slug 138e1799-505b-41dc-99b5-c6f0187856d9, version
1797039380-500c), built by `scripts/objaverse_page.py` (+ `scripts/objaverse_page.html`). **For Fahad to pick one.**

## How

1. Objaverse 1.0 metadata only (allenai/objaverse at d77892b9b88fbd7967754d6f022fe8fe2bec15a9: the 160 metadata
   shards, `lvis-annotations.json.gz`, `object-paths.json.gz`; 577 MB, in `data/objaverse/`; dataset licence ODC-By,
   each object keeps its own licence).
2. `scripts/objaverse_candidates.py`, rule fixed before looking at any model -> `outputs/objaverse/candidates.json`:

   | step | objects |
   |---|---|
   | Objaverse 1.0 | 798,759 |
   | in Objaverse-LVIS (a single object with one LVIS category) | 46,207 |
   | CC BY or CC0, not age-restricted, no animation | 40,233 |
   | a GLB texture of >= 2048 px on Sketchfab | 16,461 |
   | 20k to 300k faces, GLB <= 60 MB | 5,848 |
   | a capture method named in tags, name or description (photogrammetry, scan, Metashape, ...) | 1,613 |
   | no low-poly, stylised, cartoon or hand-painted tags | 1,594 |

   Ranked staff picks first, then likes; the top 80 thumbnails looked at (`outputs/objaverse/thumbs/`).
3. 14 GLBs downloaded (85 MiB, `data/objaverse/glbs/`; no more) and inspected by `scripts/objaverse_inspect.py`:
   counts, pieces after welding UV seams, watertightness, proportions, embedded texture sizes, and 4 views rendered
   with the file's own texture maps (pyrender, `outputs/objaverse/renders/`, `outputs/objaverse/inspect.json`).

## The five (all CC BY 4.0, all photogrammetry, none watertight)

| | Fire Hydrant | Owl | Birkenstock sandal | Fire extinguisher | Gargoyle statue |
|---|---|---|---|---|---|
| uid | 7f9164e6018c4ec7a3585bbf6e6d70df | f54db6b8e26f427b9ba93ca993dc234a | eb8b6ec93ad4479c929d6d355b41680c | 8b96ed9d18ee4341b13084658cd64c7e | cb31805592fc4a4a99d9a294cbe50694 |
| author (Sketchfab) | jvouillon (staff pick) | Horton | alban | 3dhdscan | pigfinite |
| faces / vertices | 90,213 / 46,252 | 160,368 / 81,605 | 77,852 / 38,924 | 29,032 / 14,510 | 62,070 / 31,039 |
| textures in the GLB (Sketchfab original) | 1 x 1024 px (2048) | 1 x 1024 px (8192) | 1 x 1024 px (4096) | 2 x 1024 px (4096) | 1 x 1024 px (4096) |
| GLB | 3.6 MB | 6.1 MB | 2.5 MB | 2.7 MB | 2.3 MB |
| proportions | 1 : 0.61 : 0.56 | 1 : 0.89 : 0.55 | 1 : 0.40 : 0.35 | 1 : 0.82 : 0.24 | 1 : 0.95 : 0.61 |
| pieces (faces in the main one) | 4 (99.97%) | 123 (99.89%) | 1 | 1 | 2 (99.99%) |
| capture | 24 photos | 50 photos, 3DF Zephyr | ~150 photos, Metashape | 452 photos | 98 photos, PhotoScan |

- **Fire Hydrant (recommended):** smooth cylindrical body next to small sharp parts (caps, nozzles, bolts, thin
  chains): the mix where an anisotropic mesh should differ most from an isotropic one; real chipped paint. Against:
  thin chains (hard for VGGT and MeshFlow), 3 small loose pieces.
- **Owl:** organic, feather relief over the whole surface, few flat areas. Against: 122 crumbs, muted colours.
- **Sandal:** flat sole and footbed (long thin triangles pay off) with sharp rims, thin straps, buckles. Against: the
  underside faces down and our rigs never see it.
- **Fire extinguisher:** smallest, quick runs; a printed label with small text tests texture sharpness. Against: a
  simple shape; scanned hanging on a wall.
- **Gargoyle:** thin wings (sheets) and a detailed face. Against: grey stone, little colour.

Also looked at: Happy Dragon, Pineapple, Cormorant statue, Trash bin, Little Mole (reserves); Teddy bear in a wicker
chair (wicker too thin and open), Watermelon (an ellipsoid), Boot (black, no colour contrast), Pumpkin (a ground plane
three times its size in the file) left out. Books, boxes and paintings in the top 80 are the "texture on a flat box"
case and were not considered.

**Caveat for every Objaverse model:** the Objaverse GLBs carry 1024 px textures (all 14 files), although Sketchfab
lists 2048 to 8192 px originals. The full-resolution archives are on Sketchfab (download with an account; CC BY
allows it), if the colour experiments need them.

## Smithsonian 3D: downloadable

- 3d-api.si.edu needs no key for file search: 21,444 web GLB files (Web3D: 150k faces; Low / Medium / High =
  1024 / 2048 / 4096 px textures; Draco-compressed), 2,121 full-resolution PLY files and 4,189 zip packages
  (full-resolution OBJ, and 150k-face OBJ) under usage "Download3D".
- Objaverse-XL's list (allenai/objaverse-xl at ee4fa27, `smithsonian/smithsonian.parquet`): 2,407 GLBs, 2,374 models,
  all "Creative Commons Zero v1.0 Universal"; 2,386 are the medium web files.
- Test: `data/smithsonian/test/USNM291064_mandible_medium.glb` (0.78 MB, HTTP 200): glTF 2.0 with
  `KHR_draco_mesh_compression` required. DracoPy 1.7.0 (manylinux2014: installs on the Grid; tried from a scratch
  folder, not in any env) decodes it to 94,836 vertices and 150,000 faces with UVs and normals; its two 2048 px JPEGs
  are an occlusion and a normal map, **no colour map**. Only this scan was tested: whether a scan has a colour map
  has to be checked file by file before one is picked. trimesh cannot read Draco GLBs, so a decode step comes first.

## RWTT: downloadable

- texturedmesh.isti.cnr.it (Real-World Textured Things): 568 photogrammetry models (mostly from Sketchfab), each an
  OBJ + MTL + PNG texture + `metadata.json` + `texmetro.json`, in 7 Dropbox zips of 5.1 to 7.8 GB (about 41 GB).
  Metadata of all 568: `data/rwtt/rwt.json`, `data/rwtt/authors.json`.
- Single models without the whole zip: the zips allow HTTP range requests; listing the 6.5 GB first zip's central
  directory took 5 requests and reading one member 6 more (`data/rwtt/test/RWT1_metadata.json`, via a scratch script
  using zipfile over ranges).
- Full-resolution textures: 4096 px for 290 models, 8192 px for 212, 16384 px or more for 11 (largest side). Faces: median 386k
  (p10 34k, p90 1.16M). Licences: CC BY 407, CC BY-NC 77, CC BY-NC-SA 35, Smithsonian terms of use 28, CC BY-SA 11,
  CC BY-NC-ND 7, CC BY-ND 3. Categories: sculptures 202, nature 86, objects 73, buildings 50, other 50, ...
