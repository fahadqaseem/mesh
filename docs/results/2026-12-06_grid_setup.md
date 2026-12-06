# Moving photo2mesh to the Wayne State Grid

Fahad Qaseem Khawar, 6 Dec 2026. Branch `grid/setup` (not merged into main until Fahad approves).
All six steps are done. Step 4 (set B reproduction) has its own report: `2026-12-06_setb_grid_vs_mac.md`. Step 6:
CLAUDE.md now names the Grid as the main machine.

<!-- summary -->
**Summary**
- **Environment:** conda env `~/mesh/.envs/p2m` (git-ignored): Python 3.11, torch 2.6.0+cu124, Open3D 0.20.0 from
  conda-forge, VGGT and MeshFlow from `third_party/`. Built by `slurm/setup_env.sbatch`. Its own package cache, so
  nothing is shared with `~/.conda` or `~/vla-failure-detector`.
- **Device:** configurable, default `cuda` (config `device`, or the `P2M_DEVICE` environment variable). There is no
  silent CPU fallback, and the MPS / hybrid paths are gone. The msplat 3DGS scripts are marked legacy (Mac only).
- **Checkpoints** are in `ckpt/` (git-ignored), pinned to Hugging Face commits: VGGT-1B `860abec`, MeshFlow `9249a90`.
- **GPU jobs:** partition `galhp`, QOS `gpu`, `--gres=gpu:nvidia_l40s:1`. This is what `~/vla-failure-detector` uses;
  that project was read, not changed.
- **Triangle Splatting on garden (step 5)** reproduces its paper: PSNR 27.19 (paper 27.20), SSIM 0.863, LPIPS 0.106.
  58.9 min on one L40S; 4.5M triangles as a soup.
- **Triangle Splatting+ on garden:**
  - PSNR 25.14, SSIM 0.779, LPIPS 0.226 (its paper's 360 average is 25.21);
  - 33.7 min, 2.2M vertices, 0.97M triangles;
  - only **1.32 triangles per vertex**: far from a connected surface (a closed mesh has ~6).
  - Its initial mesh is the full set of Delaunay tetrahedron faces of the SfM points (section 6).
- **Set B reproduces the Mac (step 4):** 8 views Chamfer 5.58 vs 5.58; 12 views over three rings 5.30 vs 5.29;
  23 of 24 shapes within 0.10 (the 5k-point pick noise); thingi_1146183 at 8 views -0.17, an outlier blob at the 1%
  small-component threshold (`2026-12-06_setb_grid_vs_mac.md`).
<!-- /summary -->

## 1. Grid facts that shaped the setup

| item | value | how checked |
|---|---|---|
| OS, every node including the GPU nodes | CentOS 7, **glibc 2.17**, gcc 7.3.0 | `/etc/os-release`, `ldd --version`, `scontrol show node alh1` |
| GPU jobs | `-p galhp -q gpu --gres=gpu:nvidia_l40s:1` (L40S, 46 GB); backup `-p gmsap --gres=gpu:nvidia_h200:1` | `~/vla-failure-detector/slurm/*.sbatch`, `docs/GRID.md` there; `sinfo` |
| CPU jobs | `-p mdtp -q primary` | same |
| VS Code node | mdt25 is itself a Slurm job: **1 CPU, 5 GB**. conda's solver was killed here (out of memory), so env builds run as CPU jobs | `squeue -u $USER` |
| Internet on compute nodes | yes (huggingface.co, pypi.org, github.com) | curl |
| Storage | home quota 4,000 GB (`wsuquota`); `df` shows 47 GB, which is misleading | `vla-failure-detector/docs/GRID.md` |

**glibc 2.17 is the main constraint.**
- PyTorch pip wheels after 2.6 need glibc 2.28. 2.6.0+cu124 is the newest that installs; it already runs on this
  cluster in `~/envs/pi`.
- VGGT pins torch 2.3.1 and MeshFlow pins 2.8.0. Both use only APIs that exist in 2.6 (MeshFlow:
  `torch.nn.attention.sdpa_kernel`, in torch since 2.3).
- No Open3D pip wheel (0.16 to 0.19) installs on glibc 2.17. conda-forge builds Open3D 0.20.0 (the Mac's version)
  against glibc 2.17, so Open3D comes from conda.
- Everything from pip is installed with `--only-binary :all:`, so nothing is silently built from source.

## 2. Files to copy from the Mac (step 2)

Nothing below is in git; the pipeline cannot run set B without the first two groups.

**Mac repo root.** `README.md:14` gives `/Users/fahad/Downloads/To keep/2026/11 Nov/mesh`. I cannot see the Mac
from the Grid, so please confirm it exists before copying:

```bash
ls "/Users/fahad/Downloads/To keep/2026/11 Nov/mesh/data/scenes/thingi_1146183"
```

**Grid repo root:** `/wsu/home/hr/hr46/hr4625/mesh`. Every path keeps its place relative to the repo root: Mac
`<mac root>/data/...` goes to Grid `/wsu/home/hr/hr46/hr4625/mesh/data/...`.

| # | what | Mac path (under the Mac repo root) | Grid path (under `/wsu/home/hr/hr46/hr4625/mesh`) | needed for | size (est.) |
|---|---|---|---|---|---|
| 1 | set B scenes, usual rig: 16 renders + GT + cameras | `data/scenes/thingi_<id>/` for the 12 ids in `configs/step5_shapes.txt`. Each folder holds `images_tex/view_000.png` ... `view_015.png`, `images_tex/render.json`, `gt_cam_poses.npy`, `gt_normalized.ply` and `gt_transform.json` | `data/scenes/thingi_<id>/` | 4a (8 views) and the GT for 4a and 4b | ~5 MB per shape |
| 2 | set B scenes, three-ring rig: 24 renders + GT + cameras | `data/scenes_low/thingi_<id>/`, same files with `view_000` ... `view_023` | `data/scenes_low/thingi_<id>/` | 4b (12 views over three rings) | ~8 MB per shape |
| 3 | Mac reference outputs, 8 views | `outputs/thingi_<id>_dense/eval/*.json`, `outputs/thingi_<id>_dense/points/{cameras.npz,tsdf.json}`, `outputs/thingi_<id>_dense/align/{sim3.json,points_aligned.ply}` | `outputs/mac_ref/thingi_<id>_dense/...` (same subfolders) | the per-shape comparison and any explanation of a difference (cameras, cloud vs cloud) | ~30 MB per shape |
| 4 | Mac reference outputs, 12 views over three rings | `outputs/thingi_<id>_v12r3/eval/*.json`, `outputs/thingi_<id>_v12r3/points/{cameras.npz,tsdf.json}`, `outputs/thingi_<id>_v12r3/align/{sim3.json,points_aligned.ply}` | `outputs/mac_ref/thingi_<id>_v12r3/...` | same | ~30 MB per shape |
| 5 | GT meshes (raw Thingi10K STL) | `data/gt/*.stl` (dev, set A and set B: 20 files) | `data/gt/` | not needed for step 4 (the scenes already hold the normalised GT); needed to re-render, e.g. the 20 to 30 view rig | small |

**Notes**
- **Required for step 4:** groups 1 and 2.
- **Groups 3 and 4:** without them I can compare only the per-shape numbers printed in the 19 Nov report (Chamfer,
  recall all @0.02, outliers > 0.02), and could not trace any difference back to the cameras or the cloud.
- **The run names `_dense` and `_v12r3`** are the ones `scripts/vf_report.py:48-52` reads for the 19 Nov tables.
- **On the 12-view clouds:** the Mac scripts deleted `points/points.ply` and `tsdf_mesh.ply` after alignment
  (`scripts/views_focal_run.sh`); `align/points_aligned.ply` should still be there. If a file in groups 3-4 is
  missing, skip it.
- **Re-rendering on the Grid is not a substitute.** pyrender here would use a different OpenGL stack, so the pixels
  may differ. Copying the renders keeps the input identical, which a reproduction needs.

**Commands (run on the Mac).** `-R` keeps the relative path; in the source, `/./` marks where it starts.

```bash
cd "/Users/fahad/Downloads/To keep/2026/11 Nov/mesh"
G=hr4625@grid.wayne.edu:/wsu/home/hr/hr46/hr4625/mesh
IDS="1146183 84620 77949 593381 73155 40550 290506 105924 103356 59706 697228 94668"

# 1 + 2: scenes (required)
for i in $IDS; do rsync -avR data/scenes/thingi_$i data/scenes_low/thingi_$i "$G/"; done

# 3 + 4: Mac reference outputs, into outputs/mac_ref/ on the Grid
for i in $IDS; do for r in dense v12r3; do
  rsync -avR --ignore-missing-args \
    "outputs/./thingi_${i}_$r/eval" \
    "outputs/./thingi_${i}_$r/points/cameras.npz" "outputs/./thingi_${i}_$r/points/tsdf.json" \
    "outputs/./thingi_${i}_$r/align/sim3.json" "outputs/./thingi_${i}_$r/align/points_aligned.ply" \
    "$G/outputs/mac_ref/"
done; done

# 5: GT meshes (optional now)
rsync -avR data/gt "$G/"
```

The stock macOS rsync (2.6.9) lacks `--ignore-missing-args`. If it complains, drop the flag: missing files then only
print a warning and the rest still copies.

## 3. Environment (step 1)

- **Env:** `~/mesh/.envs/p2m` (conda prefix, git-ignored; package cache `~/mesh/.envs/pkgs`, pip cache
  `~/mesh/.envs/pip-cache`). Built by `sbatch slurm/setup_env.sbatch` (CPU job, `mdtp` / `primary`).
  pip requirements: `envs/p2m_requirements.txt`.
- **Jobs** source `slurm/common.sh`. It puts the env first on PATH, sets `HF_HUB_OFFLINE=1` (no downloads inside
  jobs) and `HF_HOME=ckpt/hf_home`, and logs the node, GPU and git commit.
- **Device** (`src/photo2mesh/device.py`): explicit argument, then `P2M_DEVICE`, then config `device` (default
  `cuda`). Asking for CUDA without a GPU raises at once.
  - VGGT: `points.vggt_ckpt` and `points.vggt_dtype`. **fp32 is the default**, as on the Mac, so the numbers stay
    comparable. bf16 is optional (L40S / H200 only).
  - MeshFlow: one device, no hybrid split. `mesh_eval.py --dtype fp32` reproduces the Mac's precision.
- **Removed MPS paths:**
  - `device.py`;
  - `meshflow_cvpr.py`: hybrid split and MPS sync;
  - `bench_meshflow.py`: `--device mps`;
  - `mesh_eval.py`: `--device hybrid` help.
  Historical reports and their generator scripts still say MPS where the run really was on MPS; those are left
  as they are.
- **Legacy (Mac only, kept unchanged):** `scripts/gaussian_points.py` (msplat), `src/photo2mesh/points/gaussians.py`,
  `scripts/gaussian_kernel_points.py`, `scripts/fill_points.py`, `scripts/make_v3_queue.py`,
  `scripts/zhong_gauss.py`, `scripts/gapfill_outliers.py`. Each starts with a LEGACY note;
  `gaussian_points.py` exits with a clear message when msplat is missing.
- **Mac-only shell queues** (`scripts/*_run.sh`, `overnight.sh`, `vggt_batch.sh`) use `.venv/bin/python`,
  `mem_guard.py` (macOS `vm_stat`) and `md5 -q`. They are not ported: Grid runs use `slurm/*.sbatch`, and Slurm's
  memory limit replaces the memory guard.

**Result.**
- `slurm/setup_env.sbatch`, job 43616648, mdtp: all imports work; `pytest -q tests`: **43 passed** (the 42 old tests
  plus `tests/test_import_order.py`). Versions: open3d 0.20.0, torch 2.6.0+cu124, torchvision 0.21.0, numpy 2.2.6,
  scipy 1.17.1, trimesh 4.10.1, diffusers 0.38.0, omegaconf 2.3.0, einops 0.8.1.
- `pip check` reports only VGGT's own pins (numpy<2, opencv-python). opencv is used only by
  `vggt/utils/visual_track.py`, which we never import. The Mac also ran numpy 2 (Python 3.13 has no numpy 1.x).
- **Two problems found on the way, both fixed:**
  1. omegaconf needs `antlr4-python3-runtime` 4.9.3, which exists only as source. It is pure Python, so it is the one
     package installed without `--only-binary`.
  2. **Exit segfault.** With torch imported before open3d, every process segfaulted *at exit* (rc 139, after its
     outputs were written). gdb shows the crash in libstdc++'s thread-local destructor fallback, run from `exit()`;
     libstdc++ uses that fallback because glibc 2.17 lacks `__cxa_thread_atexit_impl`. Importing open3d first avoids
     it. `photo2mesh/__init__.py` now imports open3d before anything else (~0.5 s), and
     `tests/test_import_order.py` guards it. A script that imports torch *before* photo2mesh would still crash at
     exit, so new scripts should import photo2mesh (or open3d) first.

## 4. Checkpoints (step 3)

| model | Hugging Face repo @ commit | local path (git-ignored) | files | config key |
|---|---|---|---|---|
| VGGT-1B | `facebook/VGGT-1B` @ `860abec7937da0a4c03c41d3c269c366e82abdf9` | `ckpt/vggt/` | `config.json`, `model.safetensors` (5.03 GB) | `points.vggt_ckpt: ckpt/vggt` |
| MeshFlow (CVPR 2026) | `facebook/meshflow` @ `9249a90e4997e105e533d6f502453fa3b344676f` (gated; the token on the Grid has access) | `ckpt/meshflow/meshflow/` | `config.yaml`, `model.pth` (4.51 GB) | `mesh.meshflow_cvpr.ckpt_dir: ckpt/meshflow/meshflow` |

Downloaded with the env's `hf download ... --revision <sha> --local-dir ...` on mdt25 (I/O only).
- **VGGT:** before this, it downloaded into the HF cache on first use with no revision pinned, so the Mac's exact
  revision is unknown. If a set B difference points at the weights, compare the Mac's HF cache snapshot folder name
  (`~/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/<sha>`) with `860abec`.
- **MeshFlow:** the Mac's local copy also has no recorded revision.

**GPU smoke test** (`sbatch slurm/check_gpu.sbatch`; job 43616653, node alh4, NVIDIA L40S, 5 min 43 s, exit 0):

| check | result |
|---|---|
| torch sees the GPU | `cuda`, NVIDIA L40S, torch CUDA 12.4 |
| VGGT-1B from `ckpt/vggt`, 8 views (VGGT's `examples/kitchen`, 518 x 350), fp32 | 144.6 s **including the first read of the 5 GB checkpoint from home**; peak GPU memory 7.0 GB |
| same, bf16 autocast (model already in the page cache) | 10.2 s; peak 8.8 GB; mean depth confidence 11.005 vs 11.000 fp32 |
| MeshFlow from `ckpt/meshflow/meshflow`, fp32, 20k points on a unit sphere, seed 42 | 111.6 s in total (load ~100 s); sampling 9.7 s + extraction 2.1 s; 544 vertices, 1,101 faces; vertex radius 1.005 ± 0.003; peak GPU 5.1 GB |

**Reading.**
- Both models load from the local checkpoints with `HF_HUB_OFFLINE=1` and run on CUDA.
- MeshFlow returns a clean sphere in the input frame.
- The time is mostly reading the checkpoints from the home file system, not compute. On the Mac, VGGT took ~25 s
  and MeshFlow ~51 s per mesh (7 Nov log). For set B, several shapes therefore share one job, so each model loads
  once per job.

## 5. Triangle Splatting+ and Triangle Splatting on Mip-NeRF 360 garden (step 5)

**Code** (cloned into `third_party/`, never edited):
- **Triangle Splatting+** (Held et al., arXiv 2509.25122): https://github.com/trianglesplatting2/triangle-splatting2
  @ `fcde03d` (linked from https://trianglesplatting2.github.io). Submodules: `diff-triangle2-rasterization`
  @ `42e62aa`, `simple-knn` @ `86710c2`, `eigen` @ `13bd149`.
- **Triangle Splatting** (original): https://github.com/trianglesplatting/triangle-splatting @ `4699df9`. Submodules:
  `diff-triangle-rasterization` @ `6d61f4c`, `simple-knn` @ `86710c2`.

**Environments.** Two separate conda envs, `.envs/tsplus` and `.envs/ts` (git-ignored), built by
`VARIANT=tsplus|ts sbatch slurm/ts_setup.sbatch` as CPU jobs (`mdtp`, 16 CPUs). The sources are copied to
`.envs/<variant>-build/` and compiled there, so `third_party/` gets no build folders.

| | Triangle Splatting+ | Triangle Splatting |
|---|---|---|
| authors' versions | Python 3.11, CUDA 12.6, torch 2.7.1 / torchvision 0.22.1 (README) | Python 3.11, CUDA 12.6, torch 2.4.0 / torchvision 0.19.0 (`requirements.yaml`) |
| **ours** | Python 3.11, **torch 2.6.0+cu124** / torchvision 0.21.0, nvcc 12.4 | Python 3.11, **torch 2.4.0+cu124** / torchvision 0.19.0, nvcc 12.4 |
| why it differs | torch 2.7.x pip wheels need glibc 2.28; 2.6.0 is the newest that installs on glibc 2.17. TS+'s Delaunay CMake refuses an nvcc whose version differs from torch's CUDA (`torch_bindings/CMakeLists.txt`), so nvcc must be 12.4 = the Grid's CUDA 12.4 install | the authors' torch; cu124 instead of the default cu121, so that one nvcc (12.4) serves both envs |
| compiler | gcc 9.3.1 (devtoolset-9 behind module `gnu9/9.1.0`); CentOS 7's default gcc 7.3 is too old for C++17 extensions with torch ≥ 2.4 | same |
| extensions | `diff-triangle2-rasterization`, `simple-knn`, the Delaunay `triangulation` module (CMake, adapted from RadFoam; needs CMake ≥ 3.27, pybind11, TBB: all from pip wheels), pytorch3d @ `5043d15` (pinned in `requirements.txt`; TS+ only imports `knn_points`, `scene/triangle_model.py:30`, and never calls it) | `diff-triangle-rasterization`, `simple-knn` |
| left out | mmcv, mmengine, timm, pygame (`requirements.txt`): used only by segmentation / annotation tools, not by train / render / metrics | open3d: only `mesh.py` (TSDF mesh export) uses it, and no pip wheel installs on glibc 2.17 |
| CUDA arch | `TORCH_CUDA_ARCH_LIST="8.9;9.0"` (L40S, H200) | same |

- **Lmod:** inside batch shells here, `module load` did not change PATH. The jobs therefore put
  `/wsu/el7/gnu9/9.1.0/root/usr/bin` and `/wsu/el7/cuda/12.4/bin` on PATH directly (the paths `module show` prints).
- **Data:** `slurm/get_mipnerf360_garden.sbatch` downloads the official `360_v2.zip`, unpacks only `garden` into
  `data/mipnerf360/garden` (git-ignored) and deletes the zip.
- **Runs:** `VARIANT=tsplus|ts sbatch slurm/ts_garden.sbatch` runs the authors' garden settings
  (`bash_scripts/m360_outdoor/eval_garden.sh` in each repo):
  - TS+: `-i images_4 --eval`;
  - TS: `-i images_4 --eval --max_shapes 5200000 --outdoor`;
  - then `render.py` on the test views, `metrics.py`, and `scripts/ts_stats.py`.

**Results.** Mip-NeRF 360 garden, `images_4`, 30,000 iterations, `--eval` split (every 8th image held out:
24 test views), one NVIDIA L40S (node alh4, driver 550.163). One run each.

| | Triangle Splatting+ (job 43616771) | Triangle Splatting (job 43616715) |
|---|---:|---:|
| PSNR (test) | 25.14 | 27.19 |
| SSIM | 0.779 | 0.863 |
| LPIPS (VGG) | 0.226 | 0.106 |
| paper, garden | not given per scene. Mip-NeRF 360 average (Table 1, arXiv v1): 25.21 / 0.742 / 0.294, ~2M vertices | 27.20 / 0.863 / 0.106 (appendix Tables 3-5, arXiv 2505.19175v1) |
| training wall time | 33.7 min (2,022 s; **includes** the Metric3D normal maps for all 185 images at load) | 58.9 min (3,531 s) |
| test rendering (24 views, incl. loading) | 34 s | 35 s |
| peak GPU memory (nvidia-smi, whole GPU, 1 s sampling) | 22.8 GiB | 20.6 GiB |
| what is stored | indexed mesh: vertices + triangle indices | triangle soup: 3 own vertices per triangle |
| vertices | 2,195,261 stored, 2,194,592 used by some triangle | 13,551,093 (= 3 x triangles; all positions distinct) |
| triangles | 968,728 | 4,517,031 (cap `--max_shapes` 5.2M) |
| average triangles per vertex (3T / used V) | **1.32** | 1.00 (soup, by construction) |

Renders (3 of the 24 test views; rows: ground truth, Triangle Splatting, Triangle Splatting+):
`docs/results/figures/2026-12-06_ts_garden_renders.jpg`. Full outputs: `outputs/ts_garden/{ts_43616715,tsplus_43616771}/`
(git-ignored), each with `stats.json`, `results.json`, test renders and the checkpoint.

**Reading.**
- **Triangle Splatting reproduces its paper** on garden to the second decimal (PSNR 27.19 vs 27.20; SSIM and LPIPS
  equal). That holds even with torch 2.4.0+cu124 and nvcc 12.4 instead of CUDA 12.6, so the Grid build is sound.
- **Triangle Splatting+ is 2.05 dB below Triangle Splatting** (PSNR 25.14 vs 27.19; LPIPS 0.226 vs 0.106). This is
  the expected price of opaque, connected triangles. Its garden score sits at the paper's 360 average (25.21), where
  the outdoor garden would usually score above average, so it may be slightly low. Possible causes:
  - torch 2.6 instead of 2.7.1;
  - Metric3D's main branch at `eb5b6fa` (the authors' Metric3D revision is unknown);
  - xformers absent (Metric3D falls back to plain attention);
  - run-to-run noise.

  One run cannot tell these apart.
- **Speed:** TS+ trains in about half the time of TS here (33.7 vs 58.9 min), even with the normal maps computed first.
  Both papers give 39 min as their Mip-NeRF 360 average: TS+ on an A100; TS on a GPU not stated in the part we read.
- **GPU memory** is similar (21-23 GiB peak on the 46 GB L40S). A 24 GB GPU would be tight for either method.
- **Size:** TS+ needs 2.2M vertices and 0.97M triangles; TS needs 4.5M triangles (13.6M vertex copies). The TS paper's
  FPS table says "Garden (≈2M triangles)"; the authors' own garden script caps at 5.2M, and our run used 4.5M.
- **Connectivity matters for our plan.** TS+ averages only **1.32 triangles per vertex**; a closed manifold mesh has
  about 6 (T ≈ 2V, so 3T/V ≈ 6). TS+ shares vertices, but its garden result is far from a connected surface: mostly
  isolated triangles and small fans left after pruning the Delaunay faces. A MeshFlow mesh with fixed topology would
  be a very different starting point (see section 6).

**Problems met on the way, all fixed in `slurm/ts_setup.sbatch`:**
1. `fvcore` (sdist only, optional for pytorch3d): dropped.
2. gcc 9 + nvcc 12.4 compile error in the Delaunay module (`<sstream>` swap ambiguity): conda-forge gcc 12 as host
   compiler for that module only.
3. TS+ loads Metric3D through torch.hub during training. Metric3D needs mmengine plus mmcv 1.x's `mmcv.utils`:
   - mmcv 1.7.2 installed without compiled ops (pure Python), built with setuptools<70;
   - Metric3D pinned to `eb5b6fa` in the torch.hub cache folder (`ckpt/torch_home/hub/yvanyin_metric3d_main`).

   The first TS+ garden attempt (job 43616766) stopped on the missing `mmengine`; its output folder holds only the
   log.

Side effects to know:
- TS+ writes its normal maps next to the images (`data/mipnerf360/garden/normals_4/`) and reuses them.
- Metric3D's ViT-Large weights and LPIPS's VGG weights download into `ckpt/torch_home/` on first use.

## 6. Where TS+ builds its initial mesh, and where it densifies and prunes

All references are to `third_party/triangle-splatting2` @ `fcde03d`.

**Initial mesh: a 3D Delaunay triangulation of the SfM points.**
- `scene/dataset_readers.py:253-262`: the COLMAP points (`sparse/0/points3D.bin`, converted once to `points3D.ply`)
  become `scene_info.point_cloud`.
- `scene/__init__.py:95`: unless a checkpoint is loaded, `triangles.create_from_pcd(point_cloud, init_opacity,
  set_sigma)`.
- `scene/triangle_model.py:223-276`, `create_from_pcd`:
  - removes duplicate points (rounded to 1e-6, `:226-229`);
  - runs `triangulation.Triangulation(points)` (`:242`), the RadFoam-derived CUDA Delaunay in `src/delaunay`;
  - reorders the points by its permutation (`:243-245`);
  - takes the 4 faces of every tetrahedron (`:250-255`), sorts each face's indices and keeps the unique faces
    (`:259-260`). The start is the **full set of tetrahedral faces** (interior faces included), not a surface;
  - stores the vertices as `nn.Parameter`, the faces as int32 `_triangle_indices` (fixed, not optimised), a per-vertex
    opacity weight, SH colours per vertex, and one global sigma (`:263-276`).

**Training schedule** (`train.py`, defaults in `arguments/__init__.py:80-140`; every default is also a CLI flag,
`arguments/__init__.py:30-47`). Every 500 iterations (`train.py:192`):

1. **Pruning, from iteration 4000 (`start_pruning`), `train.py:194-211`.** A triangle is deleted when:
   - its smallest vertex opacity is ≤ the threshold (`prune_triangles_threshold` 0.235, rising by +0.01 per round
     after 5000, `:263`); or
   - its max-blending importance is ≤ the same threshold; or
   - its image-space size is > `prune_size` (1400).

   The deletion itself is `TriangleModel.prune_triangles` (`scene/triangle_model.py:557`), which drops index rows.
2. **Vertex cleanup, every round, `train.py:213-227`.** Vertices used by no triangle and below the opacity threshold
   are removed (`_prune_vertices`, `scene/triangle_model.py:506`).
3. **Densification, iterations 500 to 13000 (`densify_from_iter`, `densify_until_iter`), every 500,
   `train.py:236-252`.** `add_new_gs` (`scene/triangle_model.py:581-616`):
   - grows the vertex count by 23% (`add_percentage` 1.23), capped at `max_points` (3M);
   - samples triangles by importance (alternating with size after 5000), with tiny triangles excluded, and always
     adds the 100 largest (`splitt_large_triangles`);
   - **splits each chosen triangle 1-to-4 at its edge midpoints** (`_update_params_fast`, `:399`). Midpoints are made
     once per unique edge among the chosen triangles, so two chosen neighbours share them. A neighbour that was not
     chosen keeps the old edge, which leaves a T-junction: the mesh is not kept conforming;
   - deletes the parent triangles (`:614-616`).
4. **Opacity floor, from 5000, `train.py:255-263`.** `update_min_weight` raises the minimum vertex opacity towards
   `final_opacity` by iteration 24000, so the triangles end opaque.
5. **Final clean-up after the loop (always run, no flag), `train.py:276-285`.** Every training view is rendered,
   and triangles whose max blending weight is ≤ 0.5 are deleted.

Not geometry: `start_upsampling` (20000) and iteration 25000 only change the render scaling factor (`train.py:100-103`).

**What starting from a MeshFlow mesh with fixed topology would take** (planning only; nothing is run or changed):
- **Initial mesh:** replace `create_from_pcd` with "vertices + faces from the MeshFlow mesh". This could be an
  adapter in our repo that subclasses or patches `TriangleModel` (third_party stays untouched). The scene also needs
  cameras: COLMAP or NeRF-synthetic format; for our renders, `transforms_*.json` from `gt_cam_poses.npy`.
- **Densification and per-round pruning:** off through flags alone. Use `--densify_until_iter 0` and
  `--start_pruning` > `--iterations`.
- **Vertex cleanup (step 2)** removes nothing while every vertex is used.
- **The final clean-up (step 5) is hard-coded.** It, and any change of `_triangle_indices`, must be blocked in the
  adapter, e.g. by making `prune_triangles` a no-op.
- **Opacity:** the floor schedule (step 4) changes opacities only. For a mesh that should stay opaque, start from
  `final_opacity`.
