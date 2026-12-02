# Triangle Splatting on the Wayne State Grid

Step-by-step setup for running Triangle Splatting (github.com/trianglesplatting/triangle-splatting) on the Wayne State
Grid until January (Prof. Zhong, 20 Nov). Written 2 Dec 2026. **Nothing here has been run yet.** Lines marked **CHECK**
depend on Grid details I could not confirm from the public docs.

**Sources:**
- Grid: WSU knowledge base, "How to work with GPUs" (services.wayne.edu KB 20212) and "How to use CUDA containers"
  (KB 20378).
- Triangle Splatting:
  - repo commit `4699df9` (24 Nov 2026): `README.md`, `requirements.yaml`, `compile.sh`, `.gitmodules`;
  - the authors' own SLURM script `bash_scripts/m360_outdoor/eval_garden.sh`;
  - requirements summary: `docs/results/2026-12-01_zhong_answers.md` section 5.

## What the Grid provides (from the WSU KB)

| item | value |
|---|---|
| Scheduler | SLURM. GPU jobs use the **QOS** `gpu` (`-q gpu`), not a partition, plus `--gres=gpu:N` |
| GPU types | Selected with `--constraint=`. **L40S** (`l40s`, 48 GB, nodes alh1-6), **H200** (`h200`, 141 GB, msa1-4), **V100** (`v100`, 16 GB, rom1 and voh1,3-8) |
| Free GPUs | `freenodes -g gpu` |
| CUDA | modules `cuda` and `nvhpc` (`module spider cuda`); also Apptainer containers `/wsu/el7/containers/cuda/cuda-{12.9,13.0,13.2.1}.sif` (`module load apptainer`, `apptainer exec --nv ...`) |
| Helpers | `igpu` (interactive GPU shell), `qme` (your jobs) |
| Help | hpc@wayne.edu |

**Which GPU:** use an **L40S**.
- The authors' garden run keeps up to 5.2M triangles (`--max_shapes 5200000`) and asks SLURM for 30 GB of host memory
  per GPU. A 16 GB V100 may run out of memory on garden.
- H200 also works, but there are only 4 nodes.
- Compute capabilities: V100 sm_70, L40S sm_89, H200 sm_90.

## Plan

1. Install a private conda (micromamba) and create the authors' environment, which brings its own CUDA 12.6 toolkit.
2. Build the two CUDA extensions in an interactive GPU session.
3. Download Mip-NeRF 360 garden on the login node.
4. Submit one batch job: train, render the test views, compute metrics, export the `.off` triangle soup.

## Step 0: check the login node (5 minutes)

```bash
ssh <your_accessID>@<grid login host>                 # CHECK: login host name in the WSU Grid docs
cat /etc/os-release | head -3                         # which OS (the container paths say "el7")
ldd --version | head -1                               # glibc version
gcc --version | head -1                               # system compiler
module spider cuda                                    # which CUDA modules exist (12.6 would be ideal)
module spider gcc                                     # newer compilers, if the system gcc is old
df -h ~ ; quota -s 2>/dev/null                        # CHECK: home quota; use a larger work/scratch area if home is small
```

**What to look for:**
- **glibc:** if it is **2.17** (CentOS/RHEL 7), the `open3d` pip wheel will not install. The fix is in step 2.
  PyTorch 2.4.0 itself is fine on glibc 2.17.
- **gcc:** PyTorch 2.4 extensions need **gcc 9 or newer** (C++17). If the system gcc is 4.8 (EL7), the conda compilers
  in step 2 solve it.
- **Space:** about **35 GB** in total:
  - conda environment with the CUDA toolkit: about 12 GB;
  - Mip-NeRF 360 zip: about 12 GB, or about 2.5 GB once only garden is unpacked;
  - one trained model: about 1-2 GB.

Pick a work directory with that much room and use it everywhere below:

```bash
export TS_ROOT=<a directory with ~35 GB free>          # CHECK: e.g. your group or scratch space on the Grid
mkdir -p $TS_ROOT && cd $TS_ROOT
```

## Step 1: micromamba (user install, no admin)

The authors use micromamba (`README.md`: `micromamba create -f requirements.yaml`). Run on the login node:

```bash
cd $TS_ROOT
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
# answer the prompts: binary in ~/.local/bin, prefix  $TS_ROOT/micromamba  (keep the envs out of a small home)
source ~/.bashrc
micromamba --version
```

If the Grid has an Anaconda or Miniconda module (`module spider anaconda`, `module spider miniconda`), conda works the
same way. Replace `micromamba` by `conda` below.

## Step 2: code and environment (login node)

```bash
cd $TS_ROOT
git clone --recursive https://github.com/trianglesplatting/triangle-splatting
cd triangle-splatting
git checkout 4699df9                                   # the commit we checked; keeps results reproducible
git submodule update --init --recursive                # diff-triangle-rasterization (GitHub) + simple-knn (gitlab.inria.fr)
ls submodules/diff-triangle-rasterization/setup.py submodules/simple-knn/setup.py   # both must exist
```

If `simple-knn` fails to clone (gitlab.inria.fr can be slow or blocked), rerun the `git submodule update` line. A
shallow clone failed for me once on that submodule; a normal clone is safer.

`requirements.yaml` installs:
- from conda: `cuda=12.6` (nvidia channel; includes `nvcc` 12.6) and `python=3.11`;
- from pip: `torch==2.4.0`, `torchvision==0.19.0`, `tqdm`, `plyfile`, `open3d`, `lpips`, `mediapy`, `opencv-python`.

```bash
micromamba create -y -f requirements.yaml              # env name: triangle_splatting
micromamba activate triangle_splatting
which nvcc && nvcc --version | tail -2                 # must be the env's nvcc, release 12.6
python -c "import torch; print(torch.__version__, torch.version.cuda)"   # 2.4.0, 12.1 (see note)
```

**Note on CUDA versions.** `pip install torch==2.4.0` gives the default wheel, built with CUDA **12.1**. Building the
extensions with nvcc **12.6** is fine: PyTorch only requires the same major version (12) and at most prints a warning.
If you want the two to match more closely, reinstall torch from the cu124 index:

```bash
pip install --force-reinstall torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
```

**Only if step 0 showed glibc 2.17 or gcc < 9:**
- If `micromamba create` failed on `open3d`: delete the `- open3d` line from `requirements.yaml` and create the env
  again. open3d is only used by `mesh.py` (TSDF mesh extraction), not by training, rendering, metrics or `create_off.py`.
- Install a modern compiler into the env (conda-forge). Activating the env then sets `CC` / `CXX`:

```bash
micromamba install -y -n triangle_splatting -c conda-forge gcc_linux-64=12 gxx_linux-64=12
micromamba deactivate && micromamba activate triangle_splatting
$CXX --version | head -1                               # 12.x
```

Do **not** also `module load cuda` while this env is active: two CUDA toolkits on the path confuse the build.

## Step 3: build the CUDA extensions (interactive GPU session)

Build on a GPU node, so you can test right away. Setting all three architectures lets the same build run on V100, L40S
and H200.

```bash
srun -q gpu -n 1 -c 8 --mem=16G --gres=gpu:1 --constraint=l40s -t 1:00:00 --pty bash
# (or: igpu)
nvidia-smi                                             # shows the L40S and the driver's CUDA version (must be >= 12.4)
source ~/.bashrc
micromamba activate triangle_splatting
cd $TS_ROOT/triangle-splatting

export CUDA_HOME=$CONDA_PREFIX
export TORCH_CUDA_ARCH_LIST="7.0;8.9;9.0"
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH            # conda's CUDA headers
export LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:$LIBRARY_PATH
export MAX_JOBS=8

bash compile.sh                                        # builds submodules/diff-triangle-rasterization (pip install .)
cd submodules/simple-knn && pip install . && cd ../..

python - <<'EOF'
import torch, diff_triangle_rasterization, simple_knn._C
print("torch", torch.__version__, "cuda ok:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
EOF
exit                                                   # leave the GPU node
```

All three imports must succeed and `cuda ok: True` must print. If the build fails, see **Troubleshooting** below.

## Step 4: Mip-NeRF 360 garden (login node)

The scene is in COLMAP format (`images`, `images_2`, `images_4`, `images_8`, `sparse/0`). Triangle Splatting reads
COLMAP directly (`scene/__init__.py:54-55`), so no conversion is needed. Download on the login node, because compute
nodes may have no internet (**CHECK**).

```bash
mkdir -p $TS_ROOT/data && cd $TS_ROOT/data
wget http://storage.googleapis.com/gresearch/refraw360/360_v2.zip     # ~12 GB, all 7 scenes of Mip-NeRF 360
unzip 360_v2.zip 'garden/*' -d mipnerf360                            # unpack only garden
ls mipnerf360/garden                                                  # images images_2 images_4 images_8 poses_bounds.npy sparse
rm 360_v2.zip                                                         # optional, frees ~12 GB
```

## Step 5: the batch job

Adapted from the authors' `bash_scripts/m360_outdoor/eval_garden.sh`:
- Their partition and `--gpus` lines are replaced by the Grid's `-q gpu --gres=gpu:1 --constraint=l40s`.
- Their training flags are kept: `-i images_4 --eval --max_shapes 5200000 --outdoor --quiet`.
- They give 55 minutes and 30 GB of host memory per GPU; this asks for 4 h and 32 GB, to be safe on a first run.

Create the script on the Grid:

```bash
mkdir -p $TS_ROOT/jobs $TS_ROOT/logs $TS_ROOT/models
cat > $TS_ROOT/jobs/ts_garden.sbatch <<'EOF'
#!/bin/bash
#SBATCH --job-name=ts_garden
#SBATCH -q gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -t 04:00:00
#SBATCH -o logs/ts_garden_%j.out
#SBATCH -e logs/ts_garden_%j.err

set -euo pipefail
: "${TS_ROOT:?set TS_ROOT before sbatch}"
cd $TS_ROOT/triangle-splatting

eval "$(micromamba shell hook --shell bash)"
micromamba activate triangle_splatting
export CUDA_HOME=$CONDA_PREFIX

SCENE=$TS_ROOT/data/mipnerf360/garden
OUT=$TS_ROOT/models/garden_$SLURM_JOB_ID

echo "node $(hostname)  job $SLURM_JOB_ID  start $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. train (30,000 iterations, the authors' garden settings)
python train.py -s $SCENE -i images_4 -m $OUT --eval --max_shapes 5200000 --outdoor --quiet

# 2. render the held-out test views (every 8th image, --eval split)
python render.py --iteration 30000 -s $SCENE -m $OUT --eval --skip_train --quiet

# 3. PSNR / SSIM / LPIPS on the test views -> $OUT/results.json
python metrics.py -m $OUT

# 4. triangle soup for inspection (CPU only; also runs on the Mac)
python create_off.py --checkpoint_path $OUT/point_cloud/iteration_30000/point_cloud_state_dict.pt \
                     --output_name $OUT/garden_triangles.off

echo "done $(date)"
nvidia-smi --query-gpu=memory.used --format=csv || true
EOF
```

Submit and watch it:

```bash
cd $TS_ROOT
export TS_ROOT                                         # sbatch passes the environment to the job by default
sbatch jobs/ts_garden.sbatch
qme                                                    # or: squeue -u $USER
tail -f logs/ts_garden_<jobid>.out
```

**What success looks like:**
- `models/garden_<jobid>/` contains:
  - `point_cloud/iteration_30000/point_cloud_state_dict.pt`;
  - `test/ours_30000/renders/*.png` (with `gt/` next to it);
  - `results.json`;
  - `garden_triangles.off`.
- `results.json` holds PSNR / SSIM / LPIPS for the garden test views. Compare them with the garden row of the paper's
  Mip-NeRF 360 table (3DV 2026). They should be close, not identical, because training is not bit-reproducible.
- Record in `docs/experiments.md`: run time, GPU type, peak GPU memory and the three metrics.

**Not part of the demo:**
- `train_game_engine.py` (README "Game engine") makes the triangles opaque before export. That is the version to use
  later, when we want a usable triangle mesh rather than a render.
- `mesh.py` (TSDF mesh from rendered depth) needs `open3d`.

## Step 6: bring results back to the Mac

Copy only small files. They go to `outputs/` (gitignored), never into the repo.

```bash
# on the Mac
mkdir -p outputs/grid_ts_garden
rsync -av "<your_accessID>@<grid login host>:$TS_ROOT/models/garden_<jobid>/results.json" outputs/grid_ts_garden/
rsync -av "<your_accessID>@<grid login host>:$TS_ROOT/models/garden_<jobid>/test/ours_30000/renders/0000*.png" outputs/grid_ts_garden/
```

The `.off` file holds millions of triangles. Don't copy it to the Mac; inspect it on the Grid, or subsample it there
first.

## Troubleshooting

| symptom | fix |
|---|---|
| `nvcc fatal: Unsupported gpu architecture 'compute_XX'` | `TORCH_CUDA_ARCH_LIST` must only list 7.0, 8.9, 9.0 (nvcc 12.6 supports all three) |
| `cuda_runtime.h: No such file or directory` / `cannot find -lcudart` | the `CPATH` / `LIBRARY_PATH` exports of step 3; check `ls $CONDA_PREFIX/targets/x86_64-linux/include/cuda_runtime.h` |
| `error: #error -- unsupported GNU version` or C++17 errors | old system gcc: install the conda gcc/gxx 12 (step 2) and reactivate the env |
| `The detected CUDA version (12.6) mismatches the version that was used to compile PyTorch (12.1)` as an **error** | only the major version must match; reinstall torch from the cu124 index (step 2) |
| `torch.cuda.is_available()` is False | you are on the login node, or the node driver is older than the wheel's CUDA; check `nvidia-smi` on a `-q gpu` node |
| `CUDA out of memory` during training | use `--constraint=h200`, or lower `--max_shapes` (e.g. 3000000) and note it in the log |
| `simple-knn` folder empty | `git submodule update --init --recursive` again (gitlab.inria.fr) |
| everything on the host fails (old OS) | Plan B: build and run inside the Grid's CUDA container: `module load apptainer`, then `apptainer exec --nv /wsu/el7/containers/cuda/cuda-12.9.sif bash`, and inside it create the micromamba env the same way (nvcc 12.9 instead of 12.6 is still major version 12). Ask hpc@wayne.edu if the container lacks a compiler. |

## After the demo: our shapes (not yet; for planning)

Triangle Splatting also reads the Blender / NeRF-synthetic format: `transforms_train.json` and `transforms_test.json`
with `camera_angle_x` and per-frame camera-to-world matrices, plus an optional `points3d.ply` of initial points
(`scene/dataset_readers.py:190-257`). Our scenes already fit that format without COLMAP:
- `data/scenes/<s>/gt_cam_poses.npy` holds OpenGL camera-to-world matrices, the same convention as NeRF synthetic;
- `camera_angle_x` = 40° (square 518 px images, so yfov = xfov);
- our renders have a white background, so pass `--white_background` (`arguments/__init__.py:65`, default False). The
  RGBA reader composites the alpha against it (`dataset_readers.py:213-215`).

As agreed on 20 Nov, Triangle Splatting comes **after MeshFlow**: the proposed contribution. The likely initialisation
is the MeshFlow mesh or our dense TSDF points (as `points3d.ply`) instead of 100k random points; to confirm with
Prof. Zhong before any runs. A small converter (`scripts/to_nerf_synthetic.py`) will be written then; it is not part of
this setup.
