# photo2mesh

Multi-view photos → point cloud (VGGT) → lightweight, high-fidelity mesh (CVPR 2026 MeshFlow now, HD-PEA later).
PhD project with Prof. Zichun Zhong, Wayne State University.

```
photos ──VGGT──▶ points + normals + colours ──mesher──▶ mesh ──▶ metrics (Chamfer, NC, F1, #verts)
                 (scripts/run_points.py)     (scripts/run_mesh.py)   (scripts/evaluate.py)
```

## Setup (Wayne State Grid, main machine since 2026-12-06)

Grid nodes run CentOS 7 (glibc 2.17): torch 2.6.0+cu124 from pip, Open3D 0.20.0 from conda-forge.
Details and reasons: `docs/results/2026-12-06_grid_setup.md`. Never run heavy work on the VS Code node: use `sbatch`.

```bash
cd ~/mesh
git clone https://github.com/facebookresearch/vggt.git third_party/vggt            # a288dd0
git clone https://github.com/facebookresearch/meshflow.git third_party/meshflow    # 55f56f6
sbatch slurm/setup_env.sbatch          # CPU job: builds the conda env ~/mesh/.envs/p2m (own cache), runs pytest
# checkpoints (MeshFlow is gated: request access at huggingface.co/facebook/meshflow; token in ~/.cache/huggingface)
.envs/p2m/bin/hf download facebook/VGGT-1B config.json model.safetensors --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 --local-dir ckpt/vggt
.envs/p2m/bin/hf download facebook/meshflow --revision 9249a90e4997e105e533d6f502453fa3b344676f --local-dir ckpt/meshflow
sbatch slurm/check_gpu.sbatch          # L40S smoke test: VGGT on example photos + MeshFlow on a sphere
```

GPU jobs: `-p galhp -q gpu --gres=gpu:nvidia_l40s:1` (backup: `-p gmsap --gres=gpu:nvidia_h200:1`). Every job sources
`slurm/common.sh`. Device: config `device` (default `cuda`) or `P2M_DEVICE=cpu` for CPU-only checks.

## Setup (Mac, legacy: decks and notes only since 2026-12-06)

```bash
cd "/Users/fahad/Downloads/To keep/2026/11 Nov/mesh"
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # should pass with no GPU

# heavy parts (VGGT + MeshFlow)
pip install -e ".[gpu,render]"
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
pip install -e third_party/vggt
git clone https://github.com/facebookresearch/meshflow.git third_party/meshflow
pip install diffusers einops omegaconf   # MeshFlow's own requirements.txt pins CUDA torch 2.8; skip it on the Mac
pip install -e ".[analysis]"             # Open3D (TSDF fusion, ray casting) + matplotlib; on macOS also: brew install libusb
# weights are gated: request access at huggingface.co/facebook/meshflow first, then
hf auth login
hf download facebook/meshflow --local-dir ckpt/meshflow   # files land in ckpt/meshflow/meshflow/
```

VGGT weights: `hf download facebook/VGGT-1B config.json model.safetensors --local-dir ckpt/vggt` (about 5 GB).

The MPS / hybrid device paths were removed on 2026-12-06; on the Mac, set `P2M_DEVICE=cpu` (slow) if needed.

## Run

```bash
# 1. make a test scene from a known mesh
python scripts/render_views.py --mesh data/gt/bunny.obj --out data/scenes/bunny/images --n 12
# 2. whole pipeline
python scripts/run_pipeline.py --images data/scenes/bunny/images --run bunny_v1 --gt data/gt/bunny.obj
```

Outputs land in `outputs/<run>/{points,mesh,eval}/`.

## Layout

```
src/photo2mesh/
  points/   VGGT wrapper, filtering, normals
  mesh/     swappable meshers (meshflow_cvpr, hdpea)
  eval/     metrics
  io.py     PLY / mesh read-write
scripts/    one script per stage + run_pipeline.py
configs/    default.yaml
docs/       experiments.md (log), decisions.md, related_work.md
.claude/    slash commands: /weekly-update, /log-run
```

## Working with Claude Code

Open the folder in VS Code, start Claude Code in the terminal (`claude`). It reads `CLAUDE.md`
first, so it knows the goal, the decisions and the conventions. Useful:
- `/log-run bunny_v1` after a run
- `/weekly-update` on Thursday before the Friday meeting

## Moving to the lab GPU

```bash
git clone git@github.com:<you>/photo2mesh.git && cd photo2mesh
# repeat Setup (venv, third_party, ckpt); data/ and outputs/ are not in git, copy with rsync if needed
```
