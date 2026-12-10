# CLAUDE.md: photo2mesh

Read this first in every session. It is the project brief for Claude Code.

## The project

**Goal:** an end-to-end pipeline from ordinary multi-view **photos** to a **lightweight, high-fidelity mesh** that carries both **geometry and texture (colour)**, ending in an **anisotropic** mesh (dense where the shape needs it, sparse elsewhere) for accuracy-critical uses: simulation, CAD, 3D printing, autonomous driving.

- **Owner:** Fahad Qaseem Khawar (Wayne State University)
- **Advisor:** Prof. Zichun Zhong (Wayne State, geometric modeling and neural 3D)
- **Weekly meeting:** Fridays, 1 pm

## Pipeline

```
multi-view photos
  → [points]  VGGT (or COLMAP + 3DGS): cameras, depth, dense point cloud
  → [bridge]  filter + normals + colour: clean dense points with oriented normals and RGB
  → [mesh]    swappable mesher:
                • CVPR 2026 MeshFlow (now: validates the pipeline; artist-style mesh)
                • HD-PEA, Hongbo Li / Zhong lab (later: anisotropic, high fidelity)
  → [loop]    render the mesh back with colour, compare with the input photos (open problem)
```

## Decisions so far (from meetings with Prof. Zhong)

1. **Priority 1:** get the pipeline working end to end with **VGGT + CVPR MeshFlow** (both have public code). Small data first (Thingi10K renders), then scale up.
2. Use the **CVPR 2026 MeshFlow** (facebookresearch/meshflow; point cloud in). Not the SIGGRAPH 2026 MeshFlow (starts from noise, no input condition).
3. **The image-to-points stage is not our contribution.** Use the state of the art (VGGT). The research is in the mesh: anisotropic, high fidelity, geometry + texture.
4. **HD-PEA** (input: 6 values per point, xyz + normal) is plugged in once its code is shared. It is not public yet.
5. Try **Gaussian centres vs interpolated points** as the point input, and compare.
6. **Priority 2:** a closed loop that renders the mesh back **with colour** and compares with the photos.
7. **Priority 3 (after January):** a flow-matching / generative model for the anisotropic mesh stage.
8. Keep components **modular and swappable** (the "chair" argument), but be ready to defend why two components beat one unified model (reviewers will ask). Ablations of each stage support this.

## Repo map

- `src/photo2mesh/points/`: VGGT wrapper, point filtering, normal estimation
- `src/photo2mesh/mesh/`: `Mesher` interface plus adapters (`meshflow_cvpr.py`, `hdpea.py` stub)
- `src/photo2mesh/eval/`: metrics (Chamfer, normal consistency, F1, vertex count)
- `src/photo2mesh/io.py`: PLY read/write with normals and colours
- `scripts/`: command-line steps (render views, points, mesh, evaluate, full pipeline)
- `configs/default.yaml`: all tunable settings
- `docs/`: `experiments.md` (log every run), `decisions.md`, `related_work.md`
- `third_party/`: external repos cloned here (gitignored; never edit them)

## Conventions

- **Compute (since 2026-12-06):**
  - The **Wayne State Grid** is the main machine and the only working machine (repo at `~/mesh`). The MacBook is only for
    decks and notes: no runs there (disk nearly full).
  - Heavy work (VGGT, MeshFlow, Triangle Splatting, builds) runs as **Slurm jobs**, never on the VS Code login node.
    GPU jobs: `--partition=galhp --qos=gpu --gres=gpu:nvidia_l40s:1`; CPU jobs and env builds: `--partition=mdtp
    --exclude=mdt25 --qos=primary` (mdt25, the VS Code node, is itself in mdtp and Slurm does place jobs there). Jobs
    source `slurm/common.sh`; logs go to `logs/`.
  - Envs are conda prefixes in `.envs/` (pipeline `.envs/p2m`, Triangle Splatting `.envs/tsplus`, `.envs/ts`), built
    by `slurm/setup_env.sbatch` / `slurm/ts_setup.sbatch`. Keep this project separate from other projects in the home
    folder (own envs, own folder).
  - Device is configurable, default `cuda` (`src/photo2mesh/device.py`); never hard-code `cuda` in library code.
  - glibc 2.17: torch <= 2.6 wheels, Open3D from conda-forge, and open3d must load before torch/trimesh (the env's
    sitecustomize does it). Details: `docs/results/2026-12-06_grid_setup.md`.
  - Lab GPU workstation from January.
- **Never modify `third_party/`.** Wrap external code in adapters under `src/photo2mesh/mesh/` or `points/`.
- **Every stage reads and writes files** (`.ply`, `.npz`, `.json`) under `outputs/<run_name>/<stage>/`, so any stage can be swapped or rerun alone.
- **Log every experiment** in `docs/experiments.md`: date, command, config, data, result numbers, one-line takeaway.
- **Same metrics as HD-PEA:** Chamfer distance, normal consistency, F1, vertex count, runtime. That way results compare directly with the lab's numbers.
- **Keep it simple:** small functions, type hints, docstrings on public functions, tests for anything numeric (`pytest`).
- Don't commit data, checkpoints or outputs (see `.gitignore`).

## Current task

See `docs/experiments.md` → "Next up". Update it at the end of every session.

## Working rules: git and logging (read every session)

Fahad does strategy in a separate claude.ai chat that reads this folder directly. Keep the files below
current so that chat always sees the real state without being told.

**Git**
- Commit after every meaningful step (a fix, a new script, a finished run, a log update). Small commits, clear messages.
- The Grid is the only working machine (since 2026-12-06). Commit routine work directly to main and push to
  origin main after each commit (or at least at the end of every work block). Never leave a session with unpushed work.
- Use a branch only for risky experiments (e.g. large refactors, env rebuilds, changes that could break the
  pipeline); push the branch, and merge into main only after Fahad approves.
- Never commit data/, outputs/, ckpt/, third_party/, .venv/ or any weights (already in .gitignore). Check `git status` before committing.
- Never force push or rewrite history.

**Logs**
- docs/experiments.md: one entry per run (template inside), newest on top. Keep "Next up" accurate.
- docs/status.md: a short snapshot, rewritten (not appended) at the end of every work block:
  date, what works, what is blocked and why, current numbers, next 3 steps, open questions for Fahad or Prof. Zhong.
- docs/decisions.md: add a row whenever a direction is chosen (by Fahad, Prof. Zhong, or a result that forces it).
- If a strategy question comes up that Fahad should decide, write it under "Open questions" in status.md and
  carry on with the safest option instead of stopping.

## Grid rules (replace the Mac memory rules of 2026-11-07, which no longer apply)

- Never run heavy jobs on the VS Code node (mdt25): only editing, git, and small CPU checks (seconds, little memory).
- Checkpoints, data and outputs live in the git-ignored `ckpt/`, `data/`, `outputs/` under `~/mesh` (4 TB home quota;
  no scratch needed). Hugging Face runs offline from `ckpt/` (`HF_HUB_OFFLINE=1` in `slurm/common.sh`).
- Pin external code and weights to commits (third_party repos, Hugging Face revisions, torch.hub clones).
- Mac reference outputs for comparison are in `outputs/mac_ref/`; the Grid reproduces them (set B, 2026-12-06).
