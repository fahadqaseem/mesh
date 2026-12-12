#!/bin/bash
#SBATCH --job-name=p2m-testmodel-prep
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Step 0 of the plan of 12 Dec: the single test model, the Objaverse Fire Hydrant 7f9164e6018c4ec7a3585bbf6e6d70df
# (Fahad; pending Prof. Zhong's OK, the Fire extinguisher 8b96ed9d18ee4341b13084658cd64c7e is the backup), with the
# Objaverse GLB's own texture (1024 px) for now. CPU, pyrender + OSMesa (.envs/render):
#   render  scripts/render_views.py --texture maps (the GLB's materials, texture sampled per pixel, not baked), 518 px,
#           yfov 40, radius 3, white background, alpha masks, in the GT normalised frame (Y up, unit sphere):
#             data/scenes_r24/<s>      24 views: three rings of 8 at 20, 50, -10 deg (the rig of 10 Dec)
#             data/scenes_heldout/<s>  8 held-out views: two rings of 4 at 35 and 5 deg, azimuths +10 deg
#           light 2, ambient 0.5, supersample 3, not --preset grid: its light 9 / ambient 0.9 clips a channel on about
#           60% of the hydrant's pixels; light 2 / ambient 0.5 clips none and keeps the texture's mean colour (test of
#           12 Dec on 2 views, outputs/tmp/hydrant_light/)
#   export  scripts/scene_export.py: <scene>/gt_textured/gt.obj (+ gt.mtl, texture) in the normalised frame,
#           cameras.json in both folders, a copy of the OBJ folder in outputs/meshlab/<s>_gt/
#   sheet   outputs/test_model/<s>/views.png: the 24 input views and the 8 held-out views
# Usage: sbatch slurm/test_model_prep.sbatch   (GLB=..., S=<scene name> for the backup model)
cd ~/mesh
mkdir -p logs
GLB=${GLB:-data/objaverse/glbs/000-045/7f9164e6018c4ec7a3585bbf6e6d70df.glb}
S=${S:-objaverse_hydrant_7f9164e6}
LIGHT=${LIGHT:-"--light 2 --ambient 0.5 --supersample 3"}
export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
echo "[job] $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty); $S from $GLB"
set -eo pipefail
t0=$(date +%s)
$PY scripts/render_views.py --mesh $GLB --out data/scenes_r24/$S/images_tex --up y --texture maps --masks $LIGHT \
    --n 8 --elevations 20,50,-10
$PY scripts/render_views.py --mesh $GLB --out data/scenes_heldout/$S/images_tex --up y --texture maps --masks $LIGHT \
    --n 4 --elevations 35,5 --azimuth-offset 10
echo "[time] render $(( $(date +%s) - t0 )) s"
$PY scripts/scene_export.py --scene data/scenes_r24/$S --heldout data/scenes_heldout/$S --meshlab outputs/meshlab/${S}_gt
mkdir -p data/scenes && [ -e data/scenes/$S ] || ln -s "$PWD/data/scenes_r24/$S" data/scenes/$S   # scoring reads data/scenes
mkdir -p outputs/test_model/$S
$PY - data/scenes_r24/$S data/scenes_heldout/$S outputs/test_model/$S/views.png <<'PYEOF'
import sys
from pathlib import Path
from PIL import Image, ImageDraw
r24, held, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ims = [(p, "") for p in sorted((r24 / "images_tex").glob("view_*.png"))] + \
      [(p, "held-out") for p in sorted((held / "images_tex").glob("view_*.png"))]
t, cols = 172, 8
sheet = Image.new("RGB", (cols * t, ((len(ims) + cols - 1) // cols) * (t + 14)), "white")
for k, (p, tag) in enumerate(ims):
    x, y = (k % cols) * t, (k // cols) * (t + 14)
    sheet.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (x, y))
    ImageDraw.Draw(sheet).text((x + 4, y + t), f"{tag} {p.stem}".strip(), fill=(0, 0, 0))
sheet.save(out)
print(f"[sheet] {len(ims)} views -> {out}")
PYEOF
echo "[job] done $(date -Is)"
