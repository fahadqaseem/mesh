"""Make test scenes (multi-view renders + GT) from ShapeNetCore v2 or Toys4K, like the Thingi10K scenes.

Usage:
    python scripts/prep_dataset.py --dataset shapenet --root data/shapenet_raw [--n 3] [--seed 0] [--list-only]
    python scripts/prep_dataset.py --dataset toys4k --root data/toys4k_raw/toys4k_obj_files [--n 3] [--seed 0]
    python scripts/prep_dataset.py --dataset shapenet --root data/shapenet_raw --ids outputs/shapenet_screen/pick.txt
(--ids: explicit <category>/<model id> list, e.g. from scripts/shapenet_screen.py; ShapeNet objects that are rendered
are appended to configs/eval_exclusion_shapenet.txt, which MeshFlow training must drop.)
Picks n models at random (seeded; one per category first, so the pick spans categories), writes the list to
configs/<dataset>_shapes.txt and renders each one with scripts/render_views.py (one process per shape) into
data/scenes/<dataset>_<category>_<id>/images_tex: 16 views (two rings of 8, 20° and 50°), 518 px, white background,
plus gt_normalized.ply, gt_cam_poses.npy and gt_transform.json (same rig and frame conventions as Thingi10K).

Layouts and access (neither dataset is downloaded by this script; both are gated):
- ShapeNetCore v2: <root>/<synset>/<model_id>/models/model_normalized.obj (+ .mtl, ../images/*). Y-up already
  (--up y). Rendered with its own materials and UV textures (--texture original). Access: accept the terms at
  https://huggingface.co/datasets/ShapeNet/ShapeNetCore (per-synset zips), then
  `hf download ShapeNet/ShapeNetCore <synset>.zip --repo-type dataset --local-dir data/shapenet_raw` and unzip.
  The glTF copy (https://huggingface.co/datasets/ShapeNet/shapenetcore-gltf, the access granted on 11 Dec) is read
  from <root>/<synset>/<model_id>.gltf (scripts/shapenet_gltf_download.py); its materials are flat base colours.
- Toys4K: OBJ files without materials (toys4k_obj_files.zip, after the access form at
  https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k). Any *.obj under <root> counts; the category is the
  first folder below <root> and the id the file's parent folder. Blender OBJ exports are Y-up (--up y). No
  materials, so the procedural texture is used (--texture procedural), as for Thingi10K.
Both are messier than our Thingi10K picks (not watertight, inner faces, several parts): the script prints faces,
parts and watertightness per model so bad picks can be swapped. Light: pyrender only (no VGGT, no MeshFlow).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh


def find_models(dataset: str, root: Path) -> list[tuple[str, str, Path]]:
    """(category, model id, path) for every model under root, sorted."""
    out = []
    if dataset == "shapenet":
        for p in sorted(root.glob("*/*/models/model_normalized.obj")):         # ShapeNetCore v2 OBJ zips
            out.append((p.parents[2].name, p.parents[1].name, p))
        for p in sorted(root.glob("*/*.gltf")):                                 # glTF copy (shapenet_gltf_download.py)
            out.append((p.parent.name, p.stem, p))
    else:
        for p in sorted(root.rglob("*.obj")):
            rel = p.relative_to(root).parts
            out.append((rel[0] if len(rel) > 1 else "misc", p.parent.name if len(rel) > 1 else p.stem, p))
    return out


def pick(models: list[tuple[str, str, Path]], n: int, seed: int) -> list[tuple[str, str, Path]]:
    """n models, seeded: shuffle the categories, take one random model from each in turn until n are chosen."""
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list] = {}
    for m in models:
        by_cat.setdefault(m[0], []).append(m)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    for c in cats:
        rng.shuffle(by_cat[c])
    chosen, i = [], 0
    while len(chosen) < min(n, len(models)):
        c = cats[i % len(cats)]
        if by_cat[c]:
            chosen.append(by_cat[c].pop())
        i += 1
    return chosen


def scene_name(dataset: str, cat: str, mid: str) -> str:
    safe = lambda s: re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")
    return f"{dataset}_{safe(cat)}_{safe(mid)[:16]}"


def describe(path: Path) -> str:
    m = trimesh.load(path, force="mesh")
    parts = len(trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1))
    return f"{len(m.faces):,} faces, {parts} parts, watertight={m.is_watertight}"


def add_exclusions(path: Path, ids: list[str]) -> list[str]:
    """Append ShapeNet <synset>/<model id> entries to the evaluation exclusion list (kept sorted, no duplicates);
    returns the entries that were new."""
    head = ("# ShapeNet objects used for evaluation (<synset>/<model id>). They never enter MeshFlow training: the data\n"
            "# loader drops these IDs from every split (docs/meshflow_training_plan.md; Fahad, 10 Dec). Append only.\n")
    old = [s.strip() for s in path.read_text().splitlines()] if path.exists() else []
    have = {s for s in old if s and not s.startswith("#")}
    new = [s for s in ids if s not in have]
    if new or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(head + "".join(f"{s}\n" for s in sorted(have | set(new))))
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["shapenet", "toys4k"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-only", action="store_true", help="write the list, do not render")
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--ids", default="",
                    help="explicit models instead of the random pick: a file of <category>/<model id> lines "
                         "(e.g. the pick.txt of scripts/shapenet_screen.py) or a comma-separated list")
    ap.add_argument("--exclusion-list", default="configs/eval_exclusion_shapenet.txt",
                    help="ShapeNet evaluation objects are appended here; MeshFlow training drops every ID listed "
                         "(docs/meshflow_training_plan.md, Fahad 10 Dec)")
    ap.add_argument("--list-file", default="", help="where the list of chosen models goes (configs/<dataset>_shapes.txt)")
    ap.add_argument("--render-args", default="",
                    help='extra flags for scripts/render_views.py, e.g. "--preset grid --masks --n 8 --elevations 20,50,-10"')
    args = ap.parse_args()

    models = find_models(args.dataset, Path(args.root))
    if not models:
        raise SystemExit(f"no {args.dataset} models under {args.root} (see the layout in this script's docstring)")
    if args.ids:
        src = Path(args.ids)
        ids = [s.strip() for s in (src.read_text().splitlines() if src.is_file() else args.ids.split(","))]
        ids = [s for s in ids if s and not s.startswith("#")]
        by_id = {f"{c}/{i}": (c, i, p) for c, i, p in models}
        missing = [s for s in ids if s not in by_id]
        if missing:
            raise SystemExit(f"not under {args.root}: {', '.join(missing)}")
        chosen = [by_id[s] for s in ids]
    else:
        chosen = pick(models, args.n, args.seed)
    lst = Path(args.list_file or f"configs/{args.dataset}_shapes.txt")
    lst.write_text("".join(f"{scene_name(args.dataset, c, i)}\t{p}\n" for c, i, p in chosen))
    print(f"[prep] {len(models):,} models in {len({m[0] for m in models})} categories; picked {len(chosen)} -> {lst}")
    if args.dataset == "shapenet" and not args.list_only:
        add_exclusions(Path(args.exclusion_list), [f"{c}/{i}" for c, i, _ in chosen])
    # ShapeNet: own materials, and faces drawn two-sided (inconsistent winding would show holes; render_views.two_sided)
    flags = ["--up", "y", "--texture", "original", "--two-sided"] if args.dataset == "shapenet" else \
        ["--up", "y", "--texture", "procedural"]
    for c, i, p in chosen:
        name = scene_name(args.dataset, c, i)
        print(f"[prep] {name}: {describe(p)}")
        if args.list_only:
            continue
        cmd = [sys.executable, "scripts/render_views.py", "--mesh", str(p),
               "--out", f"{args.scenes}/{name}/images_tex", *flags, *args.render_args.split()]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
