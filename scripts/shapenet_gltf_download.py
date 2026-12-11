"""Download a seeded random subset of ShapeNetCore v2 in glTF (Hugging Face ShapeNet/shapenetcore-gltf, pinned) into
<raw>/<synset>/<model id>.gltf, the layout scripts/prep_dataset.py and scripts/shapenet_screen.py read.

Fahad's access was approved for this repo on 11 Dec, not for ShapeNet/ShapeNetCore (the OBJ zips). The repo holds one
self-contained .gltf per model (buffers embedded), in folders named after the category (taxonomy.json maps synsets to
names); its materials are flat base colours (no textures in the files checked), some of them transparent.

Usage (online: a job that does not source slurm/common.sh, whose HF_HUB_OFFLINE=1 keeps every other job offline):
    python scripts/shapenet_gltf_download.py --synsets 03467517,03797390 --per-synset 80 --raw data/shapenet_gltf
Models already present are skipped. --per-synset 0 takes every model of the synset.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

REPO = "ShapeNet/shapenetcore-gltf"
REV = "d3e10fa344251d791219519742fc552a2e2be153"          # last commit on 11 Dec 2026


def folder_of(synset: str, taxonomy: list[dict], folders: set[str]) -> str:
    """The repo folder of a synset: the first of its taxonomy names that is a top-level folder."""
    names = next((t["name"] for t in taxonomy if t["synsetId"] == synset), "")
    hits = [n.strip() for n in names.split(",") if n.strip() in folders]
    if not hits:
        raise SystemExit(f"synset {synset} ({names or 'not in taxonomy.json'}) has no folder in {REPO}")
    return hits[0]


def choose(files: list[str], n: int, rng: np.random.Generator) -> list[str]:
    """n of the files (sorted first, so the choice depends only on the seed and the file list)."""
    files = sorted(files)
    return files if n <= 0 else [files[i] for i in sorted(rng.permutation(len(files))[:n])]


def main() -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--synsets", required=True, help="comma-separated synset ids")
    ap.add_argument("--per-synset", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", default="data/shapenet_gltf")
    args = ap.parse_args()

    raw = Path(args.raw)
    dl = raw / ".download"
    api = HfApi()
    taxonomy = json.loads(Path(hf_hub_download(REPO, "taxonomy.json", repo_type="dataset", revision=REV,
                                               local_dir=dl)).read_text())
    folders = {t.path for t in api.list_repo_tree(REPO, repo_type="dataset", revision=REV) if "." not in t.path}
    rng = np.random.default_rng(args.seed)
    for s in [x for x in args.synsets.split(",") if x]:
        folder = folder_of(s, taxonomy, folders)
        files = [t.path for t in api.list_repo_tree(REPO, path_in_repo=folder, repo_type="dataset", revision=REV)
                 if t.path.endswith(".gltf")]
        take = choose(files, args.per_synset, rng)
        dest = raw / s
        dest.mkdir(parents=True, exist_ok=True)
        todo = [p for p in take if not (dest / Path(p).name).exists()]
        if todo:
            snapshot_download(REPO, repo_type="dataset", revision=REV, allow_patterns=todo, local_dir=dl, max_workers=8)
            for p in todo:
                os.replace(dl / p, dest / Path(p).name)
        print(f"[shapenet_gltf_download] {s} ({folder}): {len(take)} of {len(files)} models -> {dest} "
              f"({len(todo)} downloaded)", flush=True)
    shutil.rmtree(dl, ignore_errors=True)


if __name__ == "__main__":
    main()
