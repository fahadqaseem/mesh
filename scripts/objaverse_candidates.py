"""Shortlist Objaverse (1.0, Sketchfab) objects as the single test model (task 4 of the plan after the meeting of
11 Dec), from the metadata alone (data/objaverse: the 160 metadata shards, lvis-annotations.json.gz,
object-paths.json.gz of allenai/objaverse at d77892b; no object files).

The rule is fixed before any candidate is looked at:
- a single object: in Objaverse-LVIS (each of its 46k objects carries one LVIS category);
- licence CC-BY or CC0 (usable in a paper with credit); not age restricted; no animation;
- real textures: the GLB archive has at least one texture of at least 2048 px, and the model's tags, name or
  description name a capture method (photogrammetry, scan, RealityCapture, Metashape, Polycam, ...), so that the
  texture comes from photos of the same geometry; no low-poly, stylised or hand-painted tags;
- medium complexity: 20k to 300k faces in the GLB, GLB at most 60 MB;
- ranked: staff picks first, then likes.
Writes outputs/objaverse/candidates.json (top --top, default 80) and prints a table.

    python scripts/objaverse_candidates.py [--top 80]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

D = Path("data/objaverse")
SCAN = re.compile(r"photogrammetr|3d[-_ ]?scan|\bscan(ned|s|ning)?\b|realitycapture|reality[-_ ]capture|metashape|"
                  r"agisoft|photoscan|polycam|scaniverse|artec|lidar|meshroom|zephyr|kiri[-_ ]?engine|qlone|"
                  r"capturing[-_ ]?reality|trnio|display\.land", re.I)
BAD = re.compile(r"low[-_ ]?poly|stylized|stylised|cartoon|\btoon\b|hand[-_ ]?painted|voxel|pixel[-_ ]?art", re.I)


def thumb(a: dict, target: int = 720) -> str | None:
    """URL of the thumbnail closest to `target` px wide."""
    imgs = (a.get("thumbnails") or {}).get("images") or []
    if not imgs:
        return None
    return min(imgs, key=lambda i: abs((i.get("width") or 0) - target)).get("url")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--out", type=Path, default=Path("outputs/objaverse/candidates.json"))
    args = ap.parse_args()
    lvis = json.load(gzip.open(D / "lvis-annotations.json.gz"))
    cat = {u: c for c, us in lvis.items() for u in us}
    paths = json.load(gzip.open(D / "object-paths.json.gz"))
    counts = {"objects": 0, "lvis": 0, "licence": 0, "texture": 0, "faces_size": 0, "scan_tags": 0, "not_bad": 0}
    keep = []
    for shard in sorted((D / "metadata").glob("*.json.gz")):
        for uid, a in json.load(gzip.open(shard)).items():
            counts["objects"] += 1
            if uid not in cat:
                continue
            counts["lvis"] += 1
            if a.get("license") not in ("by", "cc0") or a.get("isAgeRestricted") or (a.get("animationCount") or 0) > 0:
                continue
            counts["licence"] += 1
            g = (a.get("archives") or {}).get("glb") or {}
            if (g.get("textureCount") or 0) < 1 or (g.get("textureMaxResolution") or 0) < 2048:
                continue
            counts["texture"] += 1
            fc, size = g.get("faceCount") or 0, g.get("size") or 0
            if not (20_000 <= fc <= 300_000) or size > 60 * 2**20:
                continue
            counts["faces_size"] += 1
            tags = [t.get("slug") or t.get("name") or "" for t in a.get("tags") or []]
            text = " ".join(tags + [a.get("name") or "", a.get("description") or ""])
            if not SCAN.search(text):
                continue
            counts["scan_tags"] += 1
            if BAD.search(" ".join(tags + [a.get("name") or ""])):
                continue
            counts["not_bad"] += 1
            keep.append({"uid": uid, "name": a.get("name"), "lvis": cat[uid], "license": a.get("license"),
                         "faces": fc, "vertices": g.get("vertexCount"), "textures": g.get("textureCount"),
                         "texture_max_px": g.get("textureMaxResolution"), "glb_mb": round(size / 2**20, 1),
                         "likes": a.get("likeCount"), "views": a.get("viewCount"), "staff_pick": bool(a.get("staffpickedAt")),
                         "user": (a.get("user") or {}).get("username"), "viewer": a.get("viewerUrl"),
                         "thumbnail": thumb(a), "glb_path": paths.get(uid), "tags": tags[:20],
                         "categories": [c.get("name") for c in a.get("categories") or []]})
    keep.sort(key=lambda r: (not r["staff_pick"], -(r["likes"] or 0)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rule": __doc__.split("The rule is fixed before any candidate is looked at:")[1]
                                    .split("Writes")[0].strip(), "counts": counts, "n_pass": len(keep),
                                    "candidates": keep[:args.top]}, indent=1))
    print(json.dumps(counts), "pass", len(keep))
    for i, r in enumerate(keep[:args.top]):
        print(f"{i:3d} {r['uid']} {r['lvis'][:18]:18s} {r['faces']:7d}f {r['texture_max_px']:5d}px x{r['textures']} "
              f"{r['glb_mb']:5.1f}MB {r['license']:3s} {'*' if r['staff_pick'] else ' '} {r['likes']:5d} {r['name'][:40]}")


if __name__ == "__main__":
    main()
