"""Inspect and render shortlisted Objaverse GLBs (task 4 of the plan after the meeting of 11 Dec).

For each GLB: vertex and face counts, parts and connected components, watertightness, bounding-box proportions,
materials (alpha mode), the size of every embedded texture image, file size; and a strip of 4 views (ring at 20 deg
elevation, Y up as glTF) rendered with the file's own texture maps (pyrender, texture-mapped as in the file; our
scene renderer, scripts/render_views.py --texture original, bakes textures into vertex colours instead, which is fine
for ShapeNet's flat materials but would blur 4k scan textures).
On a CPU node: PYOPENGL_PLATFORM=osmesa .envs/render/bin/python scripts/objaverse_inspect.py <glb> ... --out outputs/objaverse
"""
from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh


def glb_parts(path: Path) -> tuple[dict, bytes]:
    """The JSON chunk and the binary chunk of a .glb file."""
    b = path.read_bytes()
    clen = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + clen])
    rest = b[20 + clen:]
    bin_chunk = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if len(rest) >= 8 else b""
    return j, bin_chunk


def image_sizes(j: dict, bin_chunk: bytes) -> list[list[int]]:
    from PIL import Image

    out = []
    for im in j.get("images", []):
        bv = j["bufferViews"][im["bufferView"]] if "bufferView" in im else None
        if bv is None:
            out.append([0, 0])
            continue
        data = bin_chunk[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        out.append(list(Image.open(io.BytesIO(data)).size))
    return out


def facts(path: Path) -> dict:
    from photo2mesh.eval.mesh_stats import components_fast

    j, bin_chunk = glb_parts(path)
    scene = trimesh.load(path, force="scene")
    geoms = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    m = trimesh.util.concatenate(geoms)
    ext = m.bounds[1] - m.bounds[0]
    _, inv = np.unique(np.round(m.vertices, 6), axis=0, return_inverse=True)    # weld split UV seams for counting
    welded = inv.reshape(-1)[m.faces]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = int(welded.max()) + 1
    e = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    share = np.bincount(lab[welded[:, 0]]) / len(welded)          # share of the faces in each component
    part_ext = [(g.bounds[1] - g.bounds[0]) / ext.max() for g in geoms]
    return {"file": str(path), "file_mb": round(path.stat().st_size / 2**20, 1), "parts": len(geoms),
            "V": int(len(m.vertices)), "F": int(len(m.faces)), "V_welded": int(len(np.unique(welded))),
            "components_welded": components_fast(welded),
            "largest_component_face_share": round(float(share.max()), 4),
            "components_over_1pct_faces": int((share > 0.01).sum()),
            "part_extent_over_max": [np.round(p, 3).tolist() for p in part_ext],
            "watertight_welded": bool(trimesh.Trimesh(m.vertices, welded, process=True).is_watertight),
            "bbox_extent_sorted_over_max": sorted((ext / ext.max()).round(3).tolist(), reverse=True),
            "materials": [{"alpha": mt.get("alphaMode", "OPAQUE"),
                           "base_texture": "baseColorTexture" in mt.get("pbrMetallicRoughness", {}),
                           "normal_map": "normalTexture" in mt} for mt in j.get("materials", [])],
            "textures_px": image_sizes(j, bin_chunk),
            "extensions": j.get("extensionsUsed", [])}


def render_strip(path: Path, out_png: Path, size: int = 384, ss: int = 2) -> None:
    import pyrender
    from PIL import Image

    scene = trimesh.load(path, force="scene")
    geoms = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    allv = np.concatenate([g.vertices for g in geoms])
    c = 0.5 * (allv.min(0) + allv.max(0))
    s = 1.0 / np.linalg.norm(allv - c, axis=1).max()
    ps = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.9] * 3)
    t = np.eye(4)
    t[:3, :3] *= s
    t[:3, 3] = -s * c
    for g in geoms:
        ps.add(pyrender.Mesh.from_trimesh(g, smooth=False), pose=t)
    cam = pyrender.PerspectiveCamera(yfov=np.deg2rad(40))
    r = pyrender.OffscreenRenderer(size * ss, size * ss)
    tiles = []
    for k in range(4):
        a, e = np.deg2rad(45 + 90 * k), np.deg2rad(20)
        eye = 3.0 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        z = eye / np.linalg.norm(eye)
        x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        pose = np.eye(4); pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
        cn = ps.add(cam, pose=pose)
        ln = ps.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
        img = r.render(ps)[0]
        ps.remove_node(cn); ps.remove_node(ln)
        tiles.append(Image.fromarray(img).resize((size, size), Image.LANCZOS))
    strip = Image.new("RGB", (4 * size, size), "white")
    for k, tl in enumerate(tiles):
        strip.paste(tl, (k * size, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glbs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/objaverse"))
    args = ap.parse_args()
    rep = {}
    for p in args.glbs:
        uid = p.stem
        f = facts(p)
        render_strip(p, args.out / "renders" / f"{uid}.png")
        f["render"] = str(args.out / "renders" / f"{uid}.png")
        rep[uid] = f
        print(uid, json.dumps({k: f[k] for k in ("file_mb", "parts", "V_welded", "F", "components_welded",
                                                  "largest_component_face_share", "components_over_1pct_faces",
                                                  "watertight_welded", "bbox_extent_sorted_over_max", "textures_px",
                                                  "part_extent_over_max")}))
    out = args.out / "inspect.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(rep)
    out.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
