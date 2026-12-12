"""Export a rendered scene for sharing and for MeshLab: the normalised GT mesh with its own materials and texture maps
as OBJ, and the cameras of the scene's views as JSON.

Usage (render or p2m env, CPU, seconds):
    python scripts/scene_export.py --scene data/scenes_r24/<s> [--heldout data/scenes_heldout/<s>] \
        [--meshlab outputs/meshlab/<s>_gt]
Writes
    <scene>/gt_textured/gt.obj, gt.mtl, texture_<k>.png   every part of the source file (gt_transform.json's
        source_mesh) in the normalised frame of gt_normalized.ply (x_norm = scale (R x_raw - centre)), with its UVs and
        material: map_Kd for a base-colour texture (decoded pixels saved as PNG), Kd for a flat colour
    <scene>/cameras.json, and <heldout>/cameras.json   per view: image file, camera-to-world with OpenGL axes (as
        gt_cam_poses.npy), world-to-camera with OpenCV axes, intrinsics K (pinhole, principal point at the centre)
    a copy of gt_textured/ in --meshlab
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])          # camera axes: OpenGL (x right, y up, z back) -> OpenCV (y down, z fwd)


def normalisation_matrix(meta: dict) -> np.ndarray:
    """4x4 x_norm = scale (R x_raw - centre), from gt_transform.json."""
    m = np.eye(4)
    m[:3, :3] = meta["scale"] * np.asarray(meta["rotation"])
    m[:3, 3] = -meta["scale"] * np.asarray(meta["centre_after_rotation"])
    return m


def part_colour(material) -> np.ndarray:
    """Flat RGB in [0, 1] of a material without a texture (glTF baseColorFactor, default white)."""
    for attr in ("baseColorFactor", "main_color"):
        c = getattr(material, attr, None)
        if c is not None:
            c = np.asarray(c, np.float64).ravel()[:3]
            return c / 255.0 if c.max() > 1.0 else c
    return np.ones(3)


def write_textured_obj(source: Path, meta: dict, out_dir: Path) -> dict:
    """Every part of `source` in the normalised frame as one OBJ with one material per part. Returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m = normalisation_matrix(meta)
    scene = trimesh.load(source, force="scene")
    obj, mtl, nv, nt, info = ["mtllib gt.mtl\n"], [], 0, 0, []
    for k, g in enumerate(gg for gg in scene.dump(concatenate=False)
                          if isinstance(gg, trimesh.Trimesh) and len(gg.faces)):
        g = g.copy()
        g.apply_transform(m)
        vis = g.visual
        mat = getattr(vis, "material", None)
        image = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        uv = getattr(vis, "uv", None)
        name = f"part_{k}"
        mtl.append(f"newmtl {name}\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1\n")
        textured = image is not None and uv is not None and len(uv) == len(g.vertices)
        if textured:
            tex = f"texture_{k}.png"
            image.convert("RGB").save(out_dir / tex)
            mtl.append(f"Kd 1 1 1\nmap_Kd {tex}\n\n")
        else:
            mtl.append("Kd %.6f %.6f %.6f\n\n" % tuple(part_colour(mat)))
        obj.append(f"o {name}\nusemtl {name}\n")
        obj.append("".join("v %.7f %.7f %.7f\n" % tuple(p) for p in g.vertices))
        f = np.asarray(g.faces) + 1 + nv
        if textured:
            obj.append("".join("vt %.7f %.7f\n" % tuple(t) for t in np.asarray(uv)))   # trimesh keeps OBJ's v-up UVs
            ft = np.asarray(g.faces) + 1 + nt
            obj.append("".join("f %d/%d %d/%d %d/%d\n" % (a, ta, b, tb, c, tc)
                               for (a, b, c), (ta, tb, tc) in zip(f, ft)))
            nt += len(uv)
        else:
            obj.append("".join("f %d %d %d\n" % tuple(t) for t in f))
        nv += len(g.vertices)
        info.append({"part": name, "vertices": int(len(g.vertices)), "faces": int(len(g.faces)),
                     "texture_px": list(image.size) if textured else None,
                     "colour": None if textured else part_colour(mat).round(4).tolist()})
    (out_dir / "gt.obj").write_text("".join(obj))
    (out_dir / "gt.mtl").write_text("".join(mtl))
    return {"source": str(source), "parts": info, "vertices": nv, "faces": int(sum(p["faces"] for p in info))}


def cameras_json(scene: Path, images: str = "images_tex", poses_name: str = "gt_cam_poses.npy") -> dict:
    """Intrinsics and both pose conventions of every view of a scene folder rendered by scripts/render_views.py."""
    meta = json.loads((scene / "gt_transform.json").read_text())
    poses = np.load(scene / poses_name)
    size = int(meta["size"])
    f = 0.5 * size / np.tan(np.deg2rad(meta["yfov_deg"]) / 2)
    K = [[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]]
    views = []
    for i, c2w in enumerate(poses):
        w2c_cv = np.linalg.inv(c2w @ GL_TO_CV)
        views.append({"image": f"{images}/view_{i:03d}.png", "camera_to_world_opengl": c2w.round(9).tolist(),
                      "world_to_camera_opencv": w2c_cv.round(9).tolist()})
    return {"frame": "GT normalised frame of gt_normalized.ply (Y up, centred on the bbox centre, unit sphere)",
            "width": size, "height": size, "yfov_deg": meta["yfov_deg"], "K": K,
            "rig": {"elevations": meta["elevations"], "views_per_ring": meta["views_per_ring"], "radius": 3.0},
            "views": views}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="scene dir (gt_transform.json, gt_cam_poses.npy, images_tex/)")
    ap.add_argument("--heldout", default="", help="held-out scene dir of the same model: cameras.json there too")
    ap.add_argument("--meshlab", default="", help="copy the textured OBJ folder here")
    a = ap.parse_args()
    scene = Path(a.scene)
    meta = json.loads((scene / "gt_transform.json").read_text())
    info = write_textured_obj(Path(meta["source_mesh"]), meta, scene / "gt_textured")
    for d in [scene] + ([Path(a.heldout)] if a.heldout else []):
        (d / "cameras.json").write_text(json.dumps(cameras_json(d), indent=1))
    if a.meshlab:
        shutil.copytree(scene / "gt_textured", a.meshlab, dirs_exist_ok=True)
    (scene / "gt_textured" / "export.json").write_text(json.dumps(info, indent=1))
    print(f"[export] {scene}/gt_textured/gt.obj: {info['vertices']:,} vertices, {info['faces']:,} faces in "
          f"{len(info['parts'])} parts ({sum(p['texture_px'] is not None for p in info['parts'])} textured); "
          f"cameras.json for {scene}{' and ' + a.heldout if a.heldout else ''}"
          f"{'; copy in ' + a.meshlab if a.meshlab else ''}")


if __name__ == "__main__":
    main()
