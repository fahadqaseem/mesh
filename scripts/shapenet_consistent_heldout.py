"""ShapeNet held-out photos that agree with the training photos (11 Dec, step 3).

scripts/render_views.py draws each part of a glTF file as its own pyrender node, and pyrender draws nodes in the
iteration order of a set (Renderer._sorted_mesh_nodes), which changes from one process to the next. ShapeNet models
hold coincident faces of different materials, so which one shows depends on the process: the held-out views
(data/scenes_heldout/<s>, rendered by another process than the 24 training views) show other materials in places
(the guitar's headstocks black instead of red, the laptop's palm rest yellow instead of grey), which no model trained
on the training photos can reproduce.

This script recovers a draw order that reproduces the training photos and renders the held-out views with it:
1. the training views as face-index labels in two opposite draw orders (render_views.label_mesh); where they differ
   (a tie between coinciding faces), the face the training photo shows (labels_tex, render_views.py --labels) wins over
   the other one: a vote for (winning part, losing part);
2. a part order with the winners first (pyrender's depth test keeps the first of equal depths): a topological sort of
   the majority votes, cycles broken greedily by net wins, file order otherwise;
3. check: the training views drawn in that order against the training photos (pixels off by more than 2 levels);
4. the held-out views drawn in that order into <heldout>/images_tex; the old renders move to images_tex_v1. The alpha
   masks stay (coverage does not depend on the draw order).

Usage (render env): PYOPENGL_PLATFORM=osmesa python scripts/shapenet_consistent_heldout.py
    --scene data/scenes_r24/<s> --heldout data/scenes_heldout/<s>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_views import baked_copy, label_mesh, multi_ring_poses, set_draw_order, two_sided  # noqa: E402


def part_order(votes: np.ndarray) -> list[int]:
    """Order of the parts with the winners of coinciding faces first. votes[i, j] = pixels where part i showed over
    part j. Sources of the majority graph go first (lowest file index first); on a cycle, the part with the largest net
    margin over the parts left."""
    margin = np.clip(votes - votes.T, 0, None)
    left, order = list(range(len(votes))), []
    while left:
        sub = margin[np.ix_(left, left)]
        free = [k for k in range(len(left)) if not sub[:, k].any()]
        k = free[0] if free else int(np.argmax(sub.sum(1) - sub.sum(0)))
        order.append(left.pop(k))
    return order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True, help="training scene (images_tex, labels_tex, gt_transform.json)")
    ap.add_argument("--heldout", required=True, help="held-out scene of the same object (images_tex, render.json)")
    args = ap.parse_args()
    import pyrender

    scene_dir, held = Path(args.scene), Path(args.heldout)
    meta = json.loads((scene_dir / "gt_transform.json").read_text())
    look = json.loads((scene_dir / "images_tex" / "render.json").read_text())
    old = held / "images_tex_v1"                  # the first renders, kept (a rerun starts from them again)
    held_look = json.loads(((old if old.exists() else held / "images_tex") / "render.json").read_text())
    size, ss = int(meta["size"]), int(look["supersample"])
    if look.get("srgb"):
        raise SystemExit("sRGB renders are not handled")

    # the parts exactly as render_views.py --texture original --two-sided draws them (normalisation from gt_transform)
    src = meta["source_mesh"]
    m = np.eye(4)
    m[:3, :3] = meta["scale"] * np.asarray(meta["rotation"])
    m[:3, 3] = -meta["scale"] * np.asarray(meta["centre_after_rotation"])
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[look["ambient"]] * 3)
    parts = []
    for geom in trimesh.load(src, force="scene").dump(concatenate=False):
        if not isinstance(geom, trimesh.Trimesh) or not len(geom.faces):
            continue
        g = geom.copy()
        g.apply_transform(m)
        part = baked_copy(g)
        drawn = two_sided(part)
        node = scene.add(pyrender.Mesh.from_trimesh(drawn, smooth=False))
        first = parts[-1]["first"] + parts[-1]["n"] if parts else 1
        parts.append({"node": node, "photo": node.mesh, "drawn": drawn, "first": first, "n": len(part.faces)})
    n_faces = parts[-1]["first"] + parts[-1]["n"] - 1
    lab_meta = json.loads((scene_dir / "labels_tex" / "render.json").read_text()).get("label_check", {})
    if lab_meta.get("faces") != n_faces:
        raise SystemExit(f"labels_tex indexes {lab_meta.get('faces')} faces, the parts have {n_faces}")
    face_part = np.full(n_faces + 1, -1, np.int64)
    for q, p in enumerate(parts):
        face_part[p["first"]:p["first"] + p["n"]] = q

    cam = pyrender.PerspectiveCamera(yfov=np.deg2rad(meta["yfov_deg"]))
    renderer = pyrender.OffscreenRenderer(size * ss, size * ss)
    train_poses = multi_ring_poses(int(meta["views_per_ring"]), [float(e) for e in meta["elevations"]], radius=3.0)
    if not np.allclose(np.stack(train_poses), np.load(scene_dir / "gt_cam_poses.npy"), atol=1e-6):
        raise SystemExit("training poses differ from gt_cam_poses.npy")
    held_poses = multi_ring_poses(int(held_look["views_per_ring"]), [float(e) for e in held_look["elevations"]],
                                  radius=3.0, offset_deg=float(held_look.get("azimuth_offset_deg", 0.0)))
    if not np.allclose(np.stack(held_poses), np.load(held / "gt_cam_poses.npy"), atol=1e-6):
        raise SystemExit("held-out poses differ from the held-out scene's gt_cam_poses.npy")

    def photos(poses: list[np.ndarray]) -> list[np.ndarray]:
        """uint8 photos as render_views.py writes them (lit, white background, box-averaged supersampling)."""
        scene.ambient_light, scene.bg_color = np.full(3, look["ambient"]), np.array([1.0, 1.0, 1.0, 1.0])
        out = []
        for pose in poses:
            cn = scene.add(cam, pose=pose)
            ln = scene.add(pyrender.DirectionalLight(intensity=look["light"]), pose=pose)
            x = renderer.render(scene)[0].astype(np.float64) / 255.0
            x = x.reshape(size, ss, size, ss, -1).mean((1, 3))
            out.append(np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)[..., :3])
            scene.remove_node(cn)
            scene.remove_node(ln)
        return out

    def labels(poses: list[np.ndarray]) -> list[np.ndarray]:
        """Face index + 1 per pixel (size x ss), unlit black/white bit planes as render_views.py --labels."""
        groups = max(1, int(np.ceil(np.log2(n_faces + 1) / 3)))
        out: list[np.ndarray] = [np.zeros((size * ss, size * ss), np.uint32) for _ in poses]
        scene.ambient_light, scene.bg_color = np.ones(3), np.array([0.0, 0.0, 0.0, 1.0])
        for g in range(groups):
            for p in parts:
                p["node"].mesh = label_mesh(p["drawn"], p["first"], p["n"], g)
            for i, pose in enumerate(poses):
                cn = scene.add(cam, pose=pose)
                bits = renderer.render(scene)[0][..., :3] > 127
                out[i] |= sum(bits[..., c].astype(np.uint32) << (3 * g + c) for c in range(3))
                scene.remove_node(cn)
        for p in parts:
            p["node"].mesh = p["photo"]
        return out

    # 1. votes from the ties of the training views
    lab = {}
    for rev in (False, True):
        set_draw_order(renderer, rev)
        lab[rev] = labels(train_poses)
    votes = np.zeros((len(parts), len(parts)), np.int64)
    for i in range(len(train_poses)):
        L = np.asarray(Image.open(scene_dir / "labels_tex" / f"view_{i:03d}.png").convert("RGB"), np.int64)
        shown = L[..., 0] + 256 * L[..., 1] + 65536 * L[..., 2]
        a, b = lab[False][i].astype(np.int64), lab[True][i].astype(np.int64)
        tie = (a != b) & (a > 0) & (b > 0) & ((shown == a) | (shown == b))
        win = shown[tie]
        lose = np.where(win == a[tie], b[tie], a[tie])
        wp, lp = face_part[win], face_part[lose]
        keep = (wp >= 0) & (lp >= 0) & (wp != lp)
        np.add.at(votes, (wp[keep], lp[keep]), 1)
    del lab

    # 2. the order, drawn explicitly (same split into solid and transparent meshes as pyrender's own sort)
    order = part_order(votes)
    ordered_nodes = [parts[q]["node"] for q in order]
    r = renderer._renderer
    if not hasattr(r, "_p2m_sorted"):
        r._p2m_sorted = r._sorted_mesh_nodes

    def explicit(sc):
        live = set(sc.mesh_nodes)
        nodes = [n for n in ordered_nodes if n in live]
        return [n for n in nodes if not n.mesh.is_transparent] + [n for n in nodes if n.mesh.is_transparent]
    r._sorted_mesh_nodes = explicit

    # 3. check on the training views
    off = []
    for i, ph in enumerate(photos(train_poses)):
        ref = np.asarray(Image.open(scene_dir / "images_tex" / f"view_{i:03d}.png").convert("RGB"), np.int16)
        off.append(float((np.abs(ph.astype(np.int16) - ref).max(-1) > 2).mean()))
    print(f"[consistent_heldout] {scene_dir.name}: {len(parts)} parts, {int((votes > 0).sum())} part pairs with ties; "
          f"training views in the recovered order differ from the training photos on {100 * max(off):.3f}% of pixels "
          f"at most (mean {100 * np.mean(off):.3f}%)", flush=True)

    # 4. the held-out views in that order
    if not old.exists():
        shutil.copytree(held / "images_tex", old)
    changed = []
    out = held / "images_tex"
    for i, ph in enumerate(photos(held_poses)):
        prev = np.asarray(Image.open(old / f"view_{i:03d}.png").convert("RGB"), np.int16)
        changed.append(float((np.abs(ph.astype(np.int16) - prev).max(-1) > 2).mean()))
        Image.fromarray(ph).save(out / f"view_{i:03d}.png")
    info = {**held_look, "draw_order": "recovered from the training photos (scripts/shapenet_consistent_heldout.py)",
            "part_order": order, "train_check_off_share_max": max(off), "train_check_off_share_mean": float(np.mean(off)),
            "changed_vs_v1_share": changed}
    (out / "render.json").write_text(json.dumps(info, indent=2))
    print(f"[consistent_heldout] {held.name}: {len(held_poses)} held-out views re-rendered; pixels changed against the "
          f"first renders: {100 * min(changed):.2f}-{100 * max(changed):.2f}% per view (old ones in {old})", flush=True)


if __name__ == "__main__":
    main()
