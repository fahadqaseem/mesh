"""Inputs for Triangle Splatting+ started from a MeshFlow mesh (docs/ts_plus_meshflow_adapter.md, sections 1 and 4.1).

Usage (p2m env, CPU):
    python scripts/tsplus_prep.py --scene data/scenes_low/<s> --mesh outputs/<run>/mesh/meshflow_s0.ply \
        --colors outputs/<s>_grid12r3/align/points_aligned.ply --out-scene outputs/tsplus_routeA/<s>/scene \
        --out-init outputs/tsplus_routeA/<s>/init_tsdf.npz [--train-ids 0,2,...] [--test-ids ...]

Writes
- the scene folder in TS+'s Blender/NeRF format (once per shape; existing files are kept):
    transforms_train.json, transforms_test.json  camera_angle_x = the render yfov (square images), frames with
                                                 file_path "train|test/view_XXX" and transform_matrix = our
                                                 gt_cam_poses.npy entry (camera-to-world, OpenGL axes, GT frame)
    train/view_XXX.png, test/view_XXX.png        copies of <scene>/images_tex/view_XXX.png (RGB, white background)
    points3d.ply                                 the mesh vertices, in TS+'s storePly layout. Only so the loader
                                                 does not make its random cloud: the runner ignores it.
- the start mesh for scripts/tsplus_from_mesh.py (.npz): vertices float32, faces int32 (MeshFlow's winding),
  colors float32 in [0, 1] (nearest point of our photo-coloured TSDF cloud), plus clean-up counts.
  The MeshFlow mesh is cleaned first (photo2mesh.eval.mesh_stats.clean_indexed_mesh: duplicate vertices merged,
  faces repeating a vertex or another face dropped, unused vertices dropped), so TS+'s vertex clean-up would find
  nothing to remove and the vertex numbering stays fixed.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from photo2mesh.eval.mesh_stats import clean_indexed_mesh, connectivity
from photo2mesh.io import load_mesh, load_points_ply

TRAIN_12R3 = [0, 2, 4, 6, 9, 11, 13, 15, 17, 19, 21, 23]          # the 12-view three-ring pipeline rig


def store_ply(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    """Binary PLY with x y z nx ny nz red green blue, the layout TS+'s fetchPly reads (dataset_readers.py:203-226)."""
    n = len(xyz)
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["red"], rec["green"], rec["blue"] = rgb_u8.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              + "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
              + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


def write_scene(scene: Path, out: Path, train: list[int], test: list[int], yfov_deg: float) -> None:
    poses = np.load(scene / "gt_cam_poses.npy")
    for split, ids in (("train", train), ("test", test)):
        (out / split).mkdir(parents=True, exist_ok=True)
        frames = []
        for i in ids:
            name = f"view_{i:03d}"
            dst = out / split / f"{name}.png"
            if not dst.exists():
                shutil.copyfile(scene / "images_tex" / f"{name}.png", dst)
            frames.append({"file_path": f"{split}/{name}", "transform_matrix": poses[i].tolist()})
        (out / f"transforms_{split}.json").write_text(json.dumps(
            {"camera_angle_x": float(np.deg2rad(yfov_deg)), "frames": frames}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--colors", required=True, help="photo-coloured cloud in the GT frame (TSDF points_aligned.ply)")
    ap.add_argument("--out-scene", required=True)
    ap.add_argument("--out-init", required=True)
    ap.add_argument("--train-ids", default=",".join(map(str, TRAIN_12R3)))
    ap.add_argument("--test-ids", default=None, help="default: every other view of the scene")
    args = ap.parse_args()

    scene, out = Path(args.scene), Path(args.out_scene)
    n_views = len(np.load(scene / "gt_cam_poses.npy"))
    train = [int(x) for x in args.train_ids.split(",")]
    test = [int(x) for x in args.test_ids.split(",")] if args.test_ids else [i for i in range(n_views) if i not in train]
    rig = json.loads((scene / "gt_transform.json").read_text())
    yfov = float(rig.get("yfov_deg", 40.0))
    write_scene(scene, out, train, test, yfov)

    m = load_mesh(args.mesh)
    v, f, info = clean_indexed_mesh(m.vertices, m.faces)
    cloud = load_points_ply(args.colors)
    d, idx = cKDTree(cloud["points"]).query(v)
    colors = np.clip(cloud["colors"][idx], 0, 1).astype(np.float32)
    init = Path(args.out_init)
    init.parent.mkdir(parents=True, exist_ok=True)
    np.savez(init, vertices=v.astype(np.float32), faces=f.astype(np.int32), colors=colors)
    store_ply(out / "points3d.ply", v.astype(np.float32), np.round(colors * 255).astype(np.uint8))
    meta = {"scene": str(scene), "mesh": args.mesh, "colors_from": args.colors, "train_ids": train, "test_ids": test,
            "yfov_deg": yfov, "clean": info, "color_nn_dist_mean": float(d.mean()), "color_nn_dist_max": float(d.max()),
            **{f"start_{k}": val for k, val in connectivity(v, f).items()}}
    init.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[tsplus_prep] {scene.name}: {len(train)} train / {len(test)} test views -> {out}; start mesh "
          f"{len(v):,} V, {len(f):,} T (cleaned from {info['V_in']:,} V, {info['F_in']:,} F) -> {init}")


if __name__ == "__main__":
    main()
