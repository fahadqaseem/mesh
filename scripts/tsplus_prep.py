"""Inputs for Triangle Splatting+ started from a MeshFlow mesh (docs/ts_plus_meshflow_adapter.md, sections 1 and 4.1).

Usage (p2m env, CPU):
    python scripts/tsplus_prep.py --scene data/scenes_low/<s> --mesh outputs/<run>/mesh/meshflow_s0.ply \
        --colors outputs/<s>_grid12r3/align/points_aligned.ply --out-scene outputs/tsplus_routeA/<s>/scene \
        --out-init outputs/tsplus_routeA/<s>/init_tsdf.npz [--train-ids 0,2,...|all] [--test-ids ...]
        [--test-scene data/scenes_heldout/<s>] [--images images_tex|images_patch]
With --cameras vggt (camera variant B of docs/ts_plus_meshflow_adapter.md, 11 Dec plan item 2) the training poses are
the pipeline's own VGGT cameras (outputs/<--run>/points/cameras.npz, OpenCV world-to-camera) mapped into the GT frame by
outputs/<--run>/align/sim3.json: centre C_gt = s R C + t, camera-to-world rotation R R_c^T, axes flipped to OpenGL; the
focal length stays the known one, and the held-out (test) views keep their GT poses (VGGT never saw them). The pose
error against the GT poses is printed and saved in the init .json.
With --test-scene the test views are that scene's views (held-out views no run trains on), named heldout_XXX; else
they are the scene's views not in --train-ids. Masks (<scene>/<images>_masks/mask_XXX.png from scripts/render_views.py
--masks) of the training views are copied to <out-scene>/masks/<image name>.png when they exist.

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


def vggt_poses_in_gt(run: Path) -> dict[int, np.ndarray]:
    """Camera-to-world poses (OpenGL axes, GT frame) of the views VGGT saw in a pipeline run, by view id: VGGT's
    extrinsics mapped by the run's similarity (align/sim3.json, p_gt = s R p + t)."""
    cams = np.load(run / "points" / "cameras.npz")
    sim = json.loads((run / "align" / "sim3.json").read_text())
    s, R, t = float(sim["s"]), np.asarray(sim["R"], np.float64), np.asarray(sim["t"], np.float64)
    out = {}
    for vid, E in zip(cams["view_ids"], cams["extrinsic"].astype(np.float64)):
        Rc, tc = E[:, :3], E[:, 3]
        c2w = np.eye(4)
        c2w[:3, :3] = R @ Rc.T @ np.diag([1.0, -1.0, -1.0])            # OpenCV -> OpenGL camera axes
        c2w[:3, 3] = s * R @ (-Rc.T @ tc) + t
        out[int(vid)] = c2w
    return out


def pose_error(est: dict[int, np.ndarray], gt: np.ndarray, ids: list[int]) -> dict:
    """Centre distance (scene units) and rotation angle (degrees) of estimated against GT camera-to-world poses."""
    dc = np.array([np.linalg.norm(est[i][:3, 3] - gt[i][:3, 3]) for i in ids])
    ang = np.array([np.degrees(np.arccos(np.clip((np.trace(est[i][:3, :3].T @ gt[i][:3, :3]) - 1) / 2, -1, 1)))
                    for i in ids])
    return {"centre_rms": float(np.sqrt((dc ** 2).mean())), "centre_max": float(dc.max()),
            "rot_mean_deg": float(ang.mean()), "rot_max_deg": float(ang.max()),
            "camera_distance_mean": float(np.mean([np.linalg.norm(gt[i][:3, 3]) for i in ids]))}


def write_scene(scene: Path, out: Path, train: list[int], test: list[int], yfov_deg: float,
                test_scene: Path | None = None, images: str = "images_tex",
                train_poses: dict[int, np.ndarray] | None = None) -> None:
    for split, ids, src in (("train", train, scene), ("test", test, test_scene or scene)):
        poses = np.load(src / "gt_cam_poses.npy")
        if split == "train" and train_poses is not None:
            poses = {i: train_poses[i] for i in ids}
        (out / split).mkdir(parents=True, exist_ok=True)
        frames = []
        for i in ids:
            name = f"heldout_{i:03d}" if (split == "test" and test_scene) else f"view_{i:03d}"
            dst = out / split / f"{name}.png"
            if not dst.exists():
                shutil.copyfile(src / images / f"view_{i:03d}.png", dst)
            mask = src / f"{images}_masks" / f"mask_{i:03d}.png"
            if split == "train" and mask.exists():
                (out / "masks").mkdir(exist_ok=True)
                if not (out / "masks" / f"{name}.png").exists():
                    shutil.copyfile(mask, out / "masks" / f"{name}.png")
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
    ap.add_argument("--test-ids", default=None, help="default: every view of --test-scene, else every other view")
    ap.add_argument("--test-scene", default=None, help="scene dir of held-out views (scripts/render_views.py)")
    ap.add_argument("--images", default="images_tex", help="images folder name inside the scene dirs")
    ap.add_argument("--cameras", choices=["gt", "vggt"], default="gt",
                    help="training poses: GT render cameras (A) or the run's VGGT cameras mapped by its sim3 (B)")
    ap.add_argument("--run", default=None, help="pipeline run folder (outputs/<run>) for --cameras vggt")
    args = ap.parse_args()

    scene, out = Path(args.scene), Path(args.out_scene)
    test_scene = Path(args.test_scene) if args.test_scene else None
    n_views = len(np.load(scene / "gt_cam_poses.npy"))
    train = list(range(n_views)) if args.train_ids == "all" else [int(x) for x in args.train_ids.split(",")]
    if args.test_ids:
        test = [int(x) for x in args.test_ids.split(",")]
    elif test_scene:
        test = list(range(len(np.load(test_scene / "gt_cam_poses.npy"))))
    else:
        test = [i for i in range(n_views) if i not in train]
    rig = json.loads((scene / "gt_transform.json").read_text())
    yfov = float(rig.get("yfov_deg", 40.0))
    if test_scene and float(json.loads((test_scene / "gt_transform.json").read_text()).get("yfov_deg", 40.0)) != yfov:
        raise SystemExit("--test-scene has another field of view; TS+'s Blender format has one camera_angle_x per split file")
    train_poses, cam_err = None, None
    if args.cameras == "vggt":
        if not args.run:
            raise SystemExit("--cameras vggt needs --run (the pipeline run whose VGGT cameras to use)")
        train_poses = vggt_poses_in_gt(Path(args.run))
        missing = [i for i in train if i not in train_poses]
        if missing:
            raise SystemExit(f"VGGT has no camera for training views {missing} in {args.run}")
        cam_err = pose_error(train_poses, np.load(scene / "gt_cam_poses.npy"), train)
        print(f"[tsplus_prep] VGGT cameras of {args.run} in the GT frame: centre RMS {cam_err['centre_rms']:.4f} "
              f"(max {cam_err['centre_max']:.4f}; cameras {cam_err['camera_distance_mean']:.2f} away), rotation mean "
              f"{cam_err['rot_mean_deg']:.3f} deg (max {cam_err['rot_max_deg']:.3f})")
    write_scene(scene, out, train, test, yfov, test_scene, args.images, train_poses)

    m = load_mesh(args.mesh)
    v, f, info = clean_indexed_mesh(m.vertices, m.faces)
    cloud = load_points_ply(args.colors)
    d, idx = cKDTree(cloud["points"]).query(v)
    colors = np.clip(cloud["colors"][idx], 0, 1).astype(np.float32)
    init = Path(args.out_init)
    init.parent.mkdir(parents=True, exist_ok=True)
    np.savez(init, vertices=v.astype(np.float32), faces=f.astype(np.int32), colors=colors)
    store_ply(out / "points3d.ply", v.astype(np.float32), np.round(colors * 255).astype(np.uint8))
    meta = {"scene": str(scene), "test_scene": args.test_scene, "images": args.images, "mesh": args.mesh,
            "colors_from": args.colors, "train_ids": train, "test_ids": test,
            "yfov_deg": yfov, "cameras": args.cameras, "cameras_run": args.run, "camera_error": cam_err,
            "clean": info, "color_nn_dist_mean": float(d.mean()), "color_nn_dist_max": float(d.max()),
            **{f"start_{k}": val for k, val in connectivity(v, f).items()}}
    init.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[tsplus_prep] {scene.name}: {len(train)} train / {len(test)} test views -> {out}; start mesh "
          f"{len(v):,} V, {len(f):,} T (cleaned from {info['V_in']:,} V, {info['F_in']:,} F) -> {init}")


if __name__ == "__main__":
    main()
