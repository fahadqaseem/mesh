"""Garden meshes for sharing (plan of 12 Dec): binary PLY copies of the full meshes and a cropped centre version.

Usage (p2m env, CPU; a minute for the 6.3M-face Mesh Splatting mesh):
    python scripts/garden_share.py --model outputs/meshsplat_garden/ms_43683069 --name garden_meshsplat_43683069 \
        --out outputs/meshlab/share [--radius 1.6]
Reads <model>/point_cloud/iteration_30000/point_cloud_state_dict.pt (Mesh Splatting or TS+: indexed mesh, SH colour)
and <model>/cameras.json (3DGS format). Writes into --out:
    <name>.ply          the full mesh, binary little-endian PLY: float32 x y z, uchar red green blue (the SH DC term,
                        0.2821 f_dc + 0.5 clamped, as the authors' create_ply.py and our OBJ exports), int32 faces;
                        only vertices some face uses
    <name>_centre.ply   the centre: faces whose three vertices lie within --radius (COLMAP units) of the point the
                        cameras look at (least-squares intersection of their optical axes), same layout
    <name>_centre.obj   the same crop as OBJ for MeshLab (`v x y z r g b`)
    <name>_centre.png   top and side views of the vertex density with the crop circle (a check of the crop)
    <name>_share.json   counts, sizes, the centre, the radius, the up direction
The frame is the scene's COLMAP frame (Mip-NeRF 360 garden), unchanged: the two methods' meshes overlay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def load_state(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    v = sd["triangles_points"].detach().float().numpy()
    f = sd["_triangle_indices"].detach().long().numpy()
    dc = sd["features_dc"].detach().float().reshape(len(v), 3).numpy()
    return v, f, np.clip(SH_C0 * dc + 0.5, 0.0, 1.0)


def compact(v: np.ndarray, f: np.ndarray, rgb: np.ndarray):
    """Only the vertices some face uses, faces re-indexed."""
    used, inv = np.unique(f, return_inverse=True)
    return v[used], inv.reshape(f.shape).astype(np.int32), rgb[used]


def write_ply(path: Path, v: np.ndarray, f: np.ndarray, rgb: np.ndarray, comment: str) -> None:
    vert = np.zeros(len(v), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vert["x"], vert["y"], vert["z"] = np.asarray(v, np.float32).T
    vert["red"], vert["green"], vert["blue"] = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8).T
    face = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    face["n"], face["i"] = 3, f
    header = (f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(v)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(vert.tobytes())
        fh.write(face.tobytes())


def write_obj(path: Path, v: np.ndarray, f: np.ndarray, rgb: np.ndarray, comment: str) -> None:
    with open(path, "w") as fh:
        fh.write(f"# {comment}\n# {len(v)} vertices, {len(f)} faces\n")
        np.savetxt(fh, np.hstack([v, rgb]), fmt="v %.6f %.6f %.6f %.4f %.4f %.4f")
        np.savetxt(fh, f + 1, fmt="f %d %d %d")


def look_at_centre(cameras: list[dict]) -> tuple[np.ndarray, np.ndarray, float]:
    """Point closest to all optical axes, the mean camera up, and the median camera distance to that point.
    3DGS cameras.json: position = camera centre, rotation = camera-to-world (COLMAP axes: y down, z forward)."""
    C = np.array([c["position"] for c in cameras], np.float64)
    R = np.array([c["rotation"] for c in cameras], np.float64)
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(C, R[:, :, 2]):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    x = np.linalg.solve(A, b)
    up = -R[:, :, 1].mean(0)
    return x, up / np.linalg.norm(up), float(np.median(np.linalg.norm(C - x, axis=1)))


def density_views(v: np.ndarray, centre: np.ndarray, up: np.ndarray, radius: float, cams: np.ndarray, path: Path) -> None:
    """Top view (along up) and side view of the vertex density in a window of 3 radii, crop circle drawn."""
    from PIL import Image, ImageDraw
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    q = v - centre
    a, b, h = q @ e1, q @ e2, q @ up
    W, n = 3.0 * radius, 600
    tiles = []
    for x, y in ((a, b), (a, h)):
        H, _, _ = np.histogram2d(x, y, bins=n, range=[[-W, W], [-W, W]])
        img = np.log1p(H.T[::-1])
        img = (255 * (1 - img / max(img.max(), 1e-9))).astype(np.uint8)
        t = Image.fromarray(img).convert("RGB")
        d = ImageDraw.Draw(t)
        r = radius / W * n / 2
        d.ellipse([n / 2 - r, n / 2 - r, n / 2 + r, n / 2 + r], outline=(220, 30, 30), width=2)
        tiles.append(t)
    out = Image.new("RGB", (2 * n + 10, n), "white")
    out.paste(tiles[0], (0, 0))
    out.paste(tiles[1], (n + 10, 0))
    ImageDraw.Draw(out).text((6, 6), "top view (along the mean camera up)", fill=(0, 0, 0))
    ImageDraw.Draw(out).text((n + 16, 6), "side view (up is up)", fill=(0, 0, 0))
    out.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=1.6, help="crop radius in COLMAP units around the look-at point")
    ap.add_argument("--iteration", type=int, default=30000)
    a = ap.parse_args()
    model, out = Path(a.model), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v, f, rgb = load_state(model / f"point_cloud/iteration_{a.iteration}/point_cloud_state_dict.pt")
    v, f, rgb = compact(v, f, rgb)
    write_ply(out / f"{a.name}.ply", v, f, rgb, f"{model}, full mesh, colour = SH DC")
    cams = json.loads((model / "cameras.json").read_text())
    centre, up, cam_dist = look_at_centre(cams)
    inside = np.linalg.norm(v - centre, axis=1) <= a.radius
    keep = inside[f].all(1)
    vc, fc, rc = compact(v, f[keep], rgb)
    comment = f"{model}, faces within {a.radius} of the look-at point {np.round(centre, 4).tolist()}"
    write_ply(out / f"{a.name}_centre.ply", vc, fc, rc, comment)
    write_obj(out / f"{a.name}_centre.obj", vc, fc, rc, comment)
    density_views(v, centre, up, a.radius, np.array([c["position"] for c in cams]), out / f"{a.name}_centre.png")
    info = {"model": str(model), "V": int(len(v)), "F": int(len(f)), "ply_mib": (out / f"{a.name}.ply").stat().st_size / 2**20,
            "centre": centre.tolist(), "up": up.tolist(), "radius": a.radius, "camera_distance_median": cam_dist,
            "centre_V": int(len(vc)), "centre_F": int(len(fc)),
            "centre_ply_mib": (out / f"{a.name}_centre.ply").stat().st_size / 2**20,
            "centre_obj_mib": (out / f"{a.name}_centre.obj").stat().st_size / 2**20}
    (out / f"{a.name}_share.json").write_text(json.dumps(info, indent=1))
    print(f"[share] {a.name}: full {info['V']:,} V / {info['F']:,} F, {info['ply_mib']:.0f} MiB PLY; centre (radius "
          f"{a.radius}, cameras {cam_dist:.2f} away) {info['centre_V']:,} V / {info['centre_F']:,} F, "
          f"{info['centre_ply_mib']:.1f} MiB PLY, {info['centre_obj_mib']:.1f} MiB OBJ")


if __name__ == "__main__":
    main()
