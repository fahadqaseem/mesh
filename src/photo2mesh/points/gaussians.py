"""LEGACY (2026-12-06): 3DGS training helpers for msplat (Metal), Mac only. 3DGS is off the main path since Prof. Zhong's 20 Nov decision (no 3DGS before
the mesher; only surface-constrained Gaussians, if any). msplat is Apple Metal only and does not run on the
Wayne State Grid; kept unchanged so the Nov results stay reproducible on the Mac.

Gaussian splatting as a points stage (decision 5: Gaussian centres vs interpolated points).

Pipeline per object: write the VGGT cameras and an initial cloud as a binary COLMAP model, train 3D Gaussian
splatting on the Mac with msplat (Metal), then use the centres of the opaque Gaussians as MeshFlow's input points.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def rotmat_to_qvec(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), COLMAP's convention (w >= 0)."""
    r = np.asarray(r, np.float64)
    k = np.array([[r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
                  [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
                  [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], 0],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]) / 3.0
    vals, vecs = np.linalg.eigh(k)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return q if q[0] >= 0 else -q


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def write_colmap(sparse_dir: Path, names: list[str], extrinsic: np.ndarray, intrinsic: np.ndarray, size: tuple[int, int],
                 points: np.ndarray, colours: np.ndarray) -> None:
    """Binary COLMAP model (cameras.bin, images.bin, points3D.bin), one PINHOLE camera per image.

    extrinsic (S, 3, 4) camera-from-world (OpenCV, as COLMAP), intrinsic (S, 3, 3), size (width, height),
    points (N, 3) initial cloud in the same world frame, colours (N, 3) in [0, 1]. No 2D-3D tracks.
    """
    sparse_dir = Path(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    w, h = size
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for i, k in enumerate(intrinsic):
            f.write(struct.pack("<iiQQ", i + 1, 1, w, h))                       # model 1 = PINHOLE
            f.write(struct.pack("<4d", k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for i, (name, e) in enumerate(zip(names, extrinsic)):
            f.write(struct.pack("<i", i + 1))
            f.write(struct.pack("<4d", *rotmat_to_qvec(e[:, :3])))
            f.write(struct.pack("<3d", *np.asarray(e[:, 3], np.float64)))
            f.write(struct.pack("<i", i + 1))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))                                       # no 2D points
    rgb = np.clip(np.asarray(colours) * 255.0, 0, 255).astype(np.uint8)
    with open(sparse_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i, (p, c) in enumerate(zip(np.asarray(points, np.float64), rgb)):
            f.write(struct.pack("<Q3d3BdQ", i + 1, *p, *c, 0.0, 0))


def read_colmap_images(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, qvec, tvec) per image from images.bin (used by the tests)."""
    out = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            f.read(4)
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.read(24 * n2d)
            out.append((name.decode(), q, t))
    return out


_PLY = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}


def read_ply_vertices(path: Path) -> np.ndarray:
    """All vertex properties of a binary little-endian PLY as a structured array (e.g. a 3DGS splat file)."""
    with open(path, "rb") as f:
        fields, n = [], 0
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            parts = line.split()
            if parts[:2] == ["element", "vertex"]:
                n = int(parts[2])
            elif parts[0] == "property" and n and parts[1] != "list":
                fields.append((parts[2], "<" + _PLY[parts[1]]))
        return np.frombuffer(f.read(n * np.dtype(fields).itemsize), dtype=fields, count=n)


def gaussian_centres(v: np.ndarray, min_opacity: float = 0.5, max_scale: float | None = None):
    """Centres (N, 3), opacity and largest scale of the Gaussians kept: opacity >= min_opacity, largest axis <= max_scale.

    3DGS files store opacity as a logit and scales as logs.
    """
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    scale = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)).max(1)
    keep = opacity >= min_opacity
    if max_scale is not None:
        keep &= scale <= max_scale
    return xyz[keep], opacity[keep], scale[keep]


def kernel_frames(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-Gaussian rotation matrices (N, 3, 3) (columns = local axes) and scales (N, 3) from a 3DGS vertex array.

    Quaternions (rot_0..rot_3 = w, x, y, z) are stored unnormalised; scales as logs.
    """
    q = np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    r = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    s = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64))
    return r, s


def sample_kernels(v: np.ndarray, n: int, min_opacity: float = 0.5, max_scale: float | None = None,
                   weight: str = "opacity", trunc: float = 2.0, seed: int = 0):
    """Sample n points from the Gaussians' own densities instead of taking their centres.

    Gaussians are filtered as in gaussian_centres. Each point picks a Gaussian with probability proportional to its
    opacity ("opacity") or opacity times its footprint area s_1 * s_2 of the two largest axes ("opacity_area", so
    that big flat splats get proportionally more points), then x = mu + R diag(s) z with z ~ N(0, I) truncated to
    |z_i| <= trunc (resampled). Normal = the Gaussian's shortest axis (unoriented).
    Returns (points (n, 3), normals (n, 3), index of the source Gaussian (n,)).
    """
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    r, s = kernel_frames(v)
    keep = opacity >= min_opacity
    if max_scale is not None:
        keep &= s.max(1) <= max_scale
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        raise ValueError("no Gaussian passes the opacity / scale filter")
    w = opacity[idx]
    if weight == "opacity_area":
        ss = np.sort(s[idx], 1)
        w = w * ss[:, 1] * ss[:, 2]
    elif weight != "opacity":
        raise ValueError(f"unknown weight {weight!r}")
    rng = np.random.default_rng(seed)
    pick = idx[rng.choice(len(idx), size=n, p=w / w.sum())]
    z = rng.standard_normal((n, 3))
    bad = np.abs(z) > trunc
    while bad.any():
        z[bad] = rng.standard_normal(int(bad.sum()))
        bad = np.abs(z) > trunc
    pts = xyz[pick] + np.einsum("nij,nj->ni", r[pick], s[pick] * z)
    nrm = r[pick, :, :][np.arange(n), :, np.argmin(s[pick], 1)]
    return pts, nrm, pick


def sample_kernels_counts(v: np.ndarray, counts: np.ndarray, trunc: float = 2.0, disk: bool = False, seed: int = 0):
    """Draw counts[i] points from Gaussian i of a 3DGS vertex array (points-per-Gaussian study, 17 Nov).

    Same kernel as sample_kernels (x = mu + R diag(s) z, z ~ N(0, I) truncated to |z_i| <= trunc), but the number of
    points per Gaussian is given instead of drawn from opacity weights. disk=True sets the z of the smallest axis to 0,
    so the points lie on the disk spanned by the two largest axes (surface-aligned sampling).
    Returns (points (n, 3), normals (n, 3) = the source Gaussian's shortest axis, index of the source Gaussian (n,)).
    """
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    r, s = kernel_frames(v)
    pick = np.repeat(np.arange(len(counts)), np.asarray(counts, np.int64))
    n = len(pick)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 3))
    bad = np.abs(z) > trunc
    while bad.any():
        z[bad] = rng.standard_normal(int(bad.sum()))
        bad = np.abs(z) > trunc
    short = np.argmin(s[pick], 1)
    if disk:
        z[np.arange(n), short] = 0.0
    pts = xyz[pick] + np.einsum("nij,nj->ni", r[pick], s[pick] * z)
    nrm = r[pick][np.arange(n), :, short]
    return pts, nrm, pick
