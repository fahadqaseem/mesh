"""Small numpy z-buffer renderer for figures: shaded meshes, per-vertex scalars, wireframe. No OpenGL needed.

Cameras use our render convention (scripts/render_views.py): 4x4 camera-to-world, OpenGL axes (camera looks down -Z),
square image, vertical field of view yfov. Meant for meshes of up to ~10^5 faces (one Python step per face).
"""
from __future__ import annotations

import numpy as np


def project(points: np.ndarray, c2w: np.ndarray, size: int, yfov_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (N, 2) as (x right, y down) and depth along the view axis (N,) of world points."""
    pc = (np.asarray(points, np.float64) - c2w[:3, 3]) @ c2w[:3, :3]
    z = -pc[:, 2]
    f = (size / 2) / np.tan(np.deg2rad(yfov_deg) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([size / 2 + f * pc[:, 0] / z, size / 2 - f * pc[:, 1] / z], axis=1)
    return uv, z


def rasterize(vertices: np.ndarray, faces: np.ndarray, c2w: np.ndarray, size: int, yfov_deg: float = 40.0,
              near: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-buffer: (depth (H, W), inf where empty; face id (H, W), -1 where empty; perspective-correct barycentrics
    (H, W, 3)). Pixel (i, j) has its centre at (j + 0.5, i + 0.5)."""
    uv, z = project(vertices, c2w, size, yfov_deg)
    zbuf = np.full((size, size), np.inf)
    fid = np.full((size, size), -1, np.int64)
    bary = np.zeros((size, size, 3))
    for k, (a, b, c) in enumerate(np.asarray(faces, np.int64)):
        za, zb, zc = z[a], z[b], z[c]
        if min(za, zb, zc) <= near:
            continue
        p = uv[[a, b, c]]
        x0, y0 = np.floor(p.min(0) - 0.5).astype(int)
        x1, y1 = np.ceil(p.max(0) - 0.5).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x0 > x1 or y0 > y1:
            continue
        area = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(area) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((p[1, 0] - xs) * (p[2, 1] - ys) - (p[2, 0] - xs) * (p[1, 1] - ys)) / area
        w1 = ((p[2, 0] - xs) * (p[0, 1] - ys) - (p[0, 0] - xs) * (p[2, 1] - ys)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        q = np.stack([w0 / za, w1 / zb, w2 / zc], axis=-1)            # perspective-correct weights
        depth = 1.0 / q.sum(-1)
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (depth < sub)
        if not win.any():
            continue
        sub[win] = depth[win]
        fid[y0:y1 + 1, x0:x1 + 1][win] = k
        bary[y0:y1 + 1, x0:x1 + 1][win] = q[win] * depth[win][:, None]
    return zbuf, fid, bary


def shade(vertices: np.ndarray, faces: np.ndarray, c2w: np.ndarray, fid: np.ndarray, ambient: float = 0.35) -> np.ndarray:
    """Flat Lambert shading with a light at the camera, double-sided: (H, W) in [0, 1], 1 where empty."""
    t = np.asarray(vertices, np.float64)[np.asarray(faces, np.int64)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    view = c2w[:3, 3] - t.mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    lam = ambient + (1 - ambient) * np.abs((n * view).sum(1))
    out = np.ones(fid.shape)
    hit = fid >= 0
    out[hit] = lam[fid[hit]]
    return out


def wire_pixels(vertices: np.ndarray, faces: np.ndarray, c2w: np.ndarray, zbuf: np.ndarray, yfov_deg: float = 40.0,
                rel_tol: float = 0.004, step_px: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (rows, cols) of the mesh edges that are visible in zbuf (edges sampled every ~step_px pixels)."""
    from .eval.mesh_stats import edges_with_counts
    size = zbuf.shape[0]
    e, _ = edges_with_counts(faces)
    v = np.asarray(vertices, np.float64)
    uv, z = project(v, c2w, size, yfov_deg)
    ok = (z[e[:, 0]] > 0) & (z[e[:, 1]] > 0)
    e = e[ok]
    length = np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
    n = np.clip(np.ceil(length / step_px).astype(int) + 1, 2, 4000)
    rows, cols = [], []
    for m in np.unique(n):
        sel = e[n == m]
        t = np.linspace(0, 1, m)[None, :, None]
        p = (v[sel[:, 0]][:, None] * (1 - t) + v[sel[:, 1]][:, None] * t).reshape(-1, 3)
        q, zq = project(p, c2w, size, yfov_deg)
        iu, iv = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
        inb = (zq > 0) & (iu >= 0) & (iu < size) & (iv >= 0) & (iv < size)
        iu, iv, zq = iu[inb], iv[inb], zq[inb]
        vis = np.isfinite(zbuf[iv, iu]) & (zq <= zbuf[iv, iu] * (1 + rel_tol) + 1e-4)
        rows.append(iv[vis])
        cols.append(iu[vis])
    return (np.concatenate(rows), np.concatenate(cols)) if rows else (np.zeros(0, int), np.zeros(0, int))


def render_mesh(vertices: np.ndarray, faces: np.ndarray, c2w: np.ndarray, size: int, yfov_deg: float = 40.0,
                base=(0.75, 0.78, 0.82), vertex_rgb: np.ndarray | None = None, wire: bool = False,
                wire_rgb=(0.12, 0.16, 0.27), wire_alpha: float = 0.85) -> np.ndarray:
    """RGB float image (H, W, 3) in [0, 1] on white: flat-shaded base colour, or per-vertex colours (interpolated,
    then shaded), optionally with the visible edges drawn on top."""
    zbuf, fid, bary = rasterize(vertices, faces, c2w, size, yfov_deg)
    s = shade(vertices, faces, c2w, fid)
    img = np.ones((size, size, 3))
    hit = fid >= 0
    if vertex_rgb is None:
        img[hit] = np.asarray(base)[None] * s[hit][:, None]
    else:
        col = np.asarray(vertex_rgb, np.float64)[np.asarray(faces, np.int64)[fid[hit]]]   # (n, 3 corners, 3)
        img[hit] = (bary[hit][:, :, None] * col).sum(1) * (0.55 + 0.45 * s[hit])[:, None]
    if wire:
        r, c = wire_pixels(vertices, faces, c2w, zbuf, yfov_deg)
        img[r, c] = (1 - wire_alpha) * img[r, c] + wire_alpha * np.asarray(wire_rgb)
    return np.clip(img, 0, 1)
