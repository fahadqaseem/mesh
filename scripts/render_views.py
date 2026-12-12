"""Make a test scene: render a ground-truth mesh (e.g. from Thingi10K) into photos around it.

This gives us photos where the true shape is known, so the whole pipeline can be scored.

Usage:
    python scripts/render_views.py --mesh data/gt/bunny.stl --out data/scenes/bunny/images_tex --texture procedural
    (--texture original renders the file's own materials, e.g. ShapeNet; see scripts/prep_dataset.py; their UV
     textures are baked into vertex colours (baked_copy), fine for flat materials but a blur of scan textures;
     --texture maps renders the file's own materials with their texture maps sampled per pixel (pyrender texture
     mapping, the glTF material as it is: double-sided flag, metallic and roughness factors), for scanned models
     such as the Objaverse test model (11 Dec plan, step 0);
     --texture patches paints hard-edged colour patches, one flat colour per 3D Voronoi cell;
     --masks also writes <out>_masks/mask_<i>.png, the alpha of each view: the view is rendered a second time on a
     black background, alpha = 1 - (white - black) / 255, exact also for anti-aliased silhouette pixels; outside the
     images folder because the pipeline reads every image in it;
     --poses-name gt_cam_poses_heldout.npy writes the poses under another name and leaves gt_transform.json alone,
     for extra views of an existing scene, e.g. --n 4 --elevations 35,5 --azimuth-offset 10)
On a CPU node: PYOPENGL_PLATFORM=osmesa .envs/render/bin/python scripts/render_views.py --preset grid ...
(slurm/setup_render_env.sbatch). --preset grid is needed for images like the Mac renders: on the Mac (pyrender, macOS
OpenGL) the light came out 3x brighter than on OSMesa for the same settings, and OSMesa has no multisampling.
Writes, next to the images folder (the scene dir):
    gt_cam_poses.npy   (V, 4, 4) camera-to-world, OpenGL convention, in the normalised frame
    gt_normalized.ply  the GT mesh in that same frame (rotated to Y-up, centred, unit sphere)
    gt_transform.json  how the raw mesh was mapped into that frame, plus the camera rig (shared by every images folder)
and, inside the images folder: render.json (texture and seed of that folder's images)
Needs: pip install pyrender  (on a headless Linux box also set PYOPENGL_PLATFORM=egl)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import trimesh

Z_UP_TO_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # (x, y, z) -> (x, z, -y)


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Camera-to-world pose (OpenGL convention: camera looks down -Z)."""
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
    return pose


def ring_poses(n: int, radius: float, elevation_deg: float = 20.0, azimuth_offset: float = 0.0) -> list[np.ndarray]:
    """``n`` cameras on a horizontal ring around the Y axis, all looking at the origin."""
    elev = np.deg2rad(elevation_deg)
    poses = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False) + azimuth_offset:
        eye = radius * np.array([np.cos(elev) * np.sin(a), np.sin(elev), np.cos(elev) * np.cos(a)])
        poses.append(look_at(eye, np.zeros(3)))
    return poses


def multi_ring_poses(n_per_ring: int, elevations: list[float], radius: float, offset_deg: float = 0.0) -> list[np.ndarray]:
    """Several rings; each ring is rotated by half a step from the previous one for better coverage; all rings are
    rotated by offset_deg more (0 for every rig so far)."""
    step = 2 * np.pi / n_per_ring
    poses = []
    for i, e in enumerate(elevations):
        poses += ring_poses(n_per_ring, radius, e, azimuth_offset=(i % 2) * step / 2 + np.deg2rad(offset_deg))
    return poses


def normalise(mesh: trimesh.Trimesh, up: str) -> dict:
    """Rotate to Y-up, centre on the bbox centre, scale into the unit sphere (in place). Returns the transform."""
    rot = Z_UP_TO_Y_UP if up == "z" else np.eye(3)
    mesh.vertices = mesh.vertices @ rot.T
    centre = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-centre)
    scale = 1.0 / np.linalg.norm(mesh.vertices, axis=1).max()
    mesh.apply_scale(scale)
    return {"rotation": rot.tolist(), "centre_after_rotation": centre.tolist(), "scale": float(scale),
            "note": "x_norm = scale * (R @ x_raw - centre)"}


def procedural_colours(points: np.ndarray, seed: int = 0, n_waves: int = 6) -> np.ndarray:
    """Smooth but feature-rich RGB pattern from random 3D sine waves (deterministic for a seed). Returns uint8 (N, 3)."""
    rng = np.random.default_rng(seed)
    rgb = np.zeros((len(points), 3))
    for c in range(3):
        for _ in range(n_waves):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            freq = rng.uniform(2.0, 10.0)          # waves per unit length (object fits the unit sphere)
            rgb[:, c] += np.sin(2 * np.pi * freq * points @ d + rng.uniform(0, 2 * np.pi))
    rgb = (rgb - rgb.min(0)) / (np.ptp(rgb, axis=0) + 1e-9)
    return (40 + 200 * rgb).astype(np.uint8)       # avoid pure black/white (white is the background)


PATCH_PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 200, 25], [0, 130, 200], [245, 130, 48],
                          [145, 30, 180], [70, 200, 220], [240, 50, 230], [130, 90, 40], [0, 128, 128],
                          [128, 0, 0], [40, 40, 120]], np.uint8)   # distinct, none near white (the background)


def patch_seeds(seed: int, n_cells: int) -> np.ndarray:
    """Voronoi seed points of the patches texture: uniform in the unit ball (the object's frame), deterministic."""
    rng = np.random.default_rng(1000 + seed)
    d = rng.normal(size=(n_cells, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * rng.uniform(0, 1, (n_cells, 1)) ** (1 / 3)


def patch_cells(points: np.ndarray, seed: int = 0, n_cells: int = 24, chunk: int = 200_000) -> np.ndarray:
    """Index of the Voronoi cell (nearest seed) of each point (in chunks: little memory for millions of points)."""
    s = patch_seeds(seed, n_cells)
    p = np.asarray(points, np.float64)
    return np.concatenate([((p[i:i + chunk, None, :] - s[None]) ** 2).sum(-1).argmin(1)
                           for i in range(0, len(p), chunk)]) if len(p) else np.zeros(0, int)


def patch_colours(cells: np.ndarray) -> np.ndarray:
    """Palette colour of each cell index (cells next to each other can share a colour only by chance)."""
    return PATCH_PALETTE[cells % len(PATCH_PALETTE)]


def patched_copy(mesh: trimesh.Trimesh, seed: int, n_cells: int = 24, max_edge: float = 0.008) -> trimesh.Trimesh:
    """Subdivide finely and give every face the flat colour of the cell of its centroid: hard colour edges (jagged at
    most by one face, max_edge 0.008 of the unit sphere, about 2 px at 518 px). Used for rendering only."""
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=max_edge, max_iter=20)
    fine = trimesh.Trimesh(v, f, process=False)
    col = patch_colours(patch_cells(fine.triangles_center, seed, n_cells))
    fine.visual.face_colors = np.c_[col, np.full(len(f), 255, np.uint8)]
    return fine


def split_long_edges(v: np.ndarray, f: np.ndarray, max_edge: float, max_faces: int = 30_000_000,
                     max_iter: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Conforming refinement that splits only the edges longer than max_edge, at their midpoints, until none is left.

    A face with 1, 2 or 3 split edges becomes 2, 3 or 4 faces (winding kept; with 2, the quad is cut along its shorter
    diagonal), and neighbours share the midpoints, so no T-junctions. A long thin face grows linearly with its length
    here; trimesh's subdivide_to_size cuts every face with a long edge into 4, so it grows with the square: ShapeNet's
    long slivers (a guitar's strings) made a 1.8-billion-float vertex buffer (job 43653651, 11 Dec). The surface is
    unchanged (midpoints lie on the edges)."""
    v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
    for _ in range(max_iter):
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)          # edge k of face i = (f[k], f[k+1])
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        long_ = np.linalg.norm(v[ue[:, 0]] - v[ue[:, 1]], axis=1) > max_edge
        if not long_.any():
            break
        mid = np.full(len(ue), -1, np.int64)
        mid[long_] = len(v) + np.arange(long_.sum())
        v = np.vstack([v, (v[ue[long_, 0]] + v[ue[long_, 1]]) / 2])
        m = mid[inv.ravel()].reshape(-1, 3)
        k = (m >= 0).sum(1)
        # rotate each face: one split edge -> it is edge 0; two -> the unsplit one is edge 2
        r = np.zeros(len(f), np.int64)
        one, two = k == 1, k == 2
        r[one] = np.argmax(m[one] >= 0, axis=1)
        r[two] = (np.argmax(m[two] < 0, axis=1) + 1) % 3
        idx = (r[:, None] + np.arange(3)[None]) % 3
        F, M = np.take_along_axis(f, idx, 1), np.take_along_axis(m, idx, 1)
        a, b, c, m0, m1, m2 = F[:, 0], F[:, 1], F[:, 2], M[:, 0], M[:, 1], M[:, 2]
        out = [F[k == 0],
               np.c_[a, m0, c][one], np.c_[m0, b, c][one],
               np.c_[m0, b, m1][two]]
        diag_a = np.linalg.norm(v[a] - v[np.maximum(m1, 0)], axis=1) < np.linalg.norm(v[np.maximum(m0, 0)] - v[c], axis=1)
        ta, tb = two & diag_a, two & ~diag_a
        out += [np.c_[a, m0, m1][ta], np.c_[a, m1, c][ta], np.c_[a, m0, c][tb], np.c_[m0, m1, c][tb]]
        three = k == 3
        out += [np.c_[a, m0, m2][three], np.c_[m0, b, m1][three], np.c_[m2, m1, c][three], np.c_[m0, m1, m2][three]]
        f = np.concatenate(out)
        if len(f) > max_faces:
            raise RuntimeError(f"split_long_edges: {len(f):,} faces > {max_faces:,} (max_edge {max_edge})")
    return v, f


def textured_copy(mesh: trimesh.Trimesh, seed: int, max_edge: float = 0.015, refine: str = "size") -> trimesh.Trimesh:
    """Subdivide (same surface, finer vertices) and paint procedural vertex colours. Used for rendering only.
    refine "size": trimesh's subdivide_to_size (the Thingi10K renders); "edges": split_long_edges (ShapeNet)."""
    if refine == "edges":
        v, f = split_long_edges(mesh.vertices, mesh.faces, max_edge)
    else:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=max_edge, max_iter=20)
    fine = trimesh.Trimesh(v, f, process=False)
    fine.visual.vertex_colors = np.c_[procedural_colours(fine.vertices, seed), np.full(len(v), 255, np.uint8)]
    return fine


def baked_copy(geom: trimesh.Trimesh, max_edge: float = 0.015, max_faces: int = 3_000_000) -> trimesh.Trimesh:
    """The part's own colour as vertex colours: UV textures are sampled at the vertices of a subdivided copy.

    pyrender's GL texture upload fails here (pyrender pins PyOpenGL 3.1.0, which breaks under Python 3.13 / numpy 2),
    so textures are baked the same way the procedural Thingi10K texture is applied. Untextured materials give their
    flat colour. Used for rendering only; the GT geometry is the original mesh.
    """
    vis = geom.visual
    image = getattr(getattr(vis, "material", None), "image", None) if vis.kind == "texture" else None
    if image is None or getattr(vis, "uv", None) is None:
        out = geom.copy()
        if vis.kind == "texture":
            # a material without a usable texture: its flat colour on every face (trimesh's to_color() drops the
            # material colour when there are no UVs and returns the default grey)
            rgb = np.asarray(getattr(vis.material, "main_color", [102, 102, 102, 255]), np.uint8).ravel()[:3]
            colour = np.r_[rgb, 255].astype(np.uint8)   # opaque: transparent materials (glTF alpha, OBJ d) would blend
            out.visual = trimesh.visual.ColorVisuals(out, face_colors=np.tile(colour, (len(out.faces), 1)))
        else:
            out.visual = vis
        return out
    v, f, uv = geom.vertices, geom.faces, np.asarray(vis.uv, np.float64)
    while len(f) * 4 <= max_faces:
        edges = np.linalg.norm(v[f[:, [1, 2, 0]]] - v[f], axis=2).max()
        if edges <= max_edge:
            break
        v, f, attrs = trimesh.remesh.subdivide(v, f, vertex_attributes={"uv": uv})
        uv = attrs["uv"]
    cols = trimesh.visual.uv_to_color(uv, image)
    return trimesh.Trimesh(v, f, vertex_colors=cols, process=False)


def two_sided(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Every face twice, the second with reversed winding, keeping vertex or face colours.

    pyrender culls back faces in depth-only passes whatever the flags (renderer.py, _bind_and_draw_primitive) and its
    shaders do not flip the normal of a back face, so a mesh with inconsistent winding (common in ShapeNet) shows
    holes, or dark faces with RenderFlags.SKIP_CULL_FACES. With both windings, exactly one copy of each face faces any
    camera and is lit with its own normal.
    """
    faces = np.vstack([mesh.faces, mesh.faces[:, ::-1]])
    vis = mesh.visual
    if vis.kind == "face":
        fc = np.asarray(vis.face_colors)
        return trimesh.Trimesh(mesh.vertices, faces, face_colors=np.vstack([fc, fc]), process=False)
    if vis.kind == "vertex":
        return trimesh.Trimesh(mesh.vertices, faces, vertex_colors=np.asarray(vis.vertex_colors), process=False)
    return trimesh.Trimesh(mesh.vertices, faces, process=False)


def label_mesh(drawn: trimesh.Trimesh, first: int, n_faces: int, group: int):
    """pyrender mesh of `drawn` (a part as the photos draw it: n_faces faces, then their reversed copies with
    --two-sided) for bit group `group` of --labels: face j carries index first + (j mod n_faces), and its bits
    3 group, 3 group + 1, 3 group + 2 become black or white R, G, B. Only black and white, so the unlit pass decodes
    whatever pyrender's shading and output curve do to the levels in between."""
    import pyrender
    t = trimesh.Trimesh(drawn.vertices, drawn.faces, process=False)
    t.visual = trimesh.visual.ColorVisuals(t, face_colors=label_face_colours(len(drawn.faces), first, n_faces, group))
    return pyrender.Mesh.from_trimesh(t, smooth=False)


def label_face_colours(n_drawn: int, first: int, n_faces: int, group: int) -> np.ndarray:
    """RGBA (uint8) per drawn face for label_mesh: bits 3 group .. 3 group + 2 of first + (j mod n_faces), 0 or 255."""
    index = first + np.arange(n_drawn) % n_faces
    bits = np.stack([(index >> (3 * group + c)) & 1 for c in range(3)], 1)
    return np.concatenate([255 * bits, np.full((n_drawn, 1), 255)], 1).astype(np.uint8)


def set_draw_order(renderer, reverse: bool) -> None:
    """pyrender draws mesh nodes in the iteration order of a set (renderer._sorted_mesh_nodes: equal distances, as all
    our nodes sit at the origin), so faces that coincide resolve by an order that changes between processes.
    reverse=True draws them in the opposite order (within the solid and the transparent group)."""
    r = renderer._renderer
    if not hasattr(r, "_p2m_sorted"):
        r._p2m_sorted = r._sorted_mesh_nodes
    if not reverse:
        r._sorted_mesh_nodes = r._p2m_sorted
        return

    def reversed_nodes(scene):
        nodes = r._p2m_sorted(scene)
        return [n for n in nodes if not n.mesh.is_transparent][::-1] + [n for n in nodes if n.mesh.is_transparent][::-1]
    r._sorted_mesh_nodes = reversed_nodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True, help="images folder; metadata goes to its parent (the scene dir)")
    ap.add_argument("--n", type=int, default=8, help="views per ring")
    ap.add_argument("--elevations", default="20,50", help="comma-separated ring elevations in degrees")
    ap.add_argument("--up", choices=["z", "y"], default="z", help="up axis of the input mesh (Thingi10K STL: z)")
    ap.add_argument("--texture", choices=["none", "procedural", "original", "maps", "patches"], default="none",
                    help="original: render the file's own materials / UV textures (e.g. ShapeNet OBJ + MTL), textures "
                         "baked into vertex colours; maps: the same materials with texture maps sampled per pixel")
    ap.add_argument("--seed", type=int, default=0, help="procedural texture seed")
    ap.add_argument("--size", type=int, default=518)   # VGGT's native resolution
    ap.add_argument("--azimuth-offset", type=float, default=0.0, help="degrees added to every ring's azimuths")
    ap.add_argument("--supersample", type=int, default=1,
                    help="render at size x this and box-average down (anti-aliasing where the GL has no MSAA: OSMesa)")
    ap.add_argument("--srgb", action="store_true", help="encode the output linear -> sRGB")
    ap.add_argument("--light", type=float, default=3.0, help="directional light intensity (at the camera)")
    ap.add_argument("--ambient", type=float, default=0.3, help="ambient light level")
    ap.add_argument("--masks", action="store_true", help="also write <out>_masks/mask_<i>.png (alpha, 0-255)")
    ap.add_argument("--patch-cells", type=int, default=24, help="Voronoi cells of --texture patches")
    ap.add_argument("--refine", choices=["size", "edges"], default="size",
                    help="subdivision for --texture procedural: size (trimesh subdivide_to_size, the Thingi10K renders) "
                         "or edges (split only long edges: meshes with long thin faces, ShapeNet)")
    ap.add_argument("--labels", action="store_true",
                    help="with --texture original and --check-against: write face-index images instead of photos: "
                         "RGB PNG at size x supersample, pixel = R + 256 G + 65536 B = 1 + index of the face the "
                         "photos show among the faces of all parts as drawn (baked_copy, in file order; colour_"
                         "boundary_check.material_colour_mesh stacks them the same way), 0 = background "
                         "(scripts/colour_boundary_check.py reads them for ShapeNet's material boundaries). Faces that coincide resolve by a draw order that changes between "
                         "processes, so each view is drawn in two opposite orders, as labels (unlit, black/white bit "
                         "planes, label_mesh) and as photos, and each pixel takes the order whose photo matches the "
                         "photo in --check-against; render.json records how well the better order matches")
    ap.add_argument("--check-against", default="",
                    help="with --labels: folder of the photos the labels belong to (the scene's images_tex)")
    ap.add_argument("--two-sided", action="store_true",
                    help="draw every face with both windings (meshes with inconsistent winding, e.g. ShapeNet)")
    ap.add_argument("--poses-name", default="gt_cam_poses.npy",
                    help="file name of the poses in the scene dir; anything else leaves gt_transform.json alone")
    ap.add_argument("--preset", choices=["none", "grid"], default="none",
                    help="grid: light 9, ambient 0.9, supersample 3, which reproduce the Mac renders (data/scenes, "
                         "data/scenes_low; nominal light 3, ambient 0.3 there) on the Grid's OSMesa: interior pixels "
                         "within 1.2 of 255 levels, silhouettes within 6 (docs/results/2026-12-10_rigs.md)")
    args = ap.parse_args()
    if args.preset == "grid":
        args.light, args.ambient, args.supersample = 9.0, 0.9, 3

    import pyrender
    from PIL import Image

    mesh = trimesh.load(args.mesh, force="mesh")
    transform = normalise(mesh, args.up)
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[args.ambient] * 3)
    seg = []                                  # --labels: (node, photo mesh, drawn trimesh, first face index, faces)
    if args.labels and not args.check_against:
        raise SystemExit("--labels needs --check-against: the photos decide which of two coinciding faces shows")
    if args.labels and args.texture != "original":
        raise SystemExit("--labels needs --texture original")
    if args.texture in ("original", "maps"):
        # same normalisation applied to every textured part of the file, so the render matches gt_normalized.ply
        src = trimesh.load(args.mesh, force="scene")
        m = np.eye(4)
        m[:3, :3] = transform["scale"] * np.asarray(transform["rotation"])
        m[:3, 3] = -transform["scale"] * np.asarray(transform["centre_after_rotation"])
        for geom in src.dump(concatenate=False):
            if not isinstance(geom, trimesh.Trimesh) or not len(geom.faces):   # as colour_boundary_check reads them
                continue
            g = geom.copy()
            g.apply_transform(m)
            if args.texture == "maps":                  # the file's material and texture map, sampled per pixel
                scene.add(pyrender.Mesh.from_trimesh(g, smooth=False))
                continue
            part = baked_copy(g)
            drawn = two_sided(part) if args.two_sided else part
            node = scene.add(pyrender.Mesh.from_trimesh(drawn, smooth=False))
            if args.labels:
                first = seg[-1][3] + seg[-1][4] if seg else 1             # 0 is the background
                seg.append((node, node.mesh, drawn, first, len(part.faces)))
        if args.labels and seg[-1][3] + seg[-1][4] >= 2 ** 24:
            raise SystemExit(f"--labels codes 2^24 - 1 faces, the parts have {seg[-1][3] + seg[-1][4] - 1}")
    else:
        render_mesh = (textured_copy(mesh, args.seed, refine=args.refine) if args.texture == "procedural" else
                       patched_copy(mesh, args.seed, args.patch_cells) if args.texture == "patches" else mesh)
        scene.add(pyrender.Mesh.from_trimesh(two_sided(render_mesh) if args.two_sided else render_mesh, smooth=False))
    cam = pyrender.PerspectiveCamera(yfov=np.deg2rad(40))
    ss = max(1, args.supersample)
    renderer = pyrender.OffscreenRenderer(args.size * ss, args.size * ss)

    def down(img: np.ndarray) -> np.ndarray:
        """uint8 render at size x ss -> float [0, 1] at size, box-averaged (in the shader's output space)."""
        x = img.astype(np.float64) / 255.0
        return x.reshape(args.size, ss, args.size, ss, -1).mean((1, 3)) if ss > 1 else x

    def encode(x: np.ndarray) -> np.ndarray:
        """float [0, 1] -> uint8, through the sRGB transfer curve with --srgb."""
        if args.srgb:
            x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, 1), 1 / 2.4) - 0.055)
        return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    elevations = [float(e) for e in args.elevations.split(",")]
    poses = multi_ring_poses(args.n, elevations, radius=3.0, offset_deg=args.azimuth_offset)
    label_info = {}
    if args.labels:
        ref = [np.asarray(Image.open(Path(args.check_against) / f"view_{i:03d}.png").convert("RGB"), np.int16)
               for i in range(len(poses))]
        n_groups = max(1, int(np.ceil(np.log2(seg[-1][3] + seg[-1][4]) / 3)))   # 3 bits per render
        idx = {}                                        # (order, view) -> face index + 1 at size x ss
        diff = {}                                       # (order, view) -> photo difference to ref, per pixel
        for rev in (False, True):
            set_draw_order(renderer, rev)
            for g in range(n_groups):                   # labels: unlit, black background, no light
                for node, _, drawn, first, n_faces in seg:
                    node.mesh = label_mesh(drawn, first, n_faces, g)   # same nodes: the photo meshes' draw order
                scene.ambient_light, scene.bg_color = np.ones(3), np.array([0.0, 0.0, 0.0, 1.0])
                for i, pose in enumerate(poses):
                    cam_node = scene.add(cam, pose=pose)
                    bits = renderer.render(scene)[0][..., :3] > 127
                    plane = sum(bits[..., c].astype(np.uint32) << (3 * g + c) for c in range(3))
                    idx[rev, i] = plane if g == 0 else idx[rev, i] | plane
                    scene.remove_node(cam_node)
            for node, photo_mesh, *_ in seg:            # photos, lit as the training photos were
                node.mesh = photo_mesh
            scene.ambient_light, scene.bg_color = np.full(3, args.ambient), np.array([1.0, 1.0, 1.0, 1.0])
            for i, pose in enumerate(poses):
                cam_node = scene.add(cam, pose=pose)
                light = scene.add(pyrender.DirectionalLight(intensity=args.light), pose=pose)
                diff[rev, i] = np.abs(encode(down(renderer.render(scene)[0]))[..., :3].astype(np.int16) - ref[i]).max(-1)
                scene.remove_node(cam_node)
                scene.remove_node(light)
        set_draw_order(renderer, False)
        ties, rev_share, resid, resid_fwd = [], [], [], []
        for i in range(len(poses)):
            use_rev = diff[True, i] < diff[False, i]     # per output pixel: the order whose photo matches ref
            up = np.repeat(np.repeat(use_rev, ss, 0), ss, 1)
            lab = np.where(up, idx[True, i], idx[False, i]).astype(np.uint32)
            Image.fromarray(np.stack([(lab >> s_) & 255 for s_ in (0, 8, 16)], -1).astype(np.uint8)).save(
                out / f"view_{i:03d}.png")
            drawn_px = (idx[False, i] > 0) | (idx[True, i] > 0)
            ties.append(float((idx[False, i] != idx[True, i])[drawn_px].mean()))
            rev_share.append(float(up[drawn_px].mean()))
            resid.append(float((np.minimum(diff[False, i], diff[True, i]) > 2).mean()))
            resid_fwd.append(float((diff[False, i] > 2).mean()))
        label_info = {"against": args.check_against, "faces": int(seg[-1][3] + seg[-1][4] - 1), "bit_groups": n_groups,
                      "tie_share_max": max(ties), "reversed_share_max": max(rev_share),
                      "photo_mismatch_one_order_max": max(resid_fwd), "photo_mismatch_resolved_max": max(resid),
                      "photo_mismatch_resolved_mean": float(np.mean(resid))}
        print(f"[render] labels: coinciding faces on up to {100 * max(ties):.2f}% of drawn pixels; photos differ from "
              f"{args.check_against} on up to {100 * max(resid_fwd):.2f}% of pixels in one draw order, "
              f"{100 * max(resid):.3f}% with the better order per pixel (mean {100 * np.mean(resid):.3f}%)")
    for i, pose in enumerate([] if args.labels else poses):
        cam_node = scene.add(cam, pose=pose)
        light = scene.add(pyrender.DirectionalLight(intensity=args.light), pose=pose)
        color = down(renderer.render(scene)[0])
        Image.fromarray(encode(color)).save(out / f"view_{i:03d}.png")
        if args.masks:
            scene.bg_color = np.array([0.0, 0.0, 0.0, 1.0])
            black = down(renderer.render(scene)[0])
            scene.bg_color = np.array([1.0, 1.0, 1.0, 1.0])
            alpha = 1.0 - (color - black).mean(-1)
            mask_dir = out.parent / f"{out.name}_masks"
            mask_dir.mkdir(exist_ok=True)
            Image.fromarray(np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8)).save(mask_dir / f"mask_{i:03d}.png")
        scene.remove_node(cam_node)
        scene.remove_node(light)
    renderer.delete()

    scene_dir = out.parent
    np.save(scene_dir / args.poses_name, np.stack(poses))
    folder_meta = {"texture": args.texture, "labels": bool(args.labels), "parts": len(seg) or None,
                   "refine": args.refine, "seed": args.seed, "poses": args.poses_name, "supersample": ss,
                   "srgb": bool(args.srgb), "light": args.light, "ambient": args.ambient, "renderer": f"pyrender {pyrender.__version__}, PyOpenGL platform "
                   f"{os.environ.get('PYOPENGL_PLATFORM', 'default')}",
                   "elevations": elevations, "views_per_ring": args.n, "azimuth_offset_deg": args.azimuth_offset}
    if args.texture == "patches":
        folder_meta["patch_cells"] = args.patch_cells
    if label_info:
        folder_meta["label_check"] = label_info
    if args.poses_name != "gt_cam_poses.npy":                     # extra views of an existing scene
        (out / "render.json").write_text(json.dumps(folder_meta, indent=2))
        print(f"[render] {len(poses)} views ({args.texture}) -> {out}, poses {scene_dir / args.poses_name}")
        return
    mesh.export(scene_dir / "gt_normalized.ply")
    # scene-level: geometry + camera rig only (identical for grey and textured renders of the same mesh)
    meta = {**transform, "source_mesh": str(args.mesh), "up": args.up, "elevations": elevations,
            "views_per_ring": args.n, "yfov_deg": 40, "size": args.size}
    (scene_dir / "gt_transform.json").write_text(json.dumps(meta, indent=2))
    # folder-level: what these particular images look like
    (out / "render.json").write_text(json.dumps(folder_meta, indent=2))
    print(f"[render] {len(poses)} views ({args.texture}) -> {out}")


if __name__ == "__main__":
    main()
