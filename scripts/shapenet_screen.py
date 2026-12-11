"""Screen ShapeNetCore v2 models for the step 3 evaluation objects (plan of 10 Dec): clearly different part colours and
no hidden interior parts, one object per category.

Usage (CPU node, render env):
    PYOPENGL_PLATFORM=osmesa .envs/render/bin/python scripts/shapenet_screen.py --root data/shapenet_raw \
        --synsets 03467517,03642806 [--per-synset 80] [--split-csv all.csv] [--out outputs/shapenet_screen]

Each candidate (<root>/<synset>/<id>/models/model_normalized.obj with its materials) is measured in the frame of
render_views.normalise (Y-up, unit sphere), as the renders see it:
- colour groups: every face gets the colour that render_views.baked_copy gives it (the material colour, or the
  texture sampled on a subdivided copy). Face colours are grouped greedily in CIELAB, largest area first; a colour
  joins the nearest group within --min-de. n_colours counts the groups with at least --min-share of the area;
- enclosed share: the share of the surface (area-uniform samples) that no camera on a sphere of --sphere-views
  directions around the object sees (depth test, faces drawn two-sided). These are interior or sealed-in parts, which
  no rig could photograph;
- unseen by the rig: the same test for the cameras of the 24-view rig of step 1 (3 rings x 8 at 20, 50 and -10
  degrees), i.e. the unobserved surface to expect;
- faces, connected parts, textured share of the area, and a thumbnail (<out>/thumbs/).

--merge <out folders> merges the screen.csv of several screens (one per synset, run in parallel) and picks from
all of them. Writes <out>/screen.csv and, per synset, a contact sheet of the best candidates (<out>/sheet_<synset>.png).
Eligible: enclosed share <= --max-enclosed, n_colours >= --min-colours and transparent materials (alpha < 0.95;
rendered opaque) on at most --max-transparent of the area. Rank: n_colours (more first), then unseen
share (less first). The suggested pick is the best eligible model of each synset, for the --pick best synsets.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_dataset import find_models  # noqa: E402
from render_views import baked_copy, look_at, multi_ring_poses, normalise, two_sided  # noqa: E402

RIG = {"n": 8, "elevations": [20.0, 50.0, -10.0], "radius": 3.0}   # the 24-view rig of step 1 (data/scenes_r24)
YFOV = np.deg2rad(40)                                                # render_views.py's camera
FIELDS = ["synset", "model_id", "eligible", "n_colours", "colour_shares", "colours_hex", "enclosed_share",
          "unseen_by_rig", "textured_share", "transparent_share", "faces", "parts", "screen_s", "error"]
OPAQUE = 242                       # material alpha (0-255) below this counts as transparent (glTF alpha < 0.95)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], shape (n, 3) -> CIELAB (D65 white)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def colour_groups(rgb: np.ndarray, area: np.ndarray, min_share: float = 0.05, min_de: float = 25.0) -> list[dict]:
    """Group face colours (sRGB in [0, 1]) by area, greedily in CIELAB.

    Colours are binned at 4 Lab units; bins are visited largest area first, and a bin joins the nearest group whose
    anchor (its first bin) lies within min_de, otherwise it starts a new group, so anchors are at least min_de apart.
    Returns the groups with at least min_share of the total area, largest first, as {"share", "rgb", "lab"}.
    """
    keep = area > 0
    rgb, area = np.clip(rgb[keep], 0, 1), area[keep]
    lab = srgb_to_lab(rgb)
    _, inv = np.unique(np.round(lab / 4).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    w = np.bincount(inv, weights=area)
    lab_c = np.stack([np.bincount(inv, weights=area * lab[:, k]) for k in range(3)], 1) / w[:, None]
    rgb_c = np.stack([np.bincount(inv, weights=area * rgb[:, k]) for k in range(3)], 1) / w[:, None]
    groups: list[list] = []                       # anchor lab, area, area-weighted rgb sum, area-weighted lab sum
    for i in np.argsort(-w, kind="stable"):
        d = [np.linalg.norm(lab_c[i] - g[0]) for g in groups]
        if d and min(d) < min_de:
            g = groups[int(np.argmin(d))]
            g[1] += w[i]
            g[2] = g[2] + w[i] * rgb_c[i]
            g[3] = g[3] + w[i] * lab_c[i]
        else:
            groups.append([lab_c[i], w[i], w[i] * rgb_c[i], w[i] * lab_c[i]])
    total = area.sum()
    out = [{"share": g[1] / total, "rgb": g[2] / g[1], "lab": g[3] / g[1]} for g in groups if g[1] >= min_share * total]
    return sorted(out, key=lambda g: -g["share"])


def sphere_poses(n: int, radius: float = 3.0) -> list[np.ndarray]:
    """n cameras on a Fibonacci sphere around the origin, all looking at it."""
    i = np.arange(n) + 0.5
    y = 1 - 2 * i / n
    r = np.sqrt(1 - y ** 2)
    phi = np.pi * (3 - np.sqrt(5)) * i
    dirs = np.stack([r * np.cos(phi), y, r * np.sin(phi)], 1)
    return [look_at(radius * d, np.zeros(3), up=np.array([0.0, 0.0, 1.0]) if abs(d[1]) > 0.999 else np.array([0.0, 1.0, 0.0]))
            for d in dirs]


def seen_mask(points: np.ndarray, depth: np.ndarray, pose: np.ndarray, yfov: float = YFOV, tol: float = 0.02) -> np.ndarray:
    """Which points one camera sees, from its depth map.

    depth: pyrender's linear depth (0 = background) for a camera-to-world pose in the OpenGL convention (looking down
    -Z, image row 0 at the top). A point is seen if it projects inside the image and lies no deeper than the surface
    there plus tol; the depth is the largest of the 3 x 3 pixels around it, so samples on silhouettes count as seen.
    """
    h, w = depth.shape
    f = 0.5 * h / np.tan(yfov / 2)
    pc = (points - pose[:3, 3]) @ pose[:3, :3]
    z = -pc[:, 2]
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    u = np.floor(f * pc[:, 0] / zs + w / 2).astype(np.int64)
    v = np.floor(-f * pc[:, 1] / zs + h / 2).astype(np.int64)
    inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    pad = np.pad(depth, 1)
    dmax = np.max([pad[i:i + h, j:j + w] for i in range(3) for j in range(3)], axis=0)
    d = np.zeros(len(points))
    d[inside] = dmax[v[inside], u[inside]]
    return inside & (d > 0) & (z <= d + tol)


def seen_by(mesh: trimesh.Trimesh, points: np.ndarray, poses: list[np.ndarray], size: int = 384) -> np.ndarray:
    """Points seen by at least one camera (pyrender depth maps of the two-sided mesh: depth-only passes always cull
    back faces)."""
    import pyrender
    scene = pyrender.Scene()
    scene.add(pyrender.Mesh.from_trimesh(two_sided(trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)),
                                         smooth=False))
    cam = pyrender.PerspectiveCamera(yfov=YFOV)
    renderer = pyrender.OffscreenRenderer(size, size)
    flags = pyrender.RenderFlags.DEPTH_ONLY
    seen = np.zeros(len(points), bool)
    try:
        for pose in poses:
            node = scene.add(cam, pose=pose)
            seen |= seen_mask(points, renderer.render(scene, flags=flags), pose)
            scene.remove_node(node)
    finally:
        renderer.delete()
    return seen


def thumbnail(parts: list[trimesh.Trimesh], size: int = 256) -> np.ndarray:
    """One colour view (20 degrees up, 45 degrees round, the grid preset's light), faces drawn two-sided."""
    import pyrender
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.9] * 3)
    for p in parts:
        scene.add(pyrender.Mesh.from_trimesh(two_sided(p), smooth=False))
    pose = multi_ring_poses(8, [20.0], radius=3.0)[1]
    scene.add(pyrender.PerspectiveCamera(yfov=YFOV), pose=pose)
    scene.add(pyrender.DirectionalLight(intensity=9.0), pose=pose)
    renderer = pyrender.OffscreenRenderer(size, size)
    try:
        return renderer.render(scene)[0][:, :, :3]
    finally:
        renderer.delete()


def load_normalised(path: Path) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh]]:
    """(geometry, textured parts) in render_views.normalise's frame (Y-up), as render_views.py renders --texture
    original."""
    src = trimesh.load(path, force="scene")
    parts = [g for g in src.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not parts:
        raise ValueError("no triangles")
    mesh = trimesh.util.concatenate([trimesh.Trimesh(g.vertices, g.faces, process=False) for g in parts])
    tf = normalise(mesh, "y")
    m = np.eye(4)
    m[:3, :3] = tf["scale"] * np.asarray(tf["rotation"])
    m[:3, 3] = -tf["scale"] * np.asarray(tf["centre_after_rotation"])
    out = []
    for g in parts:
        g = g.copy()
        g.apply_transform(m)
        out.append(g)
    return mesh, out


def screen_model(path: Path, sphere: list[np.ndarray], rig: list[np.ndarray], args: argparse.Namespace,
                 thumb_path: Path | None = None) -> dict:
    """All measures of one model (see the module docstring)."""
    t0 = time.time()
    mesh, parts = load_normalised(path)
    baked = [baked_copy(p, max_edge=args.bake_edge) for p in parts]
    rgb = np.concatenate([np.asarray(b.visual.face_colors, np.float64)[:, :3] / 255.0 for b in baked])
    area = np.concatenate([b.area_faces for b in baked])
    textured = sum(p.area for p, b in zip(parts, baked) if getattr(getattr(p.visual, "material", None), "image", None)
                   is not None)
    transparent = sum(p.area for p in parts if material_alpha(p) < OPAQUE)   # rendered opaque, but glass in reality
    groups = colour_groups(rgb, area, args.min_share, args.min_de)
    pts, _ = trimesh.sample.sample_surface(mesh, args.samples, seed=args.seed)
    enclosed = 1.0 - seen_by(mesh, pts, sphere, args.size).mean()
    unseen = 1.0 - seen_by(mesh, pts, rig, args.size).mean()
    merged = trimesh.Trimesh(mesh.vertices, mesh.faces)                  # merges duplicate vertices for the part count
    n_parts = len(trimesh.graph.connected_components(merged.face_adjacency, nodes=np.arange(len(merged.faces)),
                                                     min_len=1))
    if thumb_path is not None:
        from PIL import Image
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(thumbnail(baked)).save(thumb_path)
    hexes = ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in g["rgb"]) for g in groups]
    return {"n_colours": len(groups), "colour_shares": ";".join(f"{g['share']:.3f}" for g in groups),
            "colours_hex": ";".join(hexes), "enclosed_share": round(float(enclosed), 4),
            "unseen_by_rig": round(float(unseen), 4), "textured_share": round(float(textured / max(mesh.area, 1e-12)), 3),
            "transparent_share": round(float(transparent / max(mesh.area, 1e-12)), 4),
            "faces": len(mesh.faces), "parts": n_parts, "screen_s": round(time.time() - t0, 1), "error": "",
            "eligible": bool(enclosed <= args.max_enclosed and len(groups) >= args.min_colours
                             and transparent <= args.max_transparent * max(mesh.area, 1e-12))}


def material_alpha(part: trimesh.Trimesh) -> int:
    """The alpha (0-255) of a part's material colour; 255 without a material colour."""
    c = np.asarray(getattr(getattr(part.visual, "material", None), "main_color", [0, 0, 0, 255])).ravel()
    return int(c[3]) if len(c) > 3 else 255


def rank_key(row: dict) -> tuple:
    """Eligible first, then more colour groups, then less surface unseen by the rig."""
    unseen = row.get("unseen_by_rig")
    # a share of exactly 0.0 is the best value, not a missing one (`or 1.0` ranked such models last; fixed 11 Dec,
    # after the per-synset passes of job 43653609; the merge, which reads the values as strings, ranked correctly)
    return (not row.get("eligible"), -int(row.get("n_colours") or 0),
            float(unseen) if unseen not in (None, "") else 1.0)


def best_per_synset(rows: list[dict], k: int) -> tuple[dict[str, list[dict]], list[dict]]:
    """Rows of each synset in rank order, and the suggested pick: the best eligible model of each synset, the k best
    of those."""
    by_syn: dict[str, list[dict]] = {}
    for r in rows:
        by_syn.setdefault(r["synset"], []).append(r)
    ranked = {s: sorted(rs, key=rank_key) for s, rs in sorted(by_syn.items())}
    best = [rs[0] for rs in ranked.values() if rs[0].get("eligible")]
    return ranked, sorted(best, key=rank_key)[:k]


def read_rows(path: Path) -> list[dict]:
    """screen.csv rows, with eligible as a bool (the other fields stay strings; rank_key converts them)."""
    with open(path, newline="") as fh:
        return [{**r, "eligible": r["eligible"] == "True"} for r in csv.DictReader(fh)]


def write_pick(rows: list[dict], out: Path, k: int) -> list[dict]:
    """Print the per-synset summary and write <out>/pick.txt; returns the pick."""
    ranked, pick = best_per_synset(rows, k)
    for s, rs in ranked.items():
        n_ok = sum(bool(r["eligible"]) for r in rs)
        print(f"[shapenet_screen] {s}: {n_ok} of {len(rs)} eligible" +
              (f"; best {rs[0]['model_id']} ({rs[0]['n_colours']} colours, unseen {float(rs[0]['unseen_by_rig']):.3f})"
               if n_ok else ""))
    (out / "pick.txt").write_text("".join(f"{r['synset']}/{r['model_id']}\n" for r in pick))
    print(f"[shapenet_screen] suggested pick ({len(pick)}): " + ", ".join(f"{r['synset']}/{r['model_id']}" for r in pick)
          + f" -> {out / 'pick.txt'}")
    return pick


def contact_sheet(rows: list[dict], thumbs: Path, out: Path, k: int) -> None:
    """The k best rows of one synset as a grid of thumbnails with their measures."""
    from PIL import Image, ImageDraw
    rows = [r for r in rows if (thumbs / f"{r['synset']}_{r['model_id']}.png").exists()][:k]
    if not rows:
        return
    cols, tw, th = min(4, len(rows)), 256, 256 + 36
    sheet = Image.new("RGB", (cols * tw, -(-len(rows) // cols) * th), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(Image.open(thumbs / f"{r['synset']}_{r['model_id']}.png"), (x, y))
        draw.text((x + 4, y + 258), f"{r['model_id'][:18]} {'ok' if r['eligible'] else 'no'}", fill="black")
        draw.text((x + 4, y + 272), f"{r['n_colours']} colours, enclosed {100 * float(r['enclosed_share']):.1f}%, "
                  f"unseen {100 * float(r['unseen_by_rig']):.1f}%", fill="black")
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="ShapeNetCore v2 root: <root>/<synset>/<id>/models/...")
    ap.add_argument("--synsets", default="", help="comma-separated synset ids (default: every synset under --root)")
    ap.add_argument("--per-synset", type=int, default=80, help="random candidates per synset (seeded; 0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-csv", default="", help="optional ShapeNet split file (columns synsetId, modelId, split)")
    ap.add_argument("--split", default="test", help="split to draw from when --split-csv is given")
    ap.add_argument("--exclude", default="", help="file of synset/model_id lines to skip")
    ap.add_argument("--samples", type=int, default=20_000, help="area-uniform surface samples for the depth tests")
    ap.add_argument("--size", type=int, default=384, help="depth map size in pixels")
    ap.add_argument("--sphere-views", type=int, default=100)
    ap.add_argument("--bake-edge", type=float, default=0.015, help="texture sampling edge (render_views.py's default)")
    ap.add_argument("--min-share", type=float, default=0.05)
    ap.add_argument("--min-de", type=float, default=25.0, help="CIELAB distance between colour groups")
    ap.add_argument("--min-colours", type=int, default=3)
    ap.add_argument("--max-enclosed", type=float, default=0.01)
    ap.add_argument("--max-transparent", type=float, default=0.01, help="largest area share of transparent materials")
    ap.add_argument("--merge", nargs="*", default=None,
                    help="instead of screening: merge the screen.csv of these --out folders (one screen per synset, "
                         "run in parallel) into <out>/screen.csv and pick from all of them")
    ap.add_argument("--sheet", type=int, default=12, help="candidates per contact sheet")
    ap.add_argument("--pick", type=int, default=5, help="synsets in the suggested pick")
    ap.add_argument("--out", default="outputs/shapenet_screen")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.merge is not None:
        rows = [r for d in args.merge for r in read_rows(Path(d) / "screen.csv")]
        with open(out / "screen.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows({f: r.get(f, "") for f in FIELDS} for r in rows)
        write_pick(rows, out, args.pick)
        return
    models = find_models("shapenet", Path(args.root))
    wanted = {s for s in args.synsets.split(",") if s}
    if wanted:
        models = [m for m in models if m[0] in wanted]
    if args.split_csv:
        with open(args.split_csv) as fh:
            keep = {(r["synsetId"].zfill(8), r["modelId"]) for r in csv.DictReader(fh) if r["split"] == args.split}
        models = [m for m in models if (m[0], m[1]) in keep]
    if args.exclude:
        skip = {ln.strip() for ln in Path(args.exclude).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
        models = [m for m in models if f"{m[0]}/{m[1]}" not in skip]
    rng = np.random.default_rng(args.seed)
    by_syn: dict[str, list] = {}
    for m in models:
        by_syn.setdefault(m[0], []).append(m)
    cand = []
    for s in sorted(by_syn):
        ms = [by_syn[s][i] for i in rng.permutation(len(by_syn[s]))]
        cand += ms[:args.per_synset] if args.per_synset > 0 else ms
    print(f"[shapenet_screen] {len(cand)} candidates in {len(by_syn)} synsets -> {out}", flush=True)

    sphere = sphere_poses(args.sphere_views, RIG["radius"])
    rig = multi_ring_poses(RIG["n"], RIG["elevations"], radius=RIG["radius"])
    rows = []
    with open(out / "screen.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for k, (syn, mid, path) in enumerate(cand):
            row = {"synset": syn, "model_id": mid}
            try:
                row.update(screen_model(path, sphere, rig, args, out / "thumbs" / f"{syn}_{mid}.png"))
            except Exception as err:                                   # broken files are recorded, not fatal
                row.update({"eligible": False, "error": f"{type(err).__name__}: {err}"[:200]})
            wr.writerow({f: row.get(f, "") for f in FIELDS})
            fh.flush()
            rows.append(row)
            print(f"[{k + 1}/{len(cand)}] {syn}/{mid}: " + (row["error"] or
                  f"{row['n_colours']} colours, enclosed {row['enclosed_share']:.3f}, unseen {row['unseen_by_rig']:.3f}, "
                  f"{row['faces']:,} faces, {row['screen_s']} s"), flush=True)

    for s in sorted(by_syn):
        contact_sheet(sorted([r for r in rows if r["synset"] == s], key=rank_key), out / "thumbs",
                      out / f"sheet_{s}.png", args.sheet)
    write_pick(rows, out, args.pick)


if __name__ == "__main__":
    main()
