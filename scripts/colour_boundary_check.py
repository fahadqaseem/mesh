"""In-surface colour-boundary test for Route A runs, with a control (step 2 of the plan of 10 Dec).

The question: with a hard-edged colour pattern in the photos, do mesh edges move onto the colour boundaries?
tsplus_mesh_eval.colour_boundary answers with 3D distances. The boundaries lie on the GT surface, so a vertex that only
moves towards the surface (lower Chamfer) also gets closer to them, colour or not. Here every vertex and edge sample is
first projected onto the GT surface (exact closest point), so only motion along the surface counts. The same numbers
for runs whose photos have no colour edges (the procedural texture of the same shape, same boundary curves) are the
control: the patch effect is patch minus control.

ShapeNet scenes (shapenet_*, step 3; 11 Dec plan item 1): the boundaries are those of the GT's own material colours
(material_boundary): each GT surface sample takes the material colour of the triangle the 24 training cameras actually
see at that spot (ray casting; coincident layers such as decals over a base resolve to the visible one; samples no view
sees are left out), materials closer than 10 CIELAB units count as one colour, and every pair of neighbouring samples
with different colours gives a boundary point (their midpoint). The control is the same object rendered with the
procedural texture (token <scene>+proc), measured against the same material boundaries.

Usage:
    python scripts/colour_boundary_check.py --runs outputs/routeA2/thingi_105924/*_* outputs/routeA2/thingi_105924_patch/*_*
Writes <run>/colour_boundary.json (scripts/routeA2_report.py reads it) and prints one line per run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tsplus_mesh_eval import MOVED, NEAR_BOUNDARY, NEAR_CREASE, closest_on_gt, edge_samples, patch_boundary  # noqa: E402

from photo2mesh.eval.mesh_stats import flipped_faces  # noqa: E402
from photo2mesh.eval.protocol import unit_cube_transform  # noqa: E402
from photo2mesh.io import load_mesh  # noqa: E402


def material_colour_mesh(scene: Path, with_parts: bool = False):
    """GT mesh of a ShapeNet scene with each face's material colour (sRGB in [0, 1]), in the GT frame: the parts of the
    source file under gt_transform.json's normalisation, coloured as scripts/render_views.py --texture original draws
    them (render_views.baked_copy). with_parts: also each face's part index, in the order render_views --labels
    numbers the parts."""
    from render_views import baked_copy
    meta = json.loads((scene / "gt_transform.json").read_text())
    m = np.eye(4)
    m[:3, :3] = meta["scale"] * np.asarray(meta["rotation"])
    m[:3, 3] = -meta["scale"] * np.asarray(meta["centre_after_rotation"])
    V, F, C, P, off = [], [], [], [], 0
    for geom in trimesh.load(meta["source_mesh"], force="scene").dump(concatenate=False):
        if not isinstance(geom, trimesh.Trimesh) or not len(geom.faces):
            continue
        g = geom.copy()
        g.apply_transform(m)
        b = baked_copy(g)
        V.append(np.asarray(b.vertices, np.float64))
        F.append(np.asarray(b.faces, np.int64) + off)
        C.append(np.asarray(b.visual.face_colors, np.float64)[:, :3] / 255.0)
        P.append(np.full(len(b.faces), len(P), np.int64))
        off += len(b.vertices)
    if with_parts:
        return np.vstack(V), np.vstack(F), np.vstack(C), np.concatenate(P)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def colour_labels(rgb: np.ndarray, min_de: float = 10.0) -> np.ndarray:
    """Colour group per row: colours closer than min_de in CIELAB (single linkage) share a group."""
    from shapenet_screen import srgb_to_lab
    lab = srgb_to_lab(np.clip(rgb, 0, 1))
    uniq, inv = np.unique(np.round(lab / 2) * 2, axis=0, return_inverse=True)     # 2-unit bins
    parent = np.arange(len(uniq))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(uniq)):
        near = np.flatnonzero(np.linalg.norm(uniq[i + 1:] - uniq[i], axis=1) < min_de) + i + 1
        for j in near:
            parent[root(int(j))] = root(i)
    roots = np.array([root(i) for i in range(len(uniq))])
    _, lab_u = np.unique(roots, return_inverse=True)
    return lab_u.ravel()[inv.ravel()]


def material_boundary(scene: Path, n: int = 1_000_000, k: int = 8, min_de: float = 10.0, tol: float = 2e-3,
                      seed: int = 0) -> tuple[np.ndarray, dict]:
    """Points on the GT surface where the visible material colour changes (see the module docstring); tol: the first
    hit of a camera ray counts as the sample itself within this distance (GT units, object in the unit sphere)."""
    import open3d as o3d
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gt_regions import project
    V, F, C = material_colour_mesh(scene)
    lab_f = colour_labels(C, min_de)
    # Which material a camera sees: from the face-index images of render_views.py --labels when the scene has them
    # (labels_tex/), else from the first ray hit. ShapeNet models often hold coincident faces of different materials
    # (11 Dec: on 13-100% of the drawn pixels of the five step 3 objects); a ray picks one of them arbitrarily, the
    # renderer the one it draws first, so only the label images, matched to the photos, agree with them (the ray
    # labels drew boundaries across the guitar's plain body and the bench's slats).
    lab_dir = scene / "labels_tex"
    poses = np.load(scene / "gt_cam_poses.npy")
    use_labels = lab_dir.is_dir() and all((lab_dir / f"view_{k:03d}.png").exists() for k in range(len(poses)))
    if use_labels:
        n_lab = json.loads((lab_dir / "render.json").read_text()).get("label_check", {}).get("faces")
        if n_lab != len(F):
            raise SystemExit(f"{lab_dir}: labels index {n_lab} faces, the material mesh has {len(F)}: render again")
    p, fi = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), n, seed=seed)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    meta = json.loads((scene / "gt_transform.json").read_text())
    size = int(meta["size"])
    f = (size / 2) / np.tan(np.deg2rad(meta["yfov_deg"]) / 2)
    votes = np.zeros((len(p), int(lab_f.max()) + 1), np.int32)
    for k, c2w in enumerate(poses):
        c = c2w[:3, 3]
        u, v, ins = project(p, c, c2w[:3, :3].T, f, size)
        idx = np.flatnonzero(ins)
        d = p[idx] - c
        dist = np.linalg.norm(d, axis=1)
        ans = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c, d.shape), d / dist[:, None]], 1)
                                           .astype(np.float32)))
        t, prim = ans["t_hit"].numpy(), ans["primitive_ids"].numpy().astype(np.int64)
        vis = np.isfinite(t) & (np.abs(t - dist) < tol)
        if use_labels:
            L = np.asarray(Image.open(lab_dir / f"view_{k:03d}.png").convert("RGB"), np.int64)
            code = L[..., 0] + 256 * L[..., 1] + 65536 * L[..., 2]       # face index + 1, 0 = none
            r = code.shape[1] / size                                      # label images are at the supersampled size
            iu = np.clip((u[idx] * r).astype(np.int64), 0, code.shape[1] - 1)
            iv = np.clip((v[idx] * r).astype(np.int64), 0, code.shape[0] - 1)
            q = code[iv, iu] - 1
            ok = vis & (q >= 0) & (q < len(lab_f))
            np.add.at(votes, (idx[ok], lab_f[q[ok]]), 1)
        else:
            np.add.at(votes, (idx[vis], lab_f[prim[vis]]), 1)
    seen = votes.sum(1) > 0
    q, lab_p = p[seen], votes[seen].argmax(1)
    _, nb = cKDTree(q).query(q, k=k + 1)
    i = np.repeat(np.arange(len(q)), k)
    j = nb[:, 1:].ravel()
    keep = (i < j) & (lab_p[i] != lab_p[j])
    bp = 0.5 * (q[i[keep]] + q[j[keep]])
    own = lab_f[fi][seen]
    info = {"labels": "render (labels_tex)" if use_labels else "first ray hit",
            "colour_groups": int(lab_f.max()) + 1, "seen_share": float(seen.mean()),
            "visible_differs_from_own_share": float((own != lab_p).mean()), "boundary_points": int(len(bp)),
            "visible_group_shares": [float(x) for x in np.bincount(lab_p, minlength=votes.shape[1]) / len(lab_p)]}
    return bp, info


def edges_of_flipped(f: np.ndarray, e: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """For each unique edge (rows of e: sorted vertex pairs in lexicographic order, as edge_samples returns them):
    does a flipped face (flip: bool per face) touch it?"""
    fe = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)   # row j: an edge of face j % F
    nv = int(max(f.max(), e.max())) + 1
    key_e, key_f = e[:, 0].astype(np.int64) * nv + e[:, 1], fe[:, 0].astype(np.int64) * nv + fe[:, 1]
    pos = np.searchsorted(key_e, key_f)                                 # key_e ascends: e is in lexicographic order
    assert np.array_equal(key_e[pos], key_f), "a face edge is missing from e"
    out = np.zeros(len(e), bool)
    np.logical_or.at(out, pos, np.tile(flip, 3))
    return out


def in_surface(gt, bp_tree: cKDTree, v0: np.ndarray, v1: np.ndarray, f: np.ndarray, scale: float) -> dict:
    """Boundary measures on the GT-projected mesh, before (v0) and after (v1); distances in % of the object size.

    After training, the on-boundary share is also given over the edges no flipped face touches (folds piled up on a
    boundary count there only through flipped faces), with the total edge length before and after.
    """
    out = {}
    p0, _, _ = closest_on_gt(gt, v0)
    p1, _, _ = closest_on_gt(gt, v1)
    flip = flipped_faces(v0, v1, f)
    for tag, v in (("before", v0), ("after", v1)):
        es, w, e, idx = edge_samples(v, f, 0.002 / scale, return_edges=True)
        ps, _, _ = closest_on_gt(gt, es)
        d_bnd, _ = bp_tree.query(ps)                                   # projected edge sample -> nearest boundary
        d_edge, _ = cKDTree(ps).query(bp_tree.data)                    # boundary -> nearest projected edge sample
        on = d_bnd * scale < NEAR_BOUNDARY
        out[f"boundary_to_edge_mean_{tag}"] = float(d_edge.mean() * scale * 100)
        out[f"edge_length_on_boundary_{tag}"] = float(w[on].sum() / w.sum())
        out[f"edge_length_{tag}"] = float(w.sum() * scale)              # protocol units (object size 1)
        if tag == "after":
            fl = edges_of_flipped(f, e, flip)[idx]                      # sample lies on an edge of a flipped face
            out["edge_length_share_flipped_after"] = float(w[fl].sum() / w.sum())
            out["edge_length_on_boundary_after_unflipped"] = float(w[on & ~fl].sum() / w[~fl].sum()) if (~fl).any() else None
            out["on_boundary_length_share_flipped_after"] = float(w[on & fl].sum() / w[on].sum()) if on.any() else None
    d0, _ = bp_tree.query(p0)
    d1, _ = bp_tree.query(p1)
    near = d0 * scale < NEAR_CREASE
    slid = np.linalg.norm(p1 - p0, axis=1) * scale > MOVED                  # moved along the surface
    sel = near & slid
    out.update({"near_vertices": int(near.sum()), "near_slid_vertices": int(sel.sum()),
                "near_vertex_dist_before": float(d0[near].mean() * scale * 100) if near.any() else None,
                "near_vertex_dist_after": float(d1[near].mean() * scale * 100) if near.any() else None,
                "closer_share": float((d1[sel] < d0[sel]).mean()) if sel.any() else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="Route A run folders (<token dir>/<start>_<variant>)")
    ap.add_argument("--patch-cells", type=int, default=24)
    args = ap.parse_args()
    cache: dict[str, tuple] = {}
    for r in sorted(Path(x) for x in args.runs):
        if not (r / "eval.json").exists() or not (r / "tsplus_mesh.npz").exists():
            continue
        ev = json.loads((r / "eval.json").read_text())
        init = r.parent / f"init_{r.name.split('_')[0]}.npz"
        scene = ev["scene"]
        if scene not in cache:
            gt = load_mesh(Path(scene) / "gt_normalized.ply")
            if Path(scene).name.startswith("shapenet_"):                 # the GT's own material colours
                bp, binfo = material_boundary(Path(scene))
                print(f"[colour_boundary_check] {scene}: material boundaries {binfo}", flush=True)
            else:
                bp, binfo = patch_boundary(gt, n_cells=args.patch_cells), {"boundary": "patch cells"}
            cache[scene] = (gt, unit_cube_transform(gt)[1], cKDTree(bp), binfo)
        gt, scale, tree, binfo = cache[scene]
        a, b = np.load(init), np.load(r / "tsplus_mesh.npz")
        f = a["faces"].astype(np.int64)
        assert np.array_equal(f, b["faces"].astype(np.int64)), f"{r}: faces changed"
        res = {"texture": ev.get("texture"), "init": str(init), "boundary_info": binfo,
               **in_surface(gt, tree, a["vertices"].astype(np.float64), b["vertices"].astype(np.float64), f, scale)}
        (r / "colour_boundary.json").write_text(json.dumps(res, indent=2))
        c, u = res["closer_share"], res["edge_length_on_boundary_after_unflipped"]
        print(f"[colour_boundary_check] {r} ({res['texture']}): boundary -> edge {res['boundary_to_edge_mean_before']:.3f} -> "
              f"{res['boundary_to_edge_mean_after']:.3f}; on boundary {res['edge_length_on_boundary_before']:.3f} -> "
              f"{res['edge_length_on_boundary_after']:.3f} (unflipped edges only {'-' if u is None else f'{u:.3f}'}; "
              f"edge length x{res['edge_length_after'] / res['edge_length_before']:.2f}); closer "
              f"{'-' if c is None else f'{c:.2f}'} ({res['near_slid_vertices']} of {res['near_vertices']} near-boundary "
              "vertices slid)", flush=True)


if __name__ == "__main__":
    main()
