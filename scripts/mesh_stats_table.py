"""Side-by-side table (markdown) of runs: image metrics, time and memory from ts_stats.py's stats.json, and mesh
statistics from mesh_export.py's mesh_stats.json (`photo2mesh.eval.mesh_stats.mesh_report`).

    python scripts/mesh_stats_table.py TS+=outputs/ts_garden/tsplus_43616771 \
        "Mesh Splatting=outputs/meshsplat_garden/ms_43683042"
Each argument is label=run folder holding stats.json and mesh_stats.json (either may be missing).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(folder: Path) -> tuple[dict, dict]:
    def read(name: str) -> dict:
        p = folder / name
        return json.loads(p.read_text()) if p.exists() else {}
    return read("stats.json"), read("mesh_stats.json")


def rows(st: dict, ms: dict) -> dict[str, str]:
    """One column of the table: label -> formatted value ('' when unknown)."""
    def get(d: dict, *keys, fmt: str = "{}") -> str:
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                return ""
            d = d[k]
        return fmt.format(d)

    m = next(iter(st.get("metrics", {}).values()), {})
    r: dict[str, str] = {
        "GPU": st.get("gpu", ""),
        "PSNR / SSIM / LPIPS (held-out views)": (f"{m['PSNR']:.2f} / {m['SSIM']:.3f} / {m['LPIPS']:.3f}" if m else ""),
        "training time (min)": get(st, "train_s", fmt="{:.1f}") and f"{st['train_s'] / 60:.1f}",
        "rendering the test views (s)": get(st, "render_test_s", fmt="{:.0f}"),
        "peak GPU memory (GiB, whole GPU)": get(st, "peak_gpu_mem_gib", fmt="{:.1f}"),
        "vertices (used)": get(ms, "V_used", fmt="{:,}"),
        "faces": get(ms, "F", fmt="{:,}"),
        "vertices per face": get(ms, "V_over_F", fmt="{:.2f}"),
        "boundary edges (share of edges)": get(ms, "boundary_edge_share", fmt="{:.1%}"),
        "non-manifold edges": get(ms, "nonmanifold_edges", fmt="{:,}"),
        "connected components": get(ms, "components", fmt="{:,}"),
        "faces per component": (f"{ms['F'] / ms['components']:.1f}" if ms.get("components") else ""),
        "valence mean / median": (f"{ms['valence']['mean']:.2f} / {ms['valence']['median']:.0f}" if "valence" in ms else ""),
    }
    tv = ms.get("triangles_per_vertex")      # Mesh Splatting's "vertex valence" (supplement Sec. 5.4)
    if tv:
        r["triangles per vertex: mean, median, share <= 4"] = f"{tv['mean']:.2f}, {tv['median']:.0f}, {tv['share_le4']:.0%}"
    fn = ms.get("face_edge_neighbours")      # Mesh Splatting's Table 3
    if fn:
        sh = fn["shares"]
        r["faces with 0 / 1 / 2 / 3 / 4+ edge neighbours; mean"] = (
            " / ".join(f"{sh[k]:.0%}" for k in ("0", "1", "2", "3", "4+")) + f"; {fn['mean']:.1f}")
    e = ms.get("edge_length_over_scene_radius")
    if e:
        r["edge length median, % of scene radius (p5, p95)"] = f"{100 * e['p50']:.2f} ({100 * e['p5']:.2f}, {100 * e['p95']:.2f})"
    r["edge length CV; p95 / p5"] = (f"{ms['edge_length_cv']:.2f}; {ms['edge_length_p95_over_p5']:.1f}"
                                     if "edge_length_cv" in ms else "")
    px = ms.get("edge_px_at_nearest_camera")
    if px:
        r["edge in the nearest camera, px: median (p5, p95)"] = f"{px['p50']:.1f} ({px['p5']:.1f}, {px['p95']:.1f})"
    bins = ms.get("edge_length_by_camera_distance") or []
    if bins and "median_px" in bins[0]:
        r["median edge px: nearest fifth -> farthest fifth"] = f"{bins[0]['median_px']:.1f} -> {bins[-1]['median_px']:.1f}"
        r["median edge length / radius: nearest -> farthest fifth"] = (
            f"{bins[0]['median_length']:.4f} -> {bins[-1]['median_length']:.4f}")
    a = ms.get("aspect_ratio")
    if a:
        r["aspect ratio R/2r: median, mean, p95, p99"] = f"{a['p50']:.2f}, {a['mean']:.2f}, {a['p95']:.2f}, {a['p99']:.1f}"
    sh = ms.get("aspect_ratio_shares")
    if sh:
        r["faces with aspect ratio >= 2 / >= 5 / >= 10"] = f"{sh['>=2']:.1%} / {sh['>=5']:.1%} / {sh['>=10']:.1%}"
    er = ms.get("edge_ratio_max_over_min")
    if er:
        r["longest / shortest edge of a face: median (p95)"] = f"{er['p50']:.2f} ({er['p95']:.2f})"
    return r


def main() -> None:
    cols = []
    for arg in sys.argv[1:]:
        label, folder = arg.split("=", 1)
        cols.append((label, rows(*load(Path(folder)))))
    keys = list(dict.fromkeys(k for _, c in cols for k in c))
    print("| | " + " | ".join(label for label, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k in keys:
        print(f"| {k} | " + " | ".join(c.get(k, "") for _, c in cols) + " |")


if __name__ == "__main__":
    main()
