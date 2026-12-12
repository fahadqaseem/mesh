"""Task 3 report (plan after the meeting of 11 Dec): MeshFlow start meshes from FPS input vs MeshFlow's default random
pick, and MeshFlow on its own gallery examples.

Reads, for every start of slurm/meshflow_check.sbatch, the FPS start `outputs/<run>k4fps/mesh/meshflow_s0.json` (FPS
pick of 4,096 points, then MeshFlow) and the default one `outputs/<source>/mesh/meshflow_s0.json` (MeshFlow on the
whole dense cloud: it picks 4,096 points at random, seed 0); both fp32, protocol v1 against the same GT scene.
Part A: MeshFlow's meshes for its own examples (outputs/meshflow_examples/dit; export statistics written by
scripts/mesh_export.py next to the OBJ).
Writes docs/results/2026-12-11_meshflow_default_pick.md and outputs/meshflow_default_pick.json.
    python scripts/default_pick_report.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

SETB = "103356 105924 1146183 290506 40550 593381 59706 697228 73155 77949 84620 94668".split()
COLS = ("V", "F", "CD", "F1@0.01", "NC")
EXAMPLES = {"3420114342": "chair", "0915630304": "goblet", "4533664683": "deer"}   # gallery ids of the Space


def source_of(start: str) -> str:
    src = start[: -len("k4fps")]
    if src.endswith("_gt"):
        return src[:-3] + "_gtsamples"
    if src.endswith("_g12"):
        return src[:-4] + "_grid12r3"
    return src


def starts() -> dict[str, list[str]]:
    out = Path("outputs")
    routea = [f"thingi_{s}_{k}k4fps" for s in ("105924", "697228", "77949") for k in ("gt", "g12", "v24", "v24m2")]
    routea += ["thingi_105924_patch_v24k4fps", "thingi_105924_patch_v24m2k4fps"]
    groups = {"Route A starts, Thingi (FPS)": routea,
              "set B, 24 views, min_views 2 (12 shapes)": [f"thingi_{s}_v24m2k4fps" for s in SETB],
              "Route A starts, ShapeNet (FPS)": sorted(p.name for p in out.glob("shapenet_*k4fps"))}
    return {g: [s for s in v if (out / s / "mesh" / "meshflow_s0.json").exists()] for g, v in groups.items()}


def load(run: str) -> dict | None:
    p = Path("outputs") / run / "mesh" / "meshflow_s0.json"
    return json.loads(p.read_text()) if p.exists() else None


def examples() -> list[dict]:
    import trimesh

    rows = []
    for g in sorted(Path("outputs/meshflow_examples/dit/generated_meshes").glob("*.glb")):
        m = trimesh.load(g, force="mesh")
        ex = Path(f"outputs/meshlab/meshflow_examples/{g.stem}.json")
        e = json.loads(ex.read_text()) if ex.exists() else {}
        rows.append({"example": g.stem, "name": EXAMPLES.get(g.stem, ""), "V": int(e.get("V_used", len(m.vertices))),
                     "F": int(len(m.faces)), "watertight": bool(m.is_watertight),
                     "boundary_edge_share": e.get("boundary_edge_share"), "nonmanifold_edges": e.get("nonmanifold_edges"),
                     "components": e.get("components"), "obj": f"outputs/meshlab/meshflow_examples/{g.stem}.obj"})
    return rows


def unscored() -> list[dict]:
    """Starts with an FPS result but no default-pick score (e.g. the GT scene is gone): counts from the PLY."""
    import trimesh

    rows = []
    for runs in starts().values():
        for b in runs:
            src = source_of(b)
            if load(src) is not None or any(r["start"] == b for r in rows):
                continue
            ply = Path("outputs") / src / "mesh" / "meshflow_s0.ply"
            scene = load(b)["scene"]
            m = trimesh.load(ply, force="mesh") if ply.exists() else None
            rows.append({"start": b, "source": src, "fps_V": load(b)["V"], "fps_CD": load(b)["CD"],
                         "default_V": int(len(m.vertices)) if m is not None else None,
                         "default_F": int(len(m.faces)) if m is not None else None,
                         "scene": scene, "scene_exists": Path(scene).exists()})
    return rows


def main() -> None:
    res = {"examples": examples(), "groups": {}, "unscored": unscored()}
    body: list[str] = []
    summary: list[str] = []
    seen: dict[str, list[str]] = {}
    for g, runs in starts().items():
        rows = []
        for b in runs:
            a, r = load(b), load(source_of(b))
            if a is None or r is None:
                continue
            seen.setdefault(b, []).append(g)
            rows.append({"start": b, "source": source_of(b), "fps": {k: a[k] for k in COLS},
                         "default": {k: r[k] for k in COLS}})
        if not rows:
            body += [f"### {g}", "", "(no results yet)", ""]
            continue
        body += [f"### {g}", "", "| source | V FPS / default | F FPS / default | Chamfer FPS / default | "
                 "F1@0.01 FPS / default | NC FPS / default |", "|---|---|---|---|---|---|"]
        for x in rows:
            f, d = x["fps"], x["default"]
            body.append(f"| {x['source']} | {f['V']:,} / {d['V']:,} | {f['F']:,} / {d['F']:,} | "
                        f"{f['CD']:.3f} / {d['CD']:.3f} | {f['F1@0.01']:.3f} / {d['F1@0.01']:.3f} | "
                        f"{f['NC']:.3f} / {d['NC']:.3f} |")
        mean = {s: {k: st.mean(x[s][k] for x in rows) for k in COLS} for s in ("fps", "default")}
        med_cd = {s: st.median(x[s]["CD"] for x in rows) for s in ("fps", "default")}
        ratio = st.median(x["default"]["CD"] / x["fps"]["CD"] for x in rows)
        v_ratio = st.median(x["default"]["V"] / x["fps"]["V"] for x in rows)
        better = sum(x["default"]["CD"] < x["fps"]["CD"] for x in rows)
        res["groups"][g] = {"rows": rows, "mean": mean, "median_cd": med_cd, "median_cd_ratio_default_over_fps": ratio,
                            "median_v_ratio_default_over_fps": v_ratio, "default_better_cd": better, "n": len(rows)}
        body += [f"| **mean of {len(rows)}** | {mean['fps']['V']:,.0f} / {mean['default']['V']:,.0f} | "
                 f"{mean['fps']['F']:,.0f} / {mean['default']['F']:,.0f} | {mean['fps']['CD']:.3f} / "
                 f"{mean['default']['CD']:.3f} | {mean['fps']['F1@0.01']:.3f} / {mean['default']['F1@0.01']:.3f} | "
                 f"{mean['fps']['NC']:.3f} / {mean['default']['NC']:.3f} |",
                 f"| median Chamfer | | | {med_cd['fps']:.3f} / {med_cd['default']:.3f} | | |", "",
                 f"Median per start: vertices default / FPS {v_ratio:.2f}, Chamfer default / FPS {ratio:.2f}; the "
                 f"default pick has the lower Chamfer on {better} of {len(rows)}.", ""]
        summary.append(f"| {g} | {len(rows)} | {mean['fps']['V']:,.0f} -> {mean['default']['V']:,.0f} | {v_ratio:.2f} | "
                       f"{med_cd['fps']:.3f} -> {med_cd['default']:.3f} | {ratio:.2f} | {better} of {len(rows)} | "
                       f"{mean['fps']['F1@0.01']:.3f} -> {mean['default']['F1@0.01']:.3f} |")
    both = sorted(b for b, gs in seen.items() if len(gs) > 1)

    lines = ["# MeshFlow with its default input (task 3 of the plan after the meeting of 11 Dec)", "",
             "Generated by `scripts/default_pick_report.py` from the outputs of `slurm/meshflow_check.sbatch` "
             "(job 43683043, one H200, 18.6 min; MeshFlow checkpoint as in `ckpt/meshflow`). Every mesh is in "
             "`outputs/meshlab/` as OBJ: `meshflow_examples/` (part A) and `start_meshes/` (part B, FPS and default "
             "side by side, `<run>_meshflow_s0.obj`).", "",
             "## Summary", "",
             "| start meshes | n | mean vertices FPS -> default | median V default / FPS | median Chamfer FPS -> "
             "default | median Chamfer default / FPS | default lower Chamfer | mean F1@0.01 FPS -> default |",
             "|---|---|---|---|---|---|---|---|", *summary, "",
             "## A. MeshFlow on its own examples", "",
             "The repo ships no example inputs; these are three 4,096-point surface clouds of its demo gallery "
             "(Hugging Face Space facebook/meshflow at 6598f8d, `assets/gallery/surface_pc`), run with "
             "`third_party/meshflow/inference_dit.py` and its defaults (seed 42, bf16, 28 steps, guidance 2.5, no "
             "reference image). There is no ground truth for them, so only counts and connectivity.", "",
             "| example | V | F | boundary edges | non-manifold edges | components | watertight |",
             "|---|---|---|---|---|---|---|"]
    for r in res["examples"]:
        bs = f"{r['boundary_edge_share']:.1%}" if r["boundary_edge_share"] is not None else ""
        lines.append(f"| {r['name']} ({r['example']}) | {r['V']:,} | {r['F']:,} | {bs} | {r['nonmanifold_edges']} | "
                     f"{r['components']} | {r['watertight']} |")
    lines += ["", "## B. Start meshes: FPS input vs MeshFlow's default random pick", "",
              "Same dense cloud, same GT scene, seed 0, fp32 (as the FPS starts, so that only the input pick differs). "
              "FPS: 4,096 points picked by farthest-point sampling (`select4k.py --method fps`), then MeshFlow, as the "
              "Route A starts were made. Default: MeshFlow on the whole cloud, which picks 4,096 points with "
              "`torch.randperm` (meshflow/utils/mesh.py:67-75). Chamfer and Hausdorff x100 in the GT's unit-cube frame "
              "(protocol v1, `eval/protocol.py`)."
              + (f" {len(both)} starts are in two groups ({', '.join(both)})." if both else ""), "", *body]
    if res["unscored"]:
        lines += ["### Not scored", "",
                  "| start | FPS V / Chamfer | default V / F | why |", "|---|---|---|---|"]
        for u in res["unscored"]:
            why = (f"GT scene `{u['scene']}` is gone (not in the repo's records)" if not u["scene_exists"]
                   else "mesh_eval failed")
            dv = f"{u['default_V']:,} / {u['default_F']:,}" if u["default_V"] is not None else "no mesh"
            lines.append(f"| {u['source']} | {u['fps_V']:,} / {u['fps_CD']:.3f} | {dv} | {why} |")
        lines.append("")
    Path("outputs/meshflow_default_pick.json").write_text(json.dumps(res, indent=1))
    out = Path("docs/results/2026-12-11_meshflow_default_pick.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} and outputs/meshflow_default_pick.json")


if __name__ == "__main__":
    main()
