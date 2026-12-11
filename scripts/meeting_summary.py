"""Summary for the meeting of Fri 11 Dec 2026 (11 Dec plan, item 6), rebuilt from the run outputs.

Usage (p2m env, CPU, seconds): python scripts/meeting_summary.py [--out docs/results/2026-12-11_meeting_summary.md]
Every table is filled from the files the jobs write; a result that has not landed reads "pending". The hand-written
text between <!-- interp --> and <!-- /interp --> is kept when the file is rebuilt. Sources:
- rig (step 1): outputs/rig_report.json; TSDF min_views (item 4): outputs/tsdf_minviews.json
- Route A variants (step 2): outputs/routeA2_summary.json; clean-up (item 5): <run>/cleanup.json
- colour patches: <run>/colour_boundary.json of outputs/routeA2/thingi_105924_patch (patch photos) and thingi_105924
  (control: the same shape with the procedural texture)
- fair-camera check (item 2): outputs/routeA2 and outputs/routeA_vggtcam runs, outputs/icp_chamfer_*.json
- ShapeNet (step 3): outputs/routeA_shapenet, outputs/routeA_shapenet_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from camera_check_report import run_row  # noqa: E402
from routeA2_report import VARIANTS, frozen_base  # noqa: E402

TOK2 = ["105924", "697228", "77949"]               # step 2's procedural shapes
SHAPES2 = [f"thingi_{t}" for t in TOK2]
INPS = ("tsdf", "gtref")
SYNSET = {"02828884": "bench", "02942699": "camera", "03325088": "faucet", "03467517": "guitar", "03636649": "lamp",
          "03642806": "laptop", "03797390": "mug", "03948459": "pistol", "04099429": "rocket", "04225987": "skateboard"}
PENDING = "pending"


def jload(p: str | Path):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def f(x, d: int = 2, scale: float = 1.0, sign: bool = False) -> str:
    if x is None:
        return PENDING
    return f"{x * scale:+.{d}f}" if sign else f"{x * scale:.{d}f}"


def pm(xs, d: int = 2) -> str:
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.{d}f} ± {np.std(xs, ddof=1):.{d}f}" if len(xs) > 1 else (f"{xs[0]:.{d}f}" if xs else PENDING)


# ---------------------------------------------------------------------------------------------------------- 1. rig
def rig_section() -> list[str]:
    R = jload("outputs/rig_report.json") or {}
    MV = jload("outputs/tsdf_minviews.json")

    def stats(r: dict) -> dict:
        return {"CD": r["CD"], "F1": r["F1@0.01"], "NC": r["NC"], "out": r["out@0.02"],
                "uncovered": 100 * (1 - r["R_all@0.02"]), "mf_CD": (r.get("meshflow") or {}).get("CD"),
                "unseen": 100 * r["unobserved"] if r.get("unobserved") is not None else None}

    rows = []
    for rig, lab in (("v8", "8 views"), ("v12", "12 views"), ("v24", "**24 views (kept)**"), ("v30", "30 views")):
        rows.append((lab, [stats(v) for k, v in R.items() if k.endswith("|" + rig)]))
    unseen24 = [s["unseen"] for s in rows[2][1]]
    if MV:
        for k in (1, 2, 3):
            rs = [dict(MV["runs"][f"{s}|v24mv{k}"], unseen=None) for s in MV["shapes"]]
            rows.append((f"24 views, new VGGT pass, TSDF min_views {k}" + (" (as step 1)" if k == 1 else ""), rs))
    L = ["## 1. Rig (step 1): dense points vs GT, 12 set B shapes", "",
         "Mean ± SD over the shapes. Outliers: points further than 0.02 from the GT surface. Uncovered: GT surface with no "
         "point within 0.02. Seen by no view: a property of the rig.", "",
         "| rig | Chamfer x100 | F1@0.01 | NC | outliers % | uncovered % | seen by no view % | MeshFlow start: Chamfer |",
         "|---|---|---|---|---|---|---|---|"]
    for lab, rs in rows:
        n = len(rs)
        L.append(f"| {lab} ({n}) | {pm([r['CD'] for r in rs])} | {pm([r['F1'] for r in rs], 3)} | "
                 f"{pm([r['NC'] for r in rs], 3)} | {pm([r['out'] for r in rs], 1)} | {pm([r['uncovered'] for r in rs], 1)} | "
                 f"{pm([r['unseen'] for r in rs], 1) if rs and rs[0]['unseen'] is not None else pm(unseen24, 1)} | "
                 f"{pm([r['mf_CD'] for r in rs])} |")
    if not MV:
        L.append(f"| 24 views, TSDF min_views 2 and 3 (item 4) | {PENDING} | | | | | | |")
    return L


# ------------------------------------------------------------------------------------------------- 2. variants
def step2_rows() -> tuple[dict, dict]:
    S = jload("outputs/routeA2_summary.json") or {}
    runs = {}
    for t in TOK2:
        for i in INPS:
            for v in VARIANTS:
                r = S.get(f"{t}|{i}|{v}")
                if r is None:
                    continue
                runs[(t, i, v)] = r
                if v in ("a5", "c5", "E1bg"):
                    c = jload(f"outputs/routeA2/thingi_{t}/{i}_{v}/cleanup.json")
                    if c and c.get("PSNR_clean") is not None:
                        runs[(t, i, v + "+clean")] = {
                            "PSNR": c["PSNR_clean"], "PSNR_fg": c.get("PSNR_fg_clean"),
                            "err_out_share": c.get("err_out_share_clean"), "CD_ratio": c["CD_clean"] / r["CD_before"],
                            "flipped": c["flipped_kept"], "area_over_start": r["area_over_start"] * (1 - c["area_removed_share"]),
                            "faces_removed": 1 - c["kept"] / c["faces"]}
    return runs, S


def variant_section() -> list[str]:
    runs, _ = step2_rows()
    order = ["E1", "E1bg", "E1bg+clean", "E2", "E2bg", "E2bgslow", "a5", "a5+clean", "c5", "c5+clean", "b", "ls3e3"]
    label = {"E1bg+clean": "E1bg + clean-up (start mesh, floaters dropped)", "a5+clean": "**(a) + clean-up**",
             "c5+clean": "**(c) + clean-up**"}
    L = ["## 2. Route A variants (step 2): Triangle Splatting+ from the MeshFlow mesh, faces fixed", "",
         "3 Thingi10K shapes (procedural texture) x 2 start meshes: MeshFlow on the pipeline's TSDF points (TSDF) or on "
         "clean GT points (GT); 24 training views, 8 held-out views. PSNR on the object: held-out pixels inside the GT "
         "silhouette; gain: paired against the frozen run with the same background (E1, or E1bg for the random-background "
         "variants). Clean-up (item 5): faces of near-zero area and pieces under 1% of the area dropped from the final "
         "mesh, then rendered again.", "",
         "| variant | PSNR on the object | gain on the object | held-out PSNR | error outside the object % | "
         "Chamfer after / before: TSDF start | GT start | flipped faces % | area / start |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in order:
        base = frozen_base(v.split("+")[0])
        keys = [(t, i) for t in TOK2 for i in INPS if (t, i, v) in runs]
        lab = label.get(v, VARIANTS.get(v, (v,))[0])
        if not keys:
            L.append(f"| {lab} | {PENDING} | | | | | | | |")
            continue
        g = [runs[(t, i, v)]["PSNR_fg"] - runs[(t, i, base)]["PSNR_fg"] for t, i in keys
             if runs[(t, i, v)].get("PSNR_fg") is not None and (t, i, base) in runs]
        cd = {i: mean([runs[(t, i, v)]["CD_ratio"] for t in TOK2 if (t, i, v) in runs]) for i in INPS}
        L.append(f"| {lab} ({len(keys)}) | {f(mean([runs[k + (v,)].get('PSNR_fg') for k in keys]))} | "
                 f"{f(mean(g), sign=True)} | {f(mean([runs[k + (v,)]['PSNR'] for k in keys]))} | "
                 f"{f(mean([runs[k + (v,)].get('err_out_share') for k in keys]), 0, 100)} | {f(cd['tsdf'], 3)} | "
                 f"{f(cd['gtref'], 3)} | {f(mean([runs[k + (v,)]['flipped'] for k in keys]), 1, 100)} | "
                 f"{f(mean([runs[k + (v,)]['area_over_start'] for k in keys]))} |")
    return L


# ------------------------------------------------------------------------------------------------ 4. colour patches
def patch_section() -> list[str]:
    order = ["E1bg", "E2", "E2bg", "E2bgslow", "a5", "c5", "e5", "e05", "e5slow", "e5g60", "e5nf", "E2bgfg"]
    L = ["## 4. Colour patches: do mesh edges move onto colour boundaries? (thingi_105924)", "",
         "The same shape rendered with hard-edged colour patches, and with the procedural texture as the control. "
         "Effect = share of edge length on a colour boundary after training, patch photos minus control (both measured "
         "against the patch boundaries; vertices projected onto the GT surface first, so only sliding counts). Before "
         "training the share is 0.046-0.048. (e) = item 3: the Laplacian of the normal part of the displacement only, "
         "sliding free, with a fold guard (penalty once a face turns more than 90 degrees from its start normal).", "",
         "| variant | effect: TSDF start | GT start | flipped faces % (patch runs: TSDF / GT) | Chamfer after / before "
         "(patch runs) | held-out PSNR (patch runs) |", "|---|---|---|---|---|---|"]
    for v in order:
        eff, flip, cd, ps = {}, {}, {}, {}
        for i in INPS:
            p = jload(f"outputs/routeA2/thingi_105924_patch/{i}_{v}/colour_boundary.json")
            c = jload(f"outputs/routeA2/thingi_105924/{i}_{v}/colour_boundary.json")
            e = jload(f"outputs/routeA2/thingi_105924_patch/{i}_{v}/eval.json")
            eff[i] = p["edge_length_on_boundary_after"] - c["edge_length_on_boundary_after"] if p and c else None
            flip[i] = e["flipped_share"] if e else None
            cd[i] = e["after"]["CD"] / e["before"]["CD"] if e else None
            ps[i] = e.get("PSNR") if e else None
        L.append(f"| {VARIANTS[v][0]} | {f(eff['tsdf'], 3, sign=True)} | {f(eff['gtref'], 3, sign=True)} | "
                 f"{f(flip['tsdf'], 1, 100)} / {f(flip['gtref'], 1, 100)} | {f(cd['tsdf'], 3)} / {f(cd['gtref'], 3)} | "
                 f"{f(ps['tsdf'])} / {f(ps['gtref'])} |")
    return L


# ------------------------------------------------------------------------------------------------ 5. camera check
def camera_section() -> list[str]:
    icp = {}
    for p in ("outputs/icp_chamfer_routeA2.json", "outputs/icp_chamfer_vggtcam.json"):
        for r in jload(p) or []:
            icp[r["run"]] = r
    roots = {"GT": Path("outputs/routeA2"), "VGGT": Path("outputs/routeA_vggtcam")}
    R = {(c, s, v): run_row(root, s, v, icp) for c, root in roots.items() for s in SHAPES2 for v in ("E1bg", "a5", "c5")}
    pose = [(jload(roots["VGGT"] / s / "init_tsdf.json") or {}).get("camera_error") for s in SHAPES2]
    pose = [p for p in pose if p]
    L = ["## 5. Fair-camera check (item 2): are the TSDF-start gains the GT cameras fixing VGGT's pose error?", "",
         "TSDF starts, 3 shapes. GT: step 2's runs (the render cameras). VGGT: the same runs trained with the pipeline's "
         "own VGGT cameras, mapped into the GT frame by its Sim(3) alignment (held-out views keep GT cameras). After "
         "ICP: start and final mesh each moved onto the GT by their own best similarity (trimmed ICP with scale) before "
         "scoring, so a pure frame correction no longer counts.", ""]
    if pose:
        L += [f"Mapped VGGT training cameras vs GT, mean over the shapes: centre error RMS "
              f"{mean([p['centre_rms'] for p in pose]):.3f} (cameras 3.0 from the object), rotation "
              f"{mean([p['rot_mean_deg'] for p in pose]):.2f} deg mean, {max(p['rot_max_deg'] for p in pose):.2f} max.", ""]
    L += ["| variant | training cameras | PSNR on the object | held-out PSNR | Chamfer after / before | after ICP | "
          "flipped % |", "|---|---|---|---|---|---|---|"]
    for v in ("E1bg", "a5", "c5"):
        for c in roots:
            rs = [R[(c, s, v)] for s in SHAPES2 if R[(c, s, v)] is not None]
            if not rs:
                L.append(f"| {v} | {c} | {PENDING} | | | | |")
                continue
            L.append(f"| {v} ({len(rs)}) | {c} | {f(mean([r.get('PSNR_fg') for r in rs]))} | "
                     f"{f(mean([r.get('PSNR') for r in rs]))} | {f(mean([r['CD_ratio'] for r in rs]), 3)} | "
                     f"{f(mean([r.get('CD_ratio_icp') for r in rs]), 3)} | {f(mean([r['flipped'] for r in rs]), 1, 100)} |")
    g = {v: [r for r in (jload("outputs/icp_chamfer_routeA2.json") or []) if r["run"].endswith(f"gtref_{v}")]
         for v in ("a5", "c5")}
    if all(g.values()):
        L += ["", "GT starts (no floaters), GT cameras, for reference: Chamfer after / before as is / after ICP: a5 "
              f"{mean([r['CD_ratio_raw'] for r in g['a5']]):.3f} / {mean([r['CD_ratio_icp'] for r in g['a5']]):.3f}, "
              f"c5 {mean([r['CD_ratio_raw'] for r in g['c5']]):.3f} / {mean([r['CD_ratio_icp'] for r in g['c5']]):.3f}."]
    return L


# --------------------------------------------------------------------------------------------------- 6. ShapeNet
CAM_OK = 0.5        # VGGT camera RMS (render cameras 3.0 away) above which a TSDF start is not the object


def shapenet_section() -> list[str]:
    picks = [l.split("\t")[0] for l in Path("configs/shapenet_shapes.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    names = [f"{SYNSET.get(p.split('_')[1], p.split('_')[1])} ({p.split('_')[2][:6]})" for p in picks]
    variants = ["E1", "E1bg", "E2bg", "a5", "c5"]
    root = Path("outputs/routeA_shapenet")
    done = {(s, i, v): jload(root / s / f"{i}_{v}" / "eval.json") for s in picks for i in INPS for v in variants}
    ctrl = {(s, i): jload(root / f"{s}_proc" / f"{i}_E2bg" / "eval.json") for s in picks for i in INPS}
    n_done = sum(e is not None for e in done.values())
    n_ctrl = sum(e is not None for e in ctrl.values())
    S = jload("outputs/routeA_shapenet_summary.json") or {}
    L = ["## 6. ShapeNet (step 3): own material colours", "",
         f"Objects (the screen's pick, 83 of 800 candidates in 10 categories eligible): {', '.join(names)}. "
         f"Route A runs finished: {n_done} of {len(done)} (E1, E1bg, E2bg, a5, c5 x 2 starts); control runs "
         f"(procedural texture, E2bg): {n_ctrl} of {len(ctrl)}.", ""]
    # the pipeline's own cameras and points per object: a TSDF start whose VGGT cameras did not fit the render
    # cameras is not the object, and its runs stay out of the means below
    cam = {}
    rows = ["| object | VGGT cameras vs render cameras: RMS after Sim(3) | points: Chamfer x100 | points within 0.02 % | "
            "MeshFlow start (TSDF): Chamfer x100 | TSDF start used | VGGT cameras on the procedural-texture photos: RMS |",
            "|---|---|---|---|---|---|---|"]
    for p_, n_ in zip(picks, names):
        e = jload(f"outputs/{p_}_v24/eval/points_v1.json")
        ep = jload(f"outputs/{p_}_proc_v24/eval/points_v1.json")
        cam[p_] = e.get("camera_rms") if e else None
        st = next((done[(p_, "tsdf", v)]["before"]["CD"] for v in variants if done[(p_, "tsdf", v)]), None)
        rows.append(f"| {n_} | {f(cam[p_], 3)} | {f(e and e.get('CD'), 1)} | "
                    f"{f(e.get('P@0.02'), 0, 100) if e else PENDING} | "
                    f"{f(st, 1) if st is not None else PENDING} | "
                    f"{PENDING if cam[p_] is None else ('yes' if cam[p_] <= CAM_OK else '**no**: cameras failed')} | "
                    f"{f(ep and ep.get('camera_rms'), 3)} |")
    L += ["Cameras sit 3.0 from the object; on set B the mapped VGGT cameras are within 0.05 RMS.", ""] + rows + [""]
    L += ["Held-out photos: re-rendered in the training photos' draw order and every run scored again (the first ones "
          "came from another process and showed other materials where faces coincide, e.g. the guitar's headstocks "
          "black instead of red; `docs/experiments.md`, shapenet_heldout_fix).", ""]

    def ok(s_: str, i_: str) -> bool:
        return i_ != "tsdf" or (cam.get(s_) is not None and cam[s_] <= CAM_OK)
    if n_done:
        L += ["| variant | PSNR on the object | gain on the object | held-out PSNR | Chamfer after / before: TSDF | GT | "
              "flipped % | edge length on a material boundary: before / after |", "|---|---|---|---|---|---|---|---|"]
        for v in variants:
            keys = [(s, i) for s in picks for i in INPS if done[(s, i, v)] and ok(s, i)]
            if not keys:
                L.append(f"| {VARIANTS[v][0]} | {PENDING} | | | | | | |")
                continue
            fg = {k: (S.get(f"{k[0]}|{k[1]}|{v}") or {}).get("PSNR_fg") for k in keys}
            base = frozen_base(v)
            g = [fg[k] - (S.get(f"{k[0]}|{k[1]}|{base}") or {}).get("PSNR_fg") for k in keys
                 if fg[k] is not None and (S.get(f"{k[0]}|{k[1]}|{base}") or {}).get("PSNR_fg") is not None]
            cb = [jload(root / s / f"{i}_{v}" / "colour_boundary.json") for s, i in keys]
            cb = [c for c in cb if c]
            cd = {i: mean([done[(s, i, v)]["after"]["CD"] / done[(s, i, v)]["before"]["CD"] for s in picks
                           if done[(s, i, v)] and ok(s, i)]) for i in INPS}
            L.append(f"| {VARIANTS[v][0]} ({len(keys)}) | {f(mean(fg.values()))} | {f(mean(g), sign=True)} | "
                     f"{f(mean([done[k + (v,)].get('PSNR') for k in keys]))} | {f(cd['tsdf'], 3)} | {f(cd['gtref'], 3)} | "
                     f"{f(mean([done[k + (v,)]['flipped_share'] for k in keys]), 1, 100)} | "
                     f"{f(mean([c['edge_length_on_boundary_before'] for c in cb]), 3)} / "
                     f"{f(mean([c['edge_length_on_boundary_after'] for c in cb]), 3)} |")
        pairs = {i: [] for i in INPS}
        unflipped = {i: [] for i in INPS}      # the same share over the edges no flipped face touches (folds excluded)
        for s in picks:
            for i in INPS:
                a = jload(root / s / f"{i}_E2bg" / "colour_boundary.json")
                b = jload(root / f"{s}_proc" / f"{i}_E2bg" / "colour_boundary.json")
                if a and b and ok(s, i):
                    pairs[i].append(a["edge_length_on_boundary_after"] - b["edge_length_on_boundary_after"])
                    ua, ub = a.get("edge_length_on_boundary_after_unflipped"), b.get("edge_length_on_boundary_after_unflipped")
                    if ua is not None and ub is not None:
                        unflipped[i].append(ua - ub)

        def effect(i: str) -> str:
            xs, us = pairs[i], unflipped[i]
            if not xs:
                return f"{PENDING} (control runs)"
            return (f"{f(mean(xs), 3, sign=True)} over {len(xs)} objects (range {min(xs):+.3f} to {max(xs):+.3f}; "
                    f"on the edges no flipped face touches {f(mean(us), 3, sign=True) if us else '-'})")
        L += ["", "Colour-edge effect of free vertices (E2bg) on real material colours: share of the edge length on the "
              "material boundaries after training, own colours minus the control (same object, procedural texture). "
              f"GT starts (the same start mesh in both): {effect('gtref')}. TSDF starts (each from its own VGGT run, "
              f"so the start meshes differ): {effect('tsdf')}."]
        # GT starts per object: on Thingi a5 / c5 left them as they were (x1.01); the VGGT-camera columns are the same
        # runs trained with the pipeline's cameras (outputs/routeA_shapenet_vggtcam, objects whose cameras fit)
        vroot = Path("outputs/routeA_shapenet_vggtcam")
        icp = {}
        for j in ("outputs/icp_chamfer_shapenet_gtref.json", "outputs/icp_chamfer_shapenet_vggtcam.json"):
            icp.update({r["run"]: r for r in (jload(j) or [])})
        L += ["", "GT starts per object (MeshFlow on 4k GT samples): Chamfer after / before, raw and after a Sim(3) ICP "
              "of each mesh onto the GT (`scripts/icp_chamfer.py`: what survives it is shape change, not frame or size). "
              "The last two columns are the same runs trained with the pipeline's VGGT cameras.", "",
              "| object | GT start: Chamfer x100 (ICP scale) | a5: raw / after ICP | c5: raw / after ICP | E2bg: raw | "
              "F1@0.01: start / a5 / c5 | a5, VGGT cameras: raw / after ICP | c5, VGGT cameras: raw / after ICP |",
              "|---|---|---|---|---|---|---|---|"]
        ratio = lambda e: f(e["after"]["CD"] / e["before"]["CD"], 3) if e else PENDING

        def both(run: Path) -> str:
            e = jload(run / "eval.json")
            k = icp.get(str(run))
            return f"{ratio(e)} / {f(k and k.get('CD_ratio_icp'), 3)}" if e else PENDING
        for p_, n_ in zip(picks, names):
            ev = {v: done[(p_, "gtref", v)] for v in ("a5", "c5", "E2bg")}
            st = next((e["before"] for e in ev.values() if e), None)
            k0 = next((icp[str(root / p_ / f"gtref_{v}")] for v in ("E1bg", "a5", "c5")
                       if str(root / p_ / f"gtref_{v}") in icp), None)
            f1 = " / ".join([f(st and st.get("F1@0.01"))] + [f(ev[v] and ev[v]["after"].get("F1@0.01")) for v in ("a5", "c5")])
            fits = cam.get(p_) is not None and cam[p_] <= CAM_OK
            vg = [both(vroot / p_ / f"gtref_{v}") if fits else "n/a: cameras failed" for v in ("a5", "c5")]
            L.append(f"| {n_} | {f(st and st['CD'])} ({f(k0 and k0['start'].get('icp_scale'), 3)}) | "
                     f"{both(root / p_ / 'gtref_a5')} | {both(root / p_ / 'gtref_c5')} | {ratio(ev['E2bg'])} | "
                     f"{f1} | {vg[0]} | {vg[1]} |")
    L += ["", "![ShapeNet before / after: TSDF starts of the guitar, the laptop and the bench, whose VGGT cameras fit]"
          "(figures/2026-12-11_routeA_shapenet_before_after_cameras_ok.jpg)", "",
          "Full figure with the skateboard and the lamp, whose TSDF starts are not the object (cameras failed): "
          "[before / after](figures/2026-12-11_routeA_shapenet_before_after.jpg).", ""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="docs/results/2026-12-11_meeting_summary.md")
    args = ap.parse_args()
    L = ["# photo2mesh: summary for the meeting of Fri 11 Dec 2026", "",
         f"*Built by `scripts/meeting_summary.py` on {time.strftime('%a %d %b, %H:%M')} from the run outputs; "
         "\"pending\" = the job has not finished. Full reports: `docs/results/2026-12-10_rigs.md`, "
         "`2026-12-10_routeA2.md`, `2026-12-11_*.md`.*", "",
         "<!-- interp -->", "<!-- /interp -->", ""]
    L += rig_section() + [""] + variant_section() + [""]
    L += ["## 3. Before / after: c5 and a5 from the pipeline's TSDF start meshes", "",
          "![c5 vs a5, before / after](figures/2026-12-11_c5_vs_a5.jpg)", "",
          "Full figures with zooms and E2bg: [c5](figures/2026-12-10_routeA2_before_after.jpg), "
          "[a5](figures/2026-12-11_routeA2_a5_before_after.jpg).", ""]
    L += patch_section() + [""] + camera_section() + [""] + shapenet_section() + [""]
    out = Path(args.out)
    text = "\n".join(L) + "\n"
    if out.exists() and "<!-- interp -->" in out.read_text():
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        text = text.replace("<!-- interp -->\n<!-- /interp -->", keep, 1)
    out.write_text(text)
    print(f"[meeting_summary] -> {out}")


if __name__ == "__main__":
    main()
