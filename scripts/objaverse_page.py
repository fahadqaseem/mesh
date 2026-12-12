"""Build the page of Objaverse test-model candidates (task 4 of the plan after the meeting of 11 Dec) from
outputs/objaverse/candidates.json (scripts/objaverse_candidates.py), outputs/objaverse/inspect.json and the renders
(scripts/objaverse_inspect.py), and the Sketchfab thumbnails in outputs/objaverse/thumbs/.
Writes outputs/objaverse/page/ (index.html and img/), published as a private artifact page.
    python scripts/objaverse_page.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

O = Path("outputs/objaverse")
OUT = O / "page"

PICKS = [  # order: recommendation first; why and risks are my reading of the renders and the numbers
    ("7f9164e6018c4ec7a3585bbf6e6d70df", "24 photos, Canon EOS T3i",
     "A smooth cylindrical body next to small sharp parts: caps, nozzles, bolts, thin chains. The mix where an "
     "anisotropic mesh should differ most from an isotropic one. Real chipped red and yellow paint.",
     "The chains are thin (hard for VGGT and MeshFlow); 3 small loose pieces (0.03% of faces)."),
    ("f54db6b8e26f427b9ba93ca993dc234a", "50 photos, 3DF Zephyr",
     "An organic sculpture with feather relief over the whole surface, on a stump: fine detail everywhere and few "
     "flat areas.",
     "122 loose crumbs (0.11% of faces) to remove; muted brown-grey colours."),
    ("eb8b6ec93ad4479c929d6d355b41680c", "about 150 iPhone photos, Metashape",
     "A flat sole and footbed, where long thin triangles pay off, with sharp rims, thin straps and buckles; leather "
     "and cork. One connected piece.",
     "The sole's underside faces down: our rigs never see it."),
    ("8b96ed9d18ee4341b13084658cd64c7e", "452 photos",
     "The smallest: a cylinder with a thin hose and a handle, for quick runs. A printed label with small text checks "
     "texture sharpness in the colour loop. One connected piece.",
     "A simple shape, so little for anisotropy to win outside the hose; scanned hanging on a wall."),
    ("cb31805592fc4a4a99d9a294cbe50694", "98 photos, Agisoft PhotoScan",
     "Thin wings (sheets: the clearest case for long triangles along a thin part) and a detailed face on a round base.",
     "Grey weathered stone: little colour, so a weaker test of texture."),
]
OTHERS = [  # (uid, verdict, reason)
    ("9c76ae0676404b5bb2fb7e870907f4fd", "reserve", "the richest colours, but it sits on a dark slab, a textured box"),
    ("3debe241ac7e401aa36ae944daa1708e", "reserve", "bumpy skin and thin leaves: a hard case"),
    ("da3f963385d84c258b85f70b44f3e16e", "reserve", "one piece, a long smooth body; dark"),
    ("e915c0da07ce42a2b5ba080da135a751", "reserve", "dented metal; a square of grass ground is part of the model"),
    ("a78a17eba65b45cab925fa01c7a91380", "reserve", "knitted hat and scarf; stands on a grassy disc"),
    ("6d523d60eaf14b4097bcc953db69f8d2", "left out", "the wicker chair is thin and open: too hard for a first model"),
    ("5a0ae2276ac845c9a93b240c076aae19", "left out", "an ellipsoid: too simple"),
    ("a77f8c86090042c1973db829e3fb8b1e", "left out", "black leather: almost no colour contrast"),
    ("5866a5b13bac4a01918d2b1eb80ad2ff", "left out", "the file has a flat ground plane three times the pumpkin's size"),
]


def jpeg(src: Path, dst: Path, width: int, crop: tuple | None = None) -> None:
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=84)


def main() -> None:
    cand = json.loads((O / "candidates.json").read_text())
    by = {r["uid"]: r for r in cand["candidates"]}
    rank = {r["uid"]: i for i, r in enumerate(cand["candidates"])}
    ins = json.loads((O / "inspect.json").read_text())
    thumbs = {p.stem.split("_", 1)[1]: p for p in (O / "thumbs").glob("*.jpg")}
    picks = []
    for uid, capture, why, risk in PICKS:
        r, f = by[uid], ins[uid]
        jpeg(Path(f["render"]), OUT / "img" / f"{uid}_views.jpg", 1200)
        jpeg(thumbs[uid], OUT / "img" / f"{uid}_sf.jpg", 480)
        tex = f["textures_px"]
        picks.append({"uid": uid, "name": r["name"], "user": r["user"], "lic": "CC BY 4.0" if r["license"] == "by" else r["license"],
                      "staff": r["staff_pick"], "likes": r["likes"], "F": f["F"], "V": f["V_welded"],
                      "tex": f"{len(tex)} x {tex[0][0]} px", "orig": r["texture_max_px"], "mb": f["file_mb"],
                      "box": " : ".join(f"{x:g}" for x in f["bbox_extent_sorted_over_max"]),
                      "comp": f["components_welded"], "main": round(100 * f["largest_component_face_share"], 2),
                      "lvis": r["lvis"], "capture": capture, "why": why, "risk": risk, "rank": rank[uid] + 1,
                      "url": r["viewer"]})
    others = []
    for uid, verdict, reason in OTHERS:
        r, f = by[uid], ins[uid]
        jpeg(Path(f["render"]), OUT / "img" / f"{uid}_view.jpg", 240, crop=(0, 0, 384, 384))
        others.append({"uid": uid, "name": r["name"], "user": r["user"], "F": f["F"], "verdict": verdict,
                       "reason": reason, "url": r["viewer"]})
    k = cand["counts"]
    funnel = [["Objaverse 1.0 objects", k["objects"]], ["in Objaverse-LVIS (one category each)", k["lvis"]],
              ["CC BY or CC0, not age-restricted, no animation", k["licence"]],
              ["a texture of 2048 px or more on Sketchfab", k["texture"]],
              ["20k to 300k faces, GLB up to 60 MB", k["faces_size"]],
              ["a capture method named (photogrammetry, scan, ...)", k["scan_tags"]],
              ["no low-poly, stylised or hand-painted tags", k["not_bad"]],
              ["thumbnails looked at (top by staff pick, then likes)", 80], ["downloaded and rendered", len(ins)]]
    data = json.dumps({"picks": picks, "others": others, "funnel": funnel}).replace("</", "<\\/")
    html = (Path(__file__).with_name("objaverse_page.html")).read_text().replace("/*DATA*/null", data)
    (OUT / "index.html").write_text(html)
    print("wrote", OUT / "index.html", len(html), "bytes;", len(list((OUT / "img").glob("*.jpg"))), "images")


if __name__ == "__main__":
    main()
