"""Metric3D normal maps for a Blender-format scene folder, made exactly as TS+ makes them for COLMAP scenes.

Usage (tsplus env, GPU; PYTHONPATH must include .envs/tsplus-build/pkg, TORCH_HOME=ckpt/torch_home):
    python scripts/tsplus_normals.py --scene outputs/tsplus_routeA/<s>/scene [--split train]

TS+ computes normals only in its COLMAP reader (third_party/triangle-splatting2/scene/dataset_readers.py:92-195); its
Blender reader leaves normal_map = None, and train.py:140 needs it. This script repeats the COLMAP reader's steps for
our images: Metric3D ViT-Large from the pinned torch.hub folder (ckpt/torch_home/hub/yvanyin_metric3d_main, eb5b6fa,
loaded with source='local' so nothing is fetched), image -> ToTensor -> resize_to_multiple(28) (TS+'s own function) ->
model.inference -> prediction_normal[:, :3] -> bilinear back to the image size -> (n + 1) / 2 -> uint8 PNG written
with cv2 (RGB -> BGR), the file TS+ itself writes and re-reads (:137-140, :185-189). Only the photos are used.
Writes <scene>/normals/<image_name>.png for every frame of transforms_<split>.json, and normals.json (timing).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TSPLUS = ROOT / "third_party" / "triangle-splatting2"
sys.path.insert(0, str(TSPLUS))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--split", default="train", choices=["train", "test", "both"])
    args = ap.parse_args()

    import cv2
    import numpy as np
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    from scene.dataset_readers import resize_to_multiple          # TS+'s own resize (multiple of 28)

    scene = Path(args.scene)
    splits = ["train", "test"] if args.split == "both" else [args.split]
    frames = [fr for s in splits for fr in json.loads((scene / f"transforms_{s}.json").read_text())["frames"]]
    out = scene / "normals"
    out.mkdir(exist_ok=True)
    todo = [fr for fr in frames if not (out / f"{Path(fr['file_path']).name}.png").exists()]
    if not todo:
        print(f"[tsplus_normals] {scene}: all {len(frames)} normal maps exist")
        return
    hub = Path(os.environ.get("TORCH_HOME", ROOT / "ckpt" / "torch_home")) / "hub" / "yvanyin_metric3d_main"
    t0 = time.time()
    model = torch.hub.load(str(hub), "metric3d_vit_large", source="local", pretrain=True)
    model.eval().cuda()
    load_s = time.time() - t0
    t0 = time.time()
    for fr in todo:
        name = Path(fr["file_path"]).name
        image = Image.open(scene / f"{fr['file_path']}.png").convert("RGB")
        size = image.size[::-1]                                       # (H, W)
        rgb = transforms.ToTensor()(image).unsqueeze(0).cuda()
        with torch.no_grad():
            _, _, output = model.inference({"input": resize_to_multiple(rgb, multiple=28)})
            n = torch.nn.functional.interpolate(output["prediction_normal"][:, :3], size=size, mode="bilinear",
                                                align_corners=False)
        n = np.transpose(n.squeeze().cpu().numpy(), (1, 2, 0))
        u8 = (((n + 1.0) / 2.0).clip(0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    info = {"model": "metric3d_vit_large", "hub": str(hub), "n": len(todo), "splits": splits,
            "load_s": round(load_s, 1), "infer_s": round(time.time() - t0, 1)}
    (out / "normals.json").write_text(json.dumps(info, indent=2))
    print(f"[tsplus_normals] {scene}: {len(todo)} normal maps in {info['infer_s']} s (model load {info['load_s']} s)")


if __name__ == "__main__":
    main()
