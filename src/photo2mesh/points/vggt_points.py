"""Multi-view photos → dense coloured point cloud with VGGT.

Requires the VGGT repo installed (see README): `pip install -e third_party/vggt`.
Weights: the local copy in ckpt/vggt (facebook/VGGT-1B, downloaded with `hf download`, see README); config key
points.vggt_ckpt. A Hugging Face repo id also works (downloads into the HF cache on first use).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..device import pick_device


def load_images(image_paths: list[str], img_size: int = 518):
    """VGGT's "crop" preprocessing (vggt.utils.load_fn) with a configurable width (multiple of 14; VGGT uses 518).

    At 518 this calls VGGT's own loader unchanged. Smaller sizes use fewer tokens per image, so more views fit in memory.
    """
    import torch
    from PIL import Image
    from torchvision import transforms as TF
    from vggt.utils.load_fn import load_and_preprocess_images

    if img_size == 518:
        return load_and_preprocess_images(image_paths)
    if img_size % 14:
        raise ValueError(f"img_size must be a multiple of 14, got {img_size}")
    out = []
    for path in image_paths:
        img = Image.open(path)
        if img.mode == "RGBA":
            img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
        img = img.convert("RGB")
        w, h = img.size
        new_h = round(h * (img_size / w) / 14) * 14
        x = TF.ToTensor()(img.resize((img_size, new_h), Image.Resampling.BICUBIC))
        if new_h > img_size:
            y0 = (new_h - img_size) // 2
            x = x[:, y0:y0 + img_size, :]
        out.append(x)
    return torch.stack(out)


LAST_STATS: dict = {}   # timing and memory of the last run_vggt call (load_s, warmup_s, infer_s, gpu_peak_*_gb, ...)


def run_vggt(image_paths: list[str], use_depth_unprojection: bool = True, img_size: int = 518,
             ckpt: str = "ckpt/vggt", device: str | None = None, dtype: str = "fp32") -> dict[str, np.ndarray]:
    """Run VGGT on a list of images of one object/scene (img_size: input width, see load_images).

    ckpt: local folder with config.json + model.safetensors (or a Hugging Face repo id); device: see pick_device;
    dtype: fp32 (as on the Mac, all results up to 2026-12-02) or bf16 (autocast, CUDA compute capability >= 8 only;
    the VGGT authors' default, faster and lighter, but not bit-comparable with the earlier numbers).

    Returns a dict of numpy arrays:
        points (S, H, W, 3), conf (S, H, W), colors (S, H, W, 3) in [0, 1], depth (S, H, W),
        extrinsic (S, 3, 4) camera-from-world (OpenCV), intrinsic (S, 3, 3),
        cam_centres (S, 3) in world coordinates,
        world_points (S, H, W, 3) and world_points_conf (S, H, W): the point head's own output, always included so
        one VGGT pass can feed both variants (see use_point_head).
    """
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = pick_device(device)
    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"VGGT dtype must be fp32 or bf16, got {dtype}")
    use_amp = dtype == "bf16"
    if use_amp and not (device.startswith("cuda") and torch.cuda.get_device_capability(torch.device(device))[0] >= 8):
        raise ValueError("bf16 needs a CUDA GPU with compute capability >= 8 (L40S, H200); use dtype fp32")
    if ckpt.startswith(("ckpt", ".", "/")) and not Path(ckpt).is_dir():     # local path (else: a Hugging Face repo id)
        raise FileNotFoundError(f"VGGT checkpoint folder not found: {ckpt} (see README: hf download facebook/VGGT-1B)")
    import time
    cuda = device.startswith("cuda")
    t0 = time.time()
    model = VGGT.from_pretrained(ckpt).to(device).eval()
    images = load_images(image_paths, img_size).to(device)    # (S, 3, H, W) in [0, 1]
    if cuda:
        torch.cuda.synchronize()
    t_load = time.time()

    def forward(x):
        with torch.no_grad():
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(x)
            return model(x)

    if cuda:      # untimed one-image pass first: CUDA modules, cuBLAS / cuDNN handles (the first process of a job paid
        forward(images[:1])            # ~3 s more inside the timed pass without it; rigs job 43643645)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()                    # the peak below includes the weights already loaded
    t1 = time.time()
    pred = forward(images)
    if cuda:
        torch.cuda.synchronize()
    LAST_STATS.clear()
    LAST_STATS.update(n_views=len(image_paths), load_s=t_load - t0, warmup_s=t1 - t_load, infer_s=time.time() - t1,
                      gpu_peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
                      gpu_peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9 if cuda else None,
                      device_name=torch.cuda.get_device_name(torch.device(device)) if cuda else device)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    extrinsic, intrinsic = extrinsic[0].float().cpu().numpy(), intrinsic[0].float().cpu().numpy()
    if use_depth_unprojection:
        # VGGT authors: unprojected depth is usually more accurate than the point head
        depth = pred["depth"][0].float().cpu().numpy()
        points = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
        conf = pred["depth_conf"][0].float().cpu().numpy()
    else:
        points = pred["world_points"][0].float().cpu().numpy()
        conf = pred["world_points_conf"][0].float().cpu().numpy()

    depth_map = pred["depth"][0].float().cpu().numpy().reshape(points.shape[:3])   # for depth-edge filtering
    rot, trans = extrinsic[:, :, :3], extrinsic[:, :, 3]
    cam_centres = -np.einsum("sji,sj->si", rot, trans)              # C = -R^T t
    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()
    return {"points": np.asarray(points, np.float32), "conf": np.asarray(conf, np.float32),
            "colors": colors, "extrinsic": extrinsic, "intrinsic": intrinsic,
            "cam_centres": cam_centres.astype(np.float32), "depth": depth_map.astype(np.float32),
            "world_points": pred["world_points"][0].float().cpu().numpy().astype(np.float32),
            "world_points_conf": pred["world_points_conf"][0].float().cpu().numpy().astype(np.float32)}


def use_point_head(pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Swap in the point head's world points and confidence (in place), with per-view depth taken from those points.

    The depth maps are the z of each point head point in its own camera, so filters that use depth (silhouette
    erosion, multi-view consistency) check the point head against itself rather than against the depth head.
    Cameras stay VGGT's own predictions: a known focal cannot be applied to the point head.
    """
    wp = pred["world_points"]
    ext = pred["extrinsic"]
    cam = np.einsum("sij,shwj->shwi", ext[:, :, :3], wp) + ext[:, None, None, :, 3]
    pred["points"], pred["conf"] = wp.astype(np.float32), pred["world_points_conf"].astype(np.float32)
    pred["depth"] = cam[..., 2].astype(np.float32)
    return pred


def set_known_intrinsics(pred: dict[str, np.ndarray], size: int, yfov_deg: float,
                         focal_scale: float = 1.0) -> dict[str, np.ndarray]:
    """Calibrated setting (in place): replace VGGT's focal by the known one and re-unproject the depth maps.

    For our renders the focal follows from the image size and vertical field of view (as EXIF would give for real
    photos); the principal point is the image centre.
    """
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    k = pred["intrinsic"].copy()
    f = focal_scale * (size / 2.0) / np.tan(np.deg2rad(yfov_deg) / 2.0)   # focal_scale != 1 only for the focal fit
    k[:, 0, 0] = k[:, 1, 1] = f
    k[:, 0, 2] = k[:, 1, 2] = size / 2.0
    pred["intrinsic"] = k
    pred["points"] = unproject_depth_map_to_point_map(pred["depth"][..., None], pred["extrinsic"], k).astype(np.float32)
    return pred


def flatten_views(pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Flatten per-view maps to per-point arrays, keeping which camera saw each point."""
    s, h, w, _ = pred["points"].shape
    view_id = np.repeat(np.arange(s), h * w)
    return {"points": pred["points"].reshape(-1, 3), "conf": pred["conf"].reshape(-1),
            "colors": pred["colors"].reshape(-1, 3), "viewpoints": pred["cam_centres"][view_id]}


def list_images(folder: str | Path) -> list[str]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(str(p) for p in Path(folder).iterdir() if p.suffix.lower() in exts)
