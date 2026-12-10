"""Run-time fixes for Triangle Splatting+ (third_party/triangle-splatting2 @ fcde03d) in our tsplus env.

third_party/ is never edited: the fixes replace functions in memory. Used by scripts/tsplus_from_mesh.py (training) and
scripts/tsplus_render.py (TS+'s render.py), the two TS+ entry points that load a Blender-format scene.

1. Blender reader. scene/dataset_readers.py:306 builds every image with
       Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
   Pillow 12.2 (our env) refuses signed 8-bit data for an "RGB" image ("TypeError: Cannot handle this data type:
   (1, 1, 3), |i1"; first seen in jobs 43642793-43642795, 10 Dec). Casting floats above 127 to int8 is also undefined
   in NumPy; older Pillow reinterpreted the bytes as unsigned. The replacement below is the same function, line for
   line, with dtype=np.uint8. readNerfSyntheticInfo looks the function up as a module global at call time, so
   replacing the module attribute is enough.
"""
from __future__ import annotations


def patch_blender_reader() -> None:
    """Install the fixed readCamerasFromTransforms in TS+'s scene.dataset_readers (TS+ must be on sys.path)."""
    import json
    import os
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from scene import dataset_readers as dr
    from utils.graphics_utils import focal2fov, fov2focal

    def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
        cam_infos = []
        with open(os.path.join(path, transformsfile)) as json_file:
            contents = json.load(json_file)
            fovx = contents["camera_angle_x"]
            frames = contents["frames"]
            for idx, frame in enumerate(frames):
                cam_name = os.path.join(path, frame["file_path"] + extension)
                c2w = np.array(frame["transform_matrix"])
                c2w[:3, 1:3] *= -1                                  # OpenGL/Blender axes -> COLMAP axes
                w2c = np.linalg.inv(c2w)
                R = np.transpose(w2c[:3, :3])                       # stored transposed for the CUDA code
                T = w2c[:3, 3]
                image_path = os.path.join(path, cam_name)
                image_name = Path(cam_name).stem
                image = Image.open(image_path)
                im_data = np.array(image.convert("RGBA"))
                bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
                norm_data = im_data / 255.0
                arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
                image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")   # the fix: uint8, not byte
                fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
                cam_infos.append(dr.CameraInfo(uid=idx, R=R, T=T, FovY=fovy, FovX=fovx, image=image,
                                               image_path=image_path, image_name=image_name,
                                               width=image.size[0], height=image.size[1]))
        return cam_infos

    dr.readCamerasFromTransforms = readCamerasFromTransforms
