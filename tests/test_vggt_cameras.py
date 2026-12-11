"""Camera variant B (scripts/tsplus_prep.py --cameras vggt): VGGT extrinsics mapped into the GT frame by a similarity."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tsplus_prep import pose_error, vggt_poses_in_gt  # noqa: E402


def rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def test_mapping_recovers_gt_poses(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    gt = []                                                   # camera-to-world, OpenGL axes, GT frame
    for i in range(5):
        c2w = np.eye(4)
        c2w[:3, :3] = rot(rng.normal(size=3), rng.uniform(0, 180))
        c2w[:3, 3] = rng.normal(size=3) * 3
        gt.append(c2w)
    s, R, t = 2.5, rot([1, 2, 3], 40), np.array([0.3, -1.0, 2.0])     # p_gt = s R p + t
    ext = []
    for c2w in gt:                                            # the same cameras in VGGT's frame, OpenCV world-to-camera
        r_cv = c2w[:3, :3] @ np.diag([1.0, -1.0, -1.0])        # camera-to-world rotation, OpenCV axes, GT frame
        c = R.T @ (c2w[:3, 3] - t) / s                         # centre in VGGT's frame
        rc = (R.T @ r_cv).T                                    # world-to-camera rotation in VGGT's frame
        ext.append(np.hstack([rc, (-rc @ c)[:, None]]))
    run = tmp_path / "run"
    (run / "points").mkdir(parents=True)
    (run / "align").mkdir()
    np.savez(run / "points" / "cameras.npz", extrinsic=np.array(ext, np.float32), view_ids=np.array([0, 2, 4, 6, 8]))
    (run / "align" / "sim3.json").write_text(json.dumps({"s": s, "R": R.tolist(), "t": t.tolist()}))
    est = vggt_poses_in_gt(run)
    assert sorted(est) == [0, 2, 4, 6, 8]
    gt_by_id = np.zeros((9, 4, 4))
    for k, vid in enumerate([0, 2, 4, 6, 8]):
        gt_by_id[vid] = gt[k]
        assert np.allclose(est[vid], gt[k], atol=1e-5)
    err = pose_error(est, gt_by_id, [0, 2, 4, 6, 8])
    assert err["centre_rms"] < 1e-5 and err["rot_max_deg"] < 0.05     # float32 extrinsics; arccos near 1
