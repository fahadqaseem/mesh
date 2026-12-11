"""render_views --labels: the face index survives the black/white bit planes (decoded as render_views does)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from render_views import label_face_colours  # noqa: E402


def decode(planes: list[np.ndarray]) -> np.ndarray:
    """Face index + 1 from per-group RGB renders, thresholded at 127 like render_views.main."""
    idx = np.zeros(planes[0].shape[0], np.uint32)
    for g, rgb in enumerate(planes):
        bits = rgb[:, :3] > 127
        idx |= sum(bits[:, c].astype(np.uint32) << (3 * g + c) for c in range(3))
    return idx


def test_two_sided_copies_share_the_index():
    n_faces, first = 1000, 70_001                      # part with 1000 faces, after 70,000 faces of earlier parts
    groups = int(np.ceil(np.log2(first + n_faces) / 3))
    planes = [label_face_colours(2 * n_faces, first, n_faces, g) for g in range(groups)]
    idx = decode(planes)
    assert np.array_equal(idx[:n_faces], first + np.arange(n_faces))
    assert np.array_equal(idx[n_faces:], idx[:n_faces])  # the reversed copies (--two-sided) carry the same index


def test_only_black_and_white():
    c = label_face_colours(64, 1, 64, 1)
    assert set(np.unique(c[:, :3])) <= {0, 255} and np.all(c[:, 3] == 255)
