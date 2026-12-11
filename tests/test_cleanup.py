"""Clean-up before export (photo2mesh.mesh.cleanup)."""
import numpy as np

from photo2mesh.mesh.cleanup import export_cleanup, face_areas, face_pieces


def grid(n: int, offset=(0.0, 0.0, 0.0), size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """An n x n square of 2 n^2 triangles in the z = 0 plane."""
    xs = np.linspace(0, size, n + 1)
    v = np.array([(x, y, 0.0) for y in xs for x in xs]) + np.asarray(offset)
    f = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1
            f += [(a, b, d), (a, d, c)]
    return v, np.array(f)


def test_pieces_and_areas() -> None:
    v1, f1 = grid(4)
    v2, f2 = grid(1, offset=(5, 0, 0), size=0.05)          # a small floater: 0.0025 of area vs 1
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])
    lab = face_pieces(f, len(v))
    assert len(np.unique(lab)) == 2 and len(np.unique(lab[:len(f1)])) == 1
    assert np.isclose(face_areas(v1, f1).sum(), 1.0)
    keep, info = export_cleanup(v, f)
    assert keep[:len(f1)].all() and not keep[len(f1):].any()
    assert info["pieces_removed"] == 1 and info["zero_area_removed"] == 0


def test_zero_area_faces() -> None:
    v, f = grid(4)
    v = np.vstack([v, [[0.5, 0.5, 0.0]]])
    f = np.vstack([f, [[0, 1, len(v) - 1]], [[2, 2 + 1, 2 + 1]]])   # a proper extra face and a degenerate one
    keep, info = export_cleanup(v, f)
    assert not keep[-1] and keep[-2] and info["zero_area_removed"] == 1


def test_large_second_piece_is_kept() -> None:
    v1, f1 = grid(4)
    v2, f2 = grid(2, offset=(3, 0, 0), size=0.5)           # a quarter of the area: a real part, not a floater
    keep, _ = export_cleanup(np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)]))
    assert keep.all()
