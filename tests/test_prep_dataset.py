import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from prep_dataset import find_models, pick, scene_name  # noqa: E402


def test_shapenet_layout_and_pick(tmp_path):
    for syn, n in [("02691156", 3), ("03001627", 2), ("04379243", 1)]:
        for i in range(n):
            p = tmp_path / syn / f"model{i}" / "models"
            p.mkdir(parents=True)
            (p / "model_normalized.obj").write_text("v 0 0 0\n")
    models = find_models("shapenet", tmp_path)
    assert len(models) == 6 and models[0][0] == "02691156"
    a, b = pick(models, 3, seed=0), pick(models, 3, seed=0)
    assert a == b and len({m[0] for m in a}) == 3          # deterministic, one per category first
    assert scene_name("toys4k", "air plane", "plane_010") == "toys4k_air-plane_plane-010"


def test_exclusion_list_is_sorted_append_only(tmp_path):
    from prep_dataset import add_exclusions
    f = tmp_path / "excl.txt"
    assert add_exclusions(f, ["03001627/b", "02691156/a"]) == ["03001627/b", "02691156/a"]
    assert add_exclusions(f, ["02691156/a", "04379243/c"]) == ["04379243/c"]
    lines = [s for s in f.read_text().splitlines() if not s.startswith("#")]
    assert lines == ["02691156/a", "03001627/b", "04379243/c"]
