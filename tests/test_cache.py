import pytest
import torch

from splatpass import cache


def test_the_sources_of_a_step_follow_its_imports() -> None:
    names = {path.name for path in cache.sources("train")}
    assert {"train.py", "render.py", "scene.py", "toolchain.py", "popsift.py"} <= names
    assert "solve.py" not in names
    # The C++ that is compiled counts too.
    assert any(path.suffix == ".cpp" for path in cache.sources("features"))


def test_a_key_follows_what_goes_in() -> None:
    first = cache.key("solve", "input", {"pitch": None})[0]
    assert cache.key("solve", "input", {"pitch": None})[0] == first
    assert cache.key("solve", "other", {"pitch": None})[0] != first
    assert cache.key("solve", "input", {"pitch": 5.0})[0] != first
    assert cache.key("train", "input", {"pitch": None})[0] != first


def test_a_result_is_computed_once(tmp_path) -> None:
    calls = []

    def compute() -> dict:
        calls.append(1)
        return {"value": torch.arange(3), "count": 3}

    made_of = cache.key("solve", "input", {})
    # What a stopped run leaves behind is written over.
    (tmp_path / f"camera-{made_of[0]}").mkdir()
    (tmp_path / f"camera-{made_of[0]}" / "camera.part").write_bytes(b"cut")
    assert cache.cached(tmp_path, "camera", made_of, compute)[1] is False
    result, read = cache.cached(tmp_path, "camera", made_of, compute)
    assert read and len(calls) == 1
    assert result["count"] == 3 and result["value"].tolist() == [0, 1, 2]
    assert [p.name for p in tmp_path.iterdir()] == [f"camera-{made_of[0]}"]


def test_a_result_that_cannot_be_read_is_named(tmp_path) -> None:
    made_of = cache.key("solve", "input", {})
    folder = tmp_path / f"camera-{made_of[0]}"
    folder.mkdir()
    (folder / "camera.pt").write_bytes(b"not a tensor")
    with pytest.raises(ValueError, match=r"camera\.pt"):
        cache.cached(tmp_path, "camera", made_of, dict)
