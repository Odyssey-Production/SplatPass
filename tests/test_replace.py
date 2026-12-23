from pathlib import Path

import pytest

from splatpass import cache
from splatpass.export import _remove_parts


def _held(monkeypatch: pytest.MonkeyPatch, times: int) -> None:
    """Refuse the replacement this many times, as Windows does while a file is open."""
    real = Path.replace
    left = [times]

    def replace(part: Path, path: Path) -> Path:
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "Access is denied")
        return real(part, path)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(cache.time, "sleep", lambda seconds: None)


def test_a_file_held_for_a_moment_is_replaced(tmp_path, monkeypatch) -> None:
    (tmp_path / "a.part").write_text("new")
    (tmp_path / "a.exr").write_text("old")
    _held(monkeypatch, cache.TRIES - 1)
    cache.replace(tmp_path / "a.part", tmp_path / "a.exr")
    assert (tmp_path / "a.exr").read_text() == "new"


def test_a_file_that_stays_held_is_named(tmp_path, monkeypatch) -> None:
    (tmp_path / "a.part").write_text("new")
    _held(monkeypatch, cache.TRIES)
    with pytest.raises(PermissionError, match=r"a\.exr.*another program has it open"):
        cache.replace(tmp_path / "a.part", tmp_path / "a.exr")


def test_unfinished_files_of_this_shot_only_are_removed(tmp_path) -> None:
    ours = ["sh[1].part", "sh[1].1001.part"]
    others = ["sh[1].1001.exr", "sh[1]_b.1001.part", "other.part", "sh1.part"]
    for name in ours + others:
        (tmp_path / name).write_text("")
    _remove_parts(tmp_path, "sh[1]")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(others)
