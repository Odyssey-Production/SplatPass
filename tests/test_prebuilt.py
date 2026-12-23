import json
import subprocess
import sys

import pytest

from splatpass import check, prebuilt


@pytest.fixture(autouse=True)
def forget():
    for loader in (prebuilt._matches, prebuilt.popsift, prebuilt.gsplat):
        loader.cache_clear()
    yield
    for loader in (prebuilt._matches, prebuilt.popsift, prebuilt.gsplat):
        loader.cache_clear()


def _ship(monkeypatch, folder, **changed) -> None:
    built = {**prebuilt.versions(), "architectures": ["75", "86"], **changed}
    (folder / prebuilt.VERSIONS).write_text(json.dumps(built), encoding="utf-8")
    for name in (prebuilt.GSPLAT, prebuilt.POPSIFT):
        (folder / name).write_bytes(b"not a library")
    monkeypatch.setenv("SPLATPASS_PREBUILT", str(folder))
    monkeypatch.setattr(prebuilt.torch.cuda, "get_device_capability", lambda: (8, 9))


def test_without_the_files_nothing_is_said(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setenv("SPLATPASS_PREBUILT", str(tmp_path))
    assert prebuilt.popsift() is None and not prebuilt.gsplat()
    assert not caplog.records


def test_other_versions_are_told_in_one_line(monkeypatch, tmp_path, caplog) -> None:
    _ship(monkeypatch, tmp_path, torch="1.0.0")
    assert prebuilt.popsift() is None and not prebuilt.gsplat()
    assert len(caplog.records) == 1 and "torch 1.0.0" in caplog.text


def test_a_file_that_does_not_load_is_not_a_crash(monkeypatch, tmp_path, caplog) -> None:
    _ship(monkeypatch, tmp_path)
    assert prebuilt.popsift() is None and not prebuilt.gsplat()
    assert caplog.text.count("does not load") == 2


def test_a_card_runs_code_of_its_major_version_up_to_its_minor() -> None:
    assert prebuilt.covers(["75", "86"], (8, 9)) and prebuilt.covers(["120"], (12, 0))
    assert not prebuilt.covers(["75", "86"], (8, 0))
    assert not prebuilt.covers(["120"], (13, 0))


def test_nothing_to_compile_asks_for_no_compiler(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(check.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prebuilt, "popsift", lambda: tmp_path)
    monkeypatch.setattr(prebuilt, "gsplat", lambda: True)
    monkeypatch.setenv("SPLATPASS_CACHE", str(tmp_path))
    names = [name for name, _ in check.requirements()]
    assert [n for n in names if n != "NVIDIA driver"] == [
        "NVIDIA GPU",
        "FFmpeg",
        "FFprobe",
        "compiled libraries",
        "cache folder",
    ]


@pytest.mark.gpu
def test_the_shipped_libraries_load_in_a_new_process() -> None:
    if not (prebuilt.folder() / prebuilt.VERSIONS).is_file():
        pytest.skip("no compiled libraries to load")
    # PopSift first: it must find the CUDA runtime of torch without gsplat having loaded it.
    program = """
import numpy as np
from splatpass import popsift, prebuilt
picture = np.random.default_rng(0).random((90, 160)).astype(np.float32).repeat(4, 0).repeat(4, 1)
assert popsift.build_library().parent == prebuilt.folder()
with popsift.PopSift() as detector:
    assert len(detector.extract(picture)[0]) > 100
assert prebuilt.gsplat()
from gsplat.cuda._backend import _C
assert str(prebuilt.folder()) in _C.__file__
"""
    subprocess.run([sys.executable, "-c", program], check=True)
