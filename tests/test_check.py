import shutil
import subprocess

import pytest

from splatpass import check, cli


def test_every_missing_requirement_is_named(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(check.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shutil, "which", lambda program, path=None: None)
    monkeypatch.setattr(check, "build_environment", lambda: {"PATH": ""})
    monkeypatch.setenv("SPLATPASS_CACHE", str(tmp_path))
    assert cli.main(["check"]) == 1
    text = capsys.readouterr().err
    for name in ("NVIDIA GPU", "FFmpeg", "FFprobe", "Git", "C++ compiler", "CUDA toolkit 12"):
        assert f"missing  {name}" in text
    assert "ok       cache folder" in text and not list(tmp_path.iterdir())


def test_another_cuda_toolkit_is_told(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda program, path=None: "nvcc")
    answer = subprocess.CompletedProcess([], 0, "Cuda compilation tools, release 11.8, V11.8.89")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: answer)
    assert "version 11.8" in check._cuda_toolkit({})


@pytest.mark.parametrize("version, wanted", [("452.06", "too old"), ("621.24", None)])
def test_an_old_driver_is_told(monkeypatch, version, wanted) -> None:
    answer = subprocess.CompletedProcess([], 0, f"{version}\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: answer)
    problem = check._driver()
    assert problem is None if wanted is None else wanted in problem
