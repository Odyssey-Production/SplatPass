import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from splatpass import prebuilt

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("build_zip", ROOT / "packaging" / "build_zip.py")
build_zip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_zip)


def _archive(folder: Path, name: str, members: list[str]) -> tuple[str, str]:
    """A stand-in for a download, with the address and sha256 it would be pinned by."""
    with zipfile.ZipFile(folder / name, "w") as archive:
        for member in members:
            archive.writestr(member, member)
    return f"https://example.invalid/{name}", hashlib.sha256(
        (folder / name).read_bytes()
    ).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch) -> dict[str, Path]:
    folders = {name: tmp_path / name for name in ("prebuilt", "downloads", "runtime", "out")}
    for folder in folders.values():
        folder.mkdir()
    for name in (prebuilt.GSPLAT, prebuilt.POPSIFT):
        (folders["prebuilt"] / name).write_bytes(b"library")
    built = {**prebuilt.versions(), "architectures": ["86"]}
    (folders["prebuilt"] / prebuilt.VERSIONS).write_text(json.dumps(built), encoding="utf-8")
    for name in build_zip.RUNTIME:
        (folders["runtime"] / name).write_bytes(b"runtime")
    downloads = folders["downloads"]
    monkeypatch.setattr(build_zip, "UV", _archive(downloads, "uv.zip", ["uv.exe", "uvx.exe"]))
    members = ["f/LICENSE.txt", "f/bin/", "f/bin/ffmpeg.exe", "f/bin/ffplay.exe", "f/bin/a.dll"]
    members += ["f/include/a.h"]
    monkeypatch.setattr(build_zip, "FFMPEG", _archive(downloads, "ffmpeg.zip", members))
    return folders


def _build(folders: dict[str, Path]) -> Path:
    return build_zip.build(
        folders["out"], folders["prebuilt"], folders["downloads"], folders["runtime"]
    )


def test_the_zip_holds_what_a_user_needs(inputs) -> None:
    with zipfile.ZipFile(_build(inputs)) as package:
        names = set(package.namelist())
    wanted = ["SplatPass.bat", "check.bat", "launch.ps1", "How to use.txt", "uv.exe", "uv.lock"]
    wanted += ["pyproject.toml", "README.md", "LICENSE", "src/splatpass/cli.py"]
    wanted += ["src/splatpass/popsift_wrapper/CMakeLists.txt", "ffmpeg/bin/ffmpeg.exe"]
    wanted += ["ffmpeg/bin/a.dll", "prebuilt/versions.json", "vcredist/msvcp140.dll"]
    licences = ["FFmpeg.txt", "GLM.txt", "gsplat.txt", "PopSift-MPL-2.0.md", "uv-MIT.txt"]
    wanted += [f"licences/{name}" for name in [*licences, "SOURCES.txt"]]
    assert {f"SplatPass/{name}" for name in wanted} <= names
    assert not [n for n in names if "ffplay" in n or "include" in n or "__pycache__" in n]


def test_a_changed_download_is_refused(inputs, monkeypatch) -> None:
    monkeypatch.setattr(build_zip, "UV", (build_zip.UV[0], "0" * 64))
    with pytest.raises(ValueError, match="sha256"):
        _build(inputs)
    assert not list(inputs["out"].iterdir())


def test_libraries_of_other_versions_are_refused(inputs) -> None:
    built = {**prebuilt.versions(), "torch": "1.0.0"}
    (inputs["prebuilt"] / prebuilt.VERSIONS).write_text(json.dumps(built), encoding="utf-8")
    with pytest.raises(ValueError, match=r"torch 1\.0\.0"):
        _build(inputs)
