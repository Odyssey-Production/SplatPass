import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the launcher is for Windows")

FILES = Path(__file__).parents[1] / "packaging" / "windows"


def _drop(folder: Path, dropped: str, **variables: str) -> subprocess.CompletedProcess:
    """Run the batch file as Explorer does when files are dropped on it."""
    folder.mkdir(exist_ok=True)
    for name in ("SplatPass.bat", "launch.ps1"):
        shutil.copyfile(FILES / name, folder / name)
    environment = {**os.environ, "SPLATPASS_NO_PAUSE": "1", "SPLATPASS_DRY_RUN": "1", **variables}
    command = f'cmd /c ""{folder / "SplatPass.bat"}" {dropped}"'
    return subprocess.run(
        command, capture_output=True, env=environment, encoding="utf-8", errors="replace"
    )


@pytest.mark.parametrize("name", ["plain", "a&b", "wow!", "50%", "%TEMP%", "x(1)", "a^b,c;d=e"])
def test_a_name_that_batch_mangles_arrives_whole(tmp_path, name) -> None:
    video = tmp_path / f"{name}.mp4"
    video.touch()
    result = _drop(tmp_path / "package", str(video))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [str(video)]


def test_names_with_spaces_and_accents_in_an_awkward_folder(tmp_path) -> None:
    videos = [tmp_path / "plan d'été & co.mp4", tmp_path / "other.mp4"]
    for video in videos:
        video.touch()
    result = _drop(tmp_path / "Splat Pass é (1) !%", f'"{videos[0]}" {videos[1]}')
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [str(video) for video in videos]


def test_nothing_dropped_or_missing_is_told(tmp_path) -> None:
    assert "drop a video" in _drop(tmp_path / "package", "").stdout
    result = _drop(tmp_path / "package", str(tmp_path / "gone.mp4"))
    assert result.returncode == 1 and "does not exist" in result.stdout


def test_a_folder_too_deep_or_read_only_is_told(tmp_path) -> None:
    video = tmp_path / "a.mp4"
    video.touch()
    folder = tmp_path / ("long" * 20)
    result = _drop(folder, str(video), SPLATPASS_LONG_PATHS="0")
    assert result.returncode == 1 and "too long" in result.stdout
    # A folder where the test file goes stands for a folder that cannot be written.
    (tmp_path / "package" / "write_test").mkdir(parents=True)
    result = _drop(tmp_path / "package", str(video), SPLATPASS_LONG_PATHS="1")
    assert result.returncode == 1 and "cannot write" in result.stdout


def test_a_cut_download_is_cleared_and_what_is_there_is_not_asked_again(tmp_path) -> None:
    video = tmp_path / "a.mp4"
    video.touch()
    cache = tmp_path / "package" / ".uv" / "cache"
    (cache / ".tmpAbc").mkdir(parents=True)
    (cache / ".tmpAbc" / "part").write_bytes(bytes(1000))
    (cache / "archive").mkdir()
    with (cache / "archive" / "whole").open("wb") as file:
        file.truncate(3 * 1024**3)
    result = _drop(tmp_path / "package", str(video), SPLATPASS_DRY_RUN="room")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "room 7"
    assert not (cache / ".tmpAbc").exists() and (cache / "archive" / "whole").exists()
