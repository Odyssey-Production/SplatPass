import logging
import shutil

import numpy as np
import OpenEXR
import pytest
import torch

from splatpass import cli
from synthetic import make_shot


def test_an_error_is_one_line(tmp_path, capsys) -> None:
    assert cli.main(["run", str(tmp_path / "nothing.mov"), str(tmp_path / "out")]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: no file or folder")


def test_the_name_of_the_shot_makes_one_layer(tmp_path) -> None:
    (tmp_path / "plate v2.final.mov").touch()
    assert cli._name(tmp_path / "plate v2.final.mov") == "plate_v2_final"
    (tmp_path / "take.3").mkdir()
    assert cli._name(tmp_path / "take.3") == "take_3"
    (tmp_path / "plan é.mov").touch()
    assert cli._name(tmp_path / "plan é.mov") == "plan__"
    (tmp_path / "Кадр.mov").touch()
    assert cli._name(tmp_path / "Кадр.mov") == "shot"


@pytest.mark.parametrize(
    "options, message",
    [
        (["--fov", "200"], "--fov"),
        (["--first-frame", "-1"], "--first-frame"),
        (["--measure", "1001", "a", "1", "20", "20", "1"], "five numbers"),
        (["--measure", "1001", "1", "1", "20", "20", "0"], "above 0"),
        (["--measure", "1001", "1", "1", "70", "20", "1"], "outside"),
        (["--measure", "1001", "1", "1", "4", "4", "1"], "apart"),
    ],
)
def test_a_wrong_option_is_told_before_any_step(tmp_path, capsys, options, message) -> None:
    pictures = tmp_path / "plate"
    pictures.mkdir()
    cv2 = pytest.importorskip("cv2")
    assert cv2.imwrite(str(pictures / "1.png"), np.zeros((48, 64, 3), np.uint8))
    assert cli.main(["run", str(pictures), str(tmp_path / "out"), *options]) == 1
    error = capsys.readouterr().err
    assert message in error and "step" not in error
    assert not (tmp_path / "out").exists()


def test_no_space_and_older_files_are_told(tmp_path, monkeypatch, caplog) -> None:
    (tmp_path / "shot.0009.exr").touch()
    cli._warn_about_others(tmp_path, "shot", [10, 11])
    assert "shot.0009.exr" in caplog.text and (tmp_path / "shot.0009.exr").exists()
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(9, 9, 1000))
    with pytest.raises(OSError, match="GB free"):
        cli._check_space(tmp_path, cli.Shot(tmp_path, 1920, 1080, 24.0, None), "shot", [10])
    # A file that is written over is not counted again.
    shot = cli.Shot(tmp_path, 10, 10, 24.0, None)
    (tmp_path / "shot.0010.exr").write_bytes(bytes(3000))
    cli._check_space(tmp_path, shot, "shot", [10])
    with pytest.raises(OSError, match="GB free"):
        cli._check_space(tmp_path, shot, "shot", [11])


@pytest.mark.gpu
def test_the_whole_chain_then_again_from_the_work_folder(tmp_path, caplog) -> None:
    cv2 = pytest.importorskip("cv2")
    shot = make_shot(width=960, height=540, frames=48, device="cuda")
    pictures = tmp_path / "plate.v1"
    pictures.mkdir()
    for number, image in enumerate(shot.images, 1):
        rgb = (image * 65535).round().cpu().numpy().astype(np.uint16)
        assert cv2.imwrite(str(pictures / f"{number:03d}.png"), rgb[..., ::-1])
    out = tmp_path / "out"
    arguments = ["run", str(pictures), str(out)]
    with caplog.at_level(logging.INFO):
        assert cli.main(arguments) == 0
    assert "from the work folder" not in caplog.text
    exr = sorted(out.glob("*.exr"))
    assert [p.name for p in exr] == [f"plate_v1.{n:04d}.exr" for n in range(1, 49)]
    assert (out / "plate_v1.usda").is_file()
    with OpenEXR.File(str(exr[5]), separate_channels=True) as file:
        first = file.channels()["plate_v1.WorldP.X"].pixels.copy()

    caplog.clear()
    torch.cuda.empty_cache()
    with caplog.at_level(logging.INFO):
        assert cli.main([*arguments, "--first-frame", "1001"]) == 0
    assert caplog.text.count("from the work folder") == 7
    assert (out / "plate_v1.1006.exr").is_file()
    with OpenEXR.File(str(out / "plate_v1.1006.exr"), separate_channels=True) as file:
        np.testing.assert_allclose(file.channels()["plate_v1.WorldP.X"].pixels, first, atol=1e-4)


def test_a_motion_result_without_its_frames_is_made_again(tmp_path) -> None:
    result, frames = tmp_path / "motion.pt", tmp_path / "frames"
    frames.mkdir()
    result.touch()
    for number in (0, 1):
        cli.frame_file(frames, number).touch()
    cli._forget_without_frames(result, frames, 2)
    assert result.exists()
    cli.frame_file(frames, 1).unlink()
    cli._forget_without_frames(result, frames, 2)
    assert not result.exists()
