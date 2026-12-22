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


def test_no_space_and_older_files_are_told(tmp_path, monkeypatch, caplog) -> None:
    (tmp_path / "shot.0009.exr").touch()
    cli._warn_about_others(tmp_path, "shot", [10, 11])
    assert "shot.0009.exr" in caplog.text and (tmp_path / "shot.0009.exr").exists()
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(9, 9, 1000))
    with pytest.raises(OSError, match="GB free"):
        cli._check_space(tmp_path, cli.Shot(tmp_path, 1920, 1080, 24.0, None), 100)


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
    assert caplog.text.count("from the work folder") == 5
    assert (out / "plate_v1.1006.exr").is_file()
    with OpenEXR.File(str(out / "plate_v1.1006.exr"), separate_channels=True) as file:
        np.testing.assert_allclose(file.channels()["plate_v1.WorldP.X"].pixels, first, atol=1e-4)
