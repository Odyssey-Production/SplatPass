import os
import sys
from pathlib import Path

import numpy as np
import pytest

from splatpass import popsift


def test_cache_folder_can_be_chosen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SPLATPASS_CACHE", str(tmp_path))
    assert popsift.cache_folder() == tmp_path


def test_a_machine_without_gpu_is_told_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="an NVIDIA GPU is needed"):
        popsift.PopSift()


def test_a_missing_tool_is_named(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no-such-tool is not installed"):
        popsift._run(["no-such-tool"], {"PATH": str(tmp_path)}, tmp_path / "log")


def test_a_failed_command_shows_its_log(tmp_path: Path) -> None:
    command = [Path(sys.executable).name, "-c", "print('the reason'); raise SystemExit(1)"]
    environment = {**os.environ, "PATH": str(Path(sys.executable).parent)}
    with pytest.raises(RuntimeError, match="the reason"):
        popsift._run(command, environment, tmp_path / "log")


def _blobs(centres: list[tuple[float, float]], sigma: float, width: int) -> np.ndarray:
    y, x = np.mgrid[:240, :width] + 0.5
    image = np.full(x.shape, 0.2)
    for cx, cy in centres:
        image += 0.6 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    return image.astype(np.float32)


@pytest.mark.gpu
def test_blobs_are_found_at_their_centres() -> None:
    centres = [(60.5, 50.5), (160.0, 120.0), (250.25, 180.75)]
    with popsift.PopSift() as detector:
        # A small picture is searched doubled, a large one at its own size. The detector serves
        # every frame of a shot, and starts again when the size asks for the other way.
        for width in (320, 320, 2400, 320):
            points, scales, descriptors = detector.extract(_blobs(centres, 5.0, width))
            for centre in centres:
                assert np.linalg.norm(points - centre, axis=1).min() < 0.1
    assert len(scales) == len(descriptors) == len(points)
    np.testing.assert_allclose(np.linalg.norm(descriptors, axis=1), 512, rtol=0.05)


@pytest.mark.gpu
def test_bytes_are_refused() -> None:
    with popsift.PopSift() as detector, pytest.raises(ValueError, match="32 bit floats"):
        detector.extract(np.zeros((32, 32), np.uint8))
