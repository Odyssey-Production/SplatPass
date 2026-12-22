import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from splatpass.media import open_shot, read_frames

# RGB, 16 bit, one colour per column of the test videos.
COLORS = np.array([[50000, 8000, 8000], [8000, 50000, 8000], [8000, 8000, 50000]], np.uint16)


def _write_image(path: Path, rgb: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix, rgb[..., ::-1])
    assert ok
    data.tofile(path)


def _ffmpeg(*arguments: object) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, arguments)], check=True)


def _stripes(width: int, height: int) -> np.ndarray:
    return np.repeat(COLORS[np.arange(width) * 3 // width][None], height, axis=0)


def _video(folder: Path, width: int, height: int, matrix: str, tag: str) -> Path:
    """Three frames of colour stripes, encoded to YUV with `matrix` and tagged `tag`."""
    source = folder / "source.png"
    _write_image(source, _stripes(width, height))
    path = folder / "video.mkv"
    convert = f"scale=out_color_matrix={matrix},format=yuv444p,setparams=colorspace={tag}"
    _ffmpeg("-loop", 1, "-framerate", 30, "-i", source, "-frames:v", 3, "-vf", convert,
            "-c:v", "ffv1", path)  # fmt: skip
    return path


def test_folder_is_read_in_numeric_order_at_full_depth(tmp_path: Path) -> None:
    folder = tmp_path / "plan é"
    folder.mkdir()
    for number in (10, 2, 1):
        _write_image(folder / f"f{number}.png", np.full((4, 6, 3), number * 1000, np.uint16))
    (folder / "notes.txt").write_text("not a frame")
    shot = open_shot(folder)
    assert (shot.width, shot.height, shot.fps) == (6, 4, 24)
    assert [frame[0, 0, 0] for frame in read_frames(shot)] == [1000, 2000, 10000]
    assert open_shot(folder, fps=30).fps == 30


def test_8_bit_images_become_16_bit_rgb(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.png", np.full((4, 6, 3), (255, 128, 0), np.uint8))
    frame = next(read_frames(open_shot(tmp_path)))
    assert frame.dtype == np.uint16
    assert frame[0, 0].tolist() == [65535, 128 * 257, 0]


def test_folder_with_another_size_is_refused(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.png", np.zeros((4, 6, 3), np.uint8))
    _write_image(tmp_path / "b.png", np.zeros((4, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="size"):
        list(read_frames(open_shot(tmp_path)))


def test_unusable_inputs_name_the_cause(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        open_shot(tmp_path / "missing.mov")
    with pytest.raises(ValueError, match="no PNG"):
        open_shot(tmp_path)
    with pytest.raises(ValueError, match="frame rate"):
        open_shot(tmp_path, fps=0)
    broken = tmp_path / "broken.mov"
    broken.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot read"):
        open_shot(broken)


@pytest.mark.parametrize(
    ("width", "height", "encoded", "tag", "forced"),
    [
        (1920, 1080, "bt709", "unknown", "bt709"),
        (1280, 544, "bt709", "unknown", "bt709"),  # HD cropped to a wide format
        (720, 576, "bt601", "unknown", "bt601"),
        (1280, 720, "bt601", "smpte170m", None),  # a tag wins over the size
    ],
)
def test_video_colours_use_the_right_matrix(
    tmp_path: Path, width: int, height: int, encoded: str, tag: str, forced: str | None
) -> None:
    shot = open_shot(_video(tmp_path, width, height, encoded, tag))
    assert (shot.width, shot.height, shot.fps, shot.matrix) == (width, height, 30, forced)
    frames = list(read_frames(shot))
    assert len(frames) == 3
    middles = frames[0][height // 2, [width // 6, width // 2, 5 * width // 6]]
    # The other matrix moves these colours by several thousand.
    assert np.abs(middles.astype(int) - COLORS).max() < 700


def test_rotation_of_the_file_is_applied(tmp_path: Path) -> None:
    image = np.zeros((48, 96, 3), np.uint8)
    image[:, :48] = 255  # white on the left
    _write_image(tmp_path / "source.png", image)
    flat, turned = tmp_path / "flat.mp4", tmp_path / "turned.mp4"
    _ffmpeg("-loop", 1, "-i", tmp_path / "source.png", "-frames:v", 2, "-c:v", "mpeg4",
            "-pix_fmt", "yuv420p", flat)  # fmt: skip
    _ffmpeg("-display_rotation", 90, "-i", flat, "-c", "copy", turned)
    shot = open_shot(turned)
    assert (shot.width, shot.height) == (48, 96)
    frame = next(read_frames(shot))
    # A rotation of 90 degrees is counter-clockwise: the left side goes to the bottom.
    assert frame[72, 24, 0] > 50000
    assert frame[24, 24, 0] < 15000
