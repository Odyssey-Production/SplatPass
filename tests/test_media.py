import subprocess
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
import pytest

from splatpass.media import open_shot, read_frames
from synthetic import make_shot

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


def _write_exr(path: Path, channels: dict, **header) -> None:
    base = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File({**base, **header}, channels) as file:
        file.write(str(path))


def _linear(rgb: np.ndarray) -> np.ndarray:
    value = rgb.astype(np.float64) / 65535
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32)


def _rgb(picture: np.ndarray, layer: str = "") -> dict:
    return {f"{layer}{name}": picture[..., i].copy() for i, name in enumerate("RGB")}


def test_linear_exr_gives_the_same_frames_as_png(tmp_path: Path) -> None:
    shot = make_shot(width=64, height=48, frames=3)
    pictures, linear = tmp_path / "png", tmp_path / "exr é"
    pictures.mkdir()
    linear.mkdir()
    for number, image in enumerate(shot.images, 1001):
        rgb = (image * 65535).round().numpy().astype(np.uint16)
        _write_image(pictures / f"a.{number}.png", rgb)
        _write_exr(linear / f"a.{number}.exr", _rgb(_linear(rgb)))
    wanted = read_frames(open_shot(pictures))
    for one, other in zip(wanted, read_frames(open_shot(linear)), strict=True):
        assert np.abs(one.astype(int) - other.astype(int)).max() <= 2


@pytest.mark.parametrize("corner", [(2, 1), (-2, -1)])
def test_the_data_window_is_put_back_in_the_picture(tmp_path: Path, corner) -> None:
    x, y = corner
    data = np.ones((3, 4, 3), np.float16)
    windows = {
        "displayWindow": (np.array([0, 0], np.int32), np.array([7, 5], np.int32)),
        "dataWindow": (np.array([x, y], np.int32), np.array([x + 3, y + 2], np.int32)),
    }
    _write_exr(tmp_path / "a.exr", _rgb(data), **windows)
    shot = open_shot(tmp_path)
    assert (shot.width, shot.height) == (8, 6)
    frame = next(read_frames(shot))[..., 0]
    wanted = np.zeros((6, 8), np.uint16)
    wanted[max(y, 0) : y + 3, max(x, 0) : x + 4] = 65535
    assert np.array_equal(frame, wanted)


def test_colours_in_a_layer_and_odd_values(tmp_path: Path) -> None:
    picture = np.zeros((2, 3, 3), np.float32)
    picture[0, 0] = np.nan, np.inf, -np.inf
    picture[0, 1] = 5.0, -1.0, 1.0
    depth = {"Z": np.zeros((2, 3), np.float32)}
    _write_exr(tmp_path / "a.exr", {**_rgb(picture, "beauty."), **depth})
    frame = next(read_frames(open_shot(tmp_path)))
    assert frame[0, 0].tolist() == [0, 65535, 0]
    assert frame[0, 1].tolist() == [65535, 0, 65535]


def test_exr_without_one_clear_picture_is_refused(tmp_path: Path) -> None:
    picture = np.zeros((2, 3, 3), np.float32)
    path = tmp_path / "a.exr"
    _write_exr(path, {**_rgb(picture, "diffuse."), **_rgb(picture, "specular.")})
    with pytest.raises(ValueError, match="diffuse, specular"):
        open_shot(tmp_path)
    _write_exr(path, _rgb(picture), splatpassScale=1.0)
    with pytest.raises(ValueError, match="passes written by SplatPass"):
        open_shot(tmp_path)
    path.write_bytes(b"not a picture")
    with pytest.raises(ValueError, match="EXR"):
        open_shot(tmp_path)


def _write_parts(path: Path, parts: dict[str, dict]) -> None:
    base = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File([OpenEXR.Part(dict(base), ch, name) for name, ch in parts.items()]) as file:
        file.write(str(path))


def _flat(value: float, layer: str = "") -> dict:
    return _rgb(np.full((2, 3, 3), value, np.float32), layer)


@pytest.mark.parametrize(
    ("layers", "chosen"),
    [
        (["ViewLayer.Combined", "ViewLayer.Normal"], "ViewLayer.Combined"),
        (["ViewLayer.Combined", "Composite.Combined"], "Composite.Combined"),
        (["diffuse", "Beauty"], "Beauty"),
    ],
)
def test_the_final_picture_is_found_among_parts(tmp_path: Path, layers, chosen) -> None:
    # As Blender writes them, with the name of the part in the channel names too.
    parts = {name: _flat(float(name == chosen), f"{name}.") for name in layers}
    _write_parts(tmp_path / "a.exr", parts)
    shot = open_shot(tmp_path)
    assert shot.layer == chosen
    assert next(read_frames(shot))[0, 0, 0] == 65535


def test_a_layer_can_be_chosen(tmp_path: Path) -> None:
    parts = {f"ENV{n}.Combined": _flat(float(n == 3), f"ENV{n}.Combined.") for n in range(12)}
    _write_parts(tmp_path / "a.exr", parts)
    with pytest.raises(ValueError, match=r"--layer NAME: it has ENV0\.Combined, .*and 2 more$"):
        open_shot(tmp_path)
    frame = next(read_frames(open_shot(tmp_path, layer="ENV3.Combined")))
    assert frame[0, 0, 0] == 65535
    with pytest.raises(ValueError, match="no colour layer sky"):
        open_shot(tmp_path, layer="sky")


def test_a_folder_of_mixed_types_is_refused(tmp_path: Path) -> None:
    picture = np.zeros((2, 3, 3), np.uint8)
    _write_image(tmp_path / "a.1.jpg", picture)
    _write_image(tmp_path / "a.2.jpeg", picture)
    assert open_shot(tmp_path).width == 3
    with pytest.raises(ValueError, match="layer"):
        open_shot(tmp_path, layer="beauty")
    _write_exr(tmp_path / "a.1.exr", _flat(0.0))
    with pytest.raises(ValueError, match="mixes EXR and JPEG"):
        open_shot(tmp_path)
