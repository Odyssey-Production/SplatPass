"""Read a shot, either a video file or a folder of images, as RGB frames."""

import json
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
FOLDER_FPS = 24.0
"""Rate of an image folder when none is given: folders do not store one."""


@dataclass(frozen=True)
class Shot:
    """One continuous shot on disk."""

    path: Path
    width: int
    """In pixels, after the rotation stored in the file."""
    height: int
    fps: float
    matrix: str | None
    """YUV matrix to force in FFmpeg, or None when the file states it or holds RGB."""

    @property
    def images(self) -> list[Path]:
        """Image files of a folder shot, in name order with numbers compared as numbers."""
        found = [p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        return sorted(found, key=_natural_key)


def open_shot(path: Path, fps: float | None = None) -> Shot:
    """Read the size and the rate of a shot.

    Args:
        path: Video file, or folder of PNG, JPEG or TIFF images.
        fps: Frames per second to use instead of the rate of the file.

    Returns:
        The description of the shot; no frame is kept in memory.

    Raises:
        FileNotFoundError: Nothing exists at `path`.
        ValueError: The rate is not positive, or there is no picture that can be read.
    """
    if fps is not None and fps <= 0:
        raise ValueError(f"the frame rate must be positive, not {fps}")
    if path.is_dir():
        images = Shot(path, 0, 0, 0, None).images
        if not images:
            raise ValueError(f"no PNG, JPEG or TIFF image in {path}")
        height, width = _read_image(images[0]).shape[:2]
        return Shot(path, width, height, fps or FOLDER_FPS, None)
    if not path.is_file():
        raise FileNotFoundError(path)
    entries = "stream=width,height,avg_frame_rate,color_space,pix_fmt:stream_side_data=rotation"
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries]
    result = subprocess.run([*command, "-of", "json", str(path)], capture_output=True)
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"FFmpeg cannot read {path}: {reason}")
    streams = json.loads(result.stdout).get("streams")
    if not streams:
        raise ValueError(f"no video stream in {path}")
    return _shot_from_stream(path, streams[0], fps)


def read_frames(shot: Shot) -> Iterator[np.ndarray]:
    """Read the frames of a shot, one at a time.

    Args:
        shot: A shot from `open_shot`.

    Yields:
        Height x width x 3 array of 16 bit RGB, in the display encoding of the file.

    Raises:
        ValueError: An image cannot be read or has another size, or the video is cut short.
        RuntimeError: FFmpeg failed while decoding.
    """
    if shot.path.is_dir():
        for path in shot.images:
            image = _read_image(path)
            if image.shape != (shot.height, shot.width, 3):
                raise ValueError(f"{path} does not have the size of the first image")
            yield image
        return
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(shot.path), "-map", "0:v:0"]
    if shot.matrix:
        # The format filter makes this scaler do the YUV to RGB conversion, with this matrix.
        command += ["-vf", f"scale=in_color_matrix={shot.matrix},format=rgb48le"]
    command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
    size = shot.width * shot.height * 6
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        while len(data := process.stdout.read(size)) == size:
            yield np.frombuffer(data, "<u2").reshape(shot.height, shot.width, 3)
    if process.returncode:
        raise RuntimeError(f"FFmpeg stopped with code {process.returncode} on {shot.path}")
    if data:
        raise ValueError(f"{shot.path} ends in the middle of a frame")


def _shot_from_stream(path: Path, stream: dict[str, Any], fps: float | None) -> Shot:
    width, height = stream["width"], stream["height"]
    turn = sum(int(side.get("rotation", 0)) for side in stream.get("side_data_list", []))
    if turn % 180:  # FFmpeg applies the rotation of the file when it decodes.
        width, height = height, width
    matrix = None
    is_rgb = stream["pix_fmt"].startswith(("rgb", "bgr", "gbr", "gray"))
    if not is_rgb and stream.get("color_space", "unknown") == "unknown":
        # FFmpeg would assume BT.601. Wider than SD or taller than PAL is HD, also when cropped.
        matrix = "bt709" if max(width, height) >= 1280 or min(width, height) > 576 else "bt601"
    if fps is None:
        rate = stream["avg_frame_rate"]
        fps = float(Fraction(rate)) if rate != "0/0" else FOLDER_FPS
    return Shot(path, width, height, fps, matrix)


def _natural_key(path: Path) -> list[tuple[int, str]]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [(int(part), part) if part.isdigit() else (-1, part) for part in parts]


def _read_image(path: Path) -> np.ndarray:
    # cv2.imread fails on non-ASCII paths on Windows, so the bytes are read by NumPy.
    data = np.fromfile(path, np.uint8)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"cannot read {path} as an 8 or 16 bit image")
    image = image[..., ::-1]
    return image.astype(np.uint16) * 257 if image.dtype == np.uint8 else image.copy()
