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
import OpenEXR

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr"}
FOLDER_FPS = 24.0
"""Rate of an image folder when none is given: folders do not store one."""
FINAL_NAMES = {"rgba", "beauty", "combined", "composite"}
"""Names programs give to the layer of the final picture in an EXR file."""
NAMED_LAYERS = 10
"""How many layers an error message lists."""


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
    layer: str | None = None
    """Layer of the EXR pictures the colours are read from, "" for the unnamed one."""

    @property
    def images(self) -> list[Path]:
        """Image files of a folder shot, in name order with numbers compared as numbers."""
        found = [p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        return sorted(found, key=_natural_key)


def open_shot(path: Path, fps: float | None = None, layer: str | None = None) -> Shot:
    """Read the size and the rate of a shot.

    Args:
        path: Video file, or folder of PNG, JPEG, TIFF or EXR images.
        fps: Frames per second to use instead of the rate of the file.
        layer: Layer of the EXR pictures to read, instead of the one that is found.

    Returns:
        The description of the shot; no frame is kept in memory.

    Raises:
        FileNotFoundError: Nothing exists at `path`.
        ValueError: The rate is not positive, or there is no picture that can be read.
    """
    if fps is not None and fps <= 0:
        raise ValueError(f"the frame rate must be positive, not {fps}")
    if layer is not None and not path.is_dir():
        raise ValueError("a layer can only be chosen in a folder of EXR pictures")
    if path.is_dir():
        images = Shot(path, 0, 0, 0, None).images
        if not images:
            raise ValueError(f"no PNG, JPEG, TIFF or EXR image in {path}")
        alike = {".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}
        types = {alike.get(p.suffix.lower(), p.suffix[1:].upper()) for p in images}
        if len(types) > 1:
            found = " and ".join(sorted(types))
            raise ValueError(f"{path} mixes {found} pictures: keep one type in the folder")
        if types == {"EXR"}:
            linear, layer = _read_exr(images[0], layer)
            height, width = linear.shape[:2]
        elif layer is not None:
            raise ValueError("a layer can only be chosen in a folder of EXR pictures")
        else:
            height, width = _read_image(images[0]).shape[:2]
        return Shot(path, width, height, fps or FOLDER_FPS, None, layer)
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
        Height x width x 3 array of 16 bit RGB, in the display encoding of the file. EXR pictures
        are taken as linear and given the sRGB curve; values over 1 are clipped.

    Raises:
        ValueError: An image cannot be read or has another size, or the video is cut short.
        RuntimeError: FFmpeg failed while decoding.
    """
    if shot.path.is_dir():
        for path in shot.images:
            image = _read_image(path, shot.layer)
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


def _read_image(path: Path, layer: str | None = None) -> np.ndarray:
    if path.suffix.lower() == ".exr":
        return _display(_read_exr(path, layer)[0])
    # cv2.imread fails on non-ASCII paths on Windows, so the bytes are read by NumPy.
    data = np.fromfile(path, np.uint8)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"cannot read {path} as an 8 or 16 bit image")
    image = image[..., ::-1]
    return image.astype(np.uint16) * 257 if image.dtype == np.uint8 else image.copy()


def _read_exr(path: Path, wanted: str | None) -> tuple[np.ndarray, str]:
    """The RGB of one layer of an EXR picture, in its display window, and the name of the layer."""
    try:
        with OpenEXR.File(str(path), separate_channels=True) as file:
            # Copied: the library empties them when the file closes.
            parts = [(dict(part.header), dict(part.channels)) for part in file.parts]
            # Every layer that holds R, G and B, the unnamed one as "".
            layers = {}
            for header, channels in parts:
                part = str(header.get("name", "")) if len(parts) > 1 else ""
                for name in channels:
                    layer, _, last = name.rpartition(".")
                    colours = [f"{layer}.{c}" if layer else c for c in "RGB"]
                    if last == "R" and all(c in channels for c in colours):
                        # Blender puts the name of the part in the names of its channels too.
                        repeated = layer == part or layer.startswith(f"{part}.")
                        names_of = (layer,) if repeated else (part, layer)
                        key = ".".join(one for one in names_of if one)
                        layers[key] = (header, [channels[c].pixels for c in colours])
            ours = any("splatpassScale" in header for header, _ in parts)
            names = [name for _, channels in parts for name in channels]
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"cannot read {path} as an EXR picture: {error}") from error
    if ours:
        raise ValueError(f"{path} holds passes written by SplatPass, not a picture of a shot")
    name = _choose_layer(path, list(layers), names, wanted)
    header, colours = layers[name]
    pixels = np.stack(colours, axis=-1).astype(np.float32)
    (left, top), (right, bottom) = (np.asarray(c, int) for c in header["displayWindow"])
    picture = np.zeros((bottom - top + 1, right - left + 1, 3), np.float32)
    # The data window may be smaller or larger than the picture, anywhere around it.
    x, y = np.asarray(header["dataWindow"][0], int) - (left, top)
    height, width = pixels.shape[:2]
    inside = (slice(max(y, 0), max(y + height, 0)), slice(max(x, 0), max(x + width, 0)))
    target = picture[inside]
    target[:] = pixels[max(-y, 0) :, max(-x, 0) :][: target.shape[0], : target.shape[1]]
    return picture, name


def _choose_layer(path: Path, layers: list[str], channels: list[str], wanted: str | None) -> str:
    """The layer to read: the wanted one, else the only one that can be the final picture."""
    found = sorted(layers) or channels
    listed = ", ".join(one or "(unnamed)" for one in found[:NAMED_LAYERS])
    if len(found) > NAMED_LAYERS:
        listed += f", and {len(found) - NAMED_LAYERS} more"
    if wanted is not None:
        if wanted in layers:
            return wanted
        raise ValueError(f"{path} has no colour layer {wanted}: it has {listed}")
    if "" in layers:
        return ""
    if len(layers) == 1:
        return layers[0]
    final = [one for one in layers if FINAL_NAMES & set(one.lower().split("."))]
    if len(final) > 1:
        final = [one for one in final if one.lower() == "composite.combined"] or final
    if len(final) == 1:
        return final[0]
    raise ValueError(
        f"cannot tell which colours to take from {path}, choose with --layer NAME: it has {listed}"
    )


def _display(linear: np.ndarray) -> np.ndarray:
    """Linear light as the 16 bit sRGB picture the solve and the training expect."""
    value = np.clip(np.nan_to_num(linear, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    curved = np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)
    return np.round(curved * 65535).astype(np.uint16)
