"""Write the passes of every frame as one 32-bit EXR, and the camera as USD.

The passes come from the splats alone: depth and normal are drawn, the world position is the point
at that depth, and ST is that point seen by the reference camera. One scale and one shift are
applied to the whole shot so that the scene spans about 0 to 1; both are written in every header.
Where a pixel is only partly covered, the values are those of the surface, not multiplied by the
opacity.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenEXR
import torch
from torch import Tensor
from torch.nn.functional import grid_sample, normalize

from splatpass.media import Shot
from splatpass.popsift import cache_folder
from splatpass.render import FAR, NEAR, draw, facing_axes
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat

log = logging.getLogger(__name__)

VIDEO_FIRST_FRAME = 1001
APERTURE = 36.0
"""Width of the film of the USD camera; only its ratio to the focal length matters."""
HIDDEN = 0.02
"""A point this share deeper than what the reference frame sees there is hidden in it."""
PERCENTILES = (1, 99)
"""The scale comes from these percentiles of the world positions, so that strays do not count."""


@dataclass(frozen=True)
class Scale:
    """Written units are `(world - origin) * factor`; depths are only multiplied."""

    factor: float
    origin: tuple[float, float, float]


def frame_numbers(shot: Shot, count: int, first: int | None = None) -> list[int]:
    """Number of every frame, for the file names and the camera.

    Args:
        shot: A folder of pictures keeps the numbers of its files, if each has one of its own.
        count: Number of frames.
        first: Number of the first frame, instead of the one of its file or of 1001.
    """
    numbers = list(range(VIDEO_FIRST_FRAME, VIDEO_FIRST_FRAME + count))
    if shot.path.is_dir():
        found = [re.search(r"(\d+)\D*$", path.stem) for path in shot.images]
        own = [int(match[1]) for match in found if match]
        if len(set(own)) == count == len(found):
            numbers = own
    if first is None:
        return numbers
    return [number - numbers[0] + first for number in numbers]


@torch.no_grad()
def export(
    cameras: Cameras,
    splats: Splats,
    folder: Path,
    name: str,
    numbers: Sequence[int],
    reference: int | None = None,
) -> Scale:
    """Write `<name>.<number>.exr` for every camera.

    Args:
        cameras: One camera per frame.
        splats: The trained and settled splats.
        folder: Where to write; created if needed.
        name: Name of the shot, first part of the file and channel names.
        numbers: Number of every frame, from `frame_numbers`.
        reference: Index of the frame that ST points into; the middle one by default.

    Returns:
        The scale applied to positions and depths, for the camera file.

    Raises:
        ValueError: The numbers or the reference do not fit the shot, or nothing is covered.
    """
    count = len(cameras)
    reference = count // 2 if reference is None else reference
    if len(numbers) != count or not 0 <= reference < count:
        raise ValueError(f"{len(numbers)} frame numbers, reference {reference}: {count} frames")
    compile_gsplat(cache_folder())
    device = splats.means.device
    cameras = Cameras(
        cameras.width,
        cameras.height,
        cameras.focal,
        cameras.rotation.to(device, torch.float32),
        cameras.center.to(device, torch.float32),
    )
    scale = _scale(cameras, splats)
    origin = torch.tensor(scale.origin, device=device)
    seen = draw(splats, cameras, reference)[1:3]
    header = {
        "compression": OpenEXR.ZIP_COMPRESSION,
        "type": OpenEXR.scanlineimage,
        "splatpassScale": scale.factor,
        "splatpassOrigin": np.array(scale.origin, np.float32),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for frame, number in enumerate(numbers):
        _, depth, alpha, _ = draw(splats, cameras, frame)
        axes = facing_axes(splats, cameras.center[frame])
        covered = (alpha > 0)[..., None]
        normal = normalize(draw(splats, cameras, frame, axes)[0], dim=-1) * covered
        world = _world(cameras, frame, depth)
        st, mask = _st(cameras, reference, world, alpha, *seen, same=frame == reference)
        passes = {
            "WorldP": ("XYZ", (world - origin) * scale.factor * covered),
            "Depth": ("Z", (depth * scale.factor)[..., None] * covered),
            "Normal": ("xyz", normal),
            "ST": (("S", "T"), st),
            "ST.": (("mask",), mask[..., None]),
            "Opacity": ("A", alpha[..., None]),
        }
        channels = {
            f"{name}.{title.rstrip('.')}.{channel}": values[..., i].float().cpu().numpy().copy()
            for title, (letters, values) in passes.items()
            for i, channel in enumerate(letters)
        }
        path = folder / f"{name}.{number:04d}.exr"
        part = path.with_suffix(".part")
        with OpenEXR.File(header, channels) as file:
            file.write(str(part))
        part.replace(path)
        log.info("export: %d/%d", frame + 1, count)
    return scale


def write_camera(
    path: Path,
    cameras: Cameras,
    numbers: Sequence[int],
    fps: float,
    scale: Scale,
) -> None:
    """Write the animated camera of the shot, in the axes and units of `WorldP`.

    Args:
        path: The `.usda` file.
        cameras: One camera per frame.
        numbers: Number of every frame, the time codes.
        fps: Frames per second of the shot.
        scale: As returned by `export`.
    """
    if len(numbers) != len(cameras):
        raise ValueError(f"{len(numbers)} frame numbers for {len(cameras)} cameras")
    rotation = cameras.rotation.double().cpu()
    center = (cameras.center.double().cpu() - rotation.new_tensor(scale.origin)) * scale.factor
    samples = []
    for number, (right, down, forward), place in zip(numbers, rotation, center, strict=True):
        # A USD camera has Y up and looks along -Z. Its matrix is one row per axis, then position.
        rows = [[*right.tolist(), 0.0], [*(-down).tolist(), 0.0], [*(-forward).tolist(), 0.0]]
        rows.append([*place.tolist(), 1.0])
        matrix = ", ".join(f"({', '.join(map(repr, row))})" for row in rows)
        samples.append(f"            {number}: ({matrix}),")
    focal = float(cameras.focal) * APERTURE / cameras.width
    lines = [
        "#usda 1.0",
        "(",
        "    customLayerData = {",
        f"        double splatpassScale = {scale.factor!r}",
        f"        double3 splatpassOrigin = ({', '.join(map(repr, scale.origin))})",
        "    }",
        '    defaultPrim = "Camera"',
        f"    startTimeCode = {min(numbers)}",
        f"    endTimeCode = {max(numbers)}",
        f"    framesPerSecond = {fps!r}",
        f"    timeCodesPerSecond = {fps!r}",
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Camera "Camera"',
        "{",
        f"    float2 clippingRange = ({NEAR * scale.factor!r}, {FAR * scale.factor!r})",
        f"    float focalLength = {focal!r}",
        f"    float horizontalAperture = {APERTURE!r}",
        f"    float verticalAperture = {APERTURE * cameras.height / cameras.width!r}",
        '    token projection = "perspective"',
        "    matrix4d xformOp:transform.timeSamples = {",
        *samples,
        "    }",
        '    uniform token[] xformOpOrder = ["xformOp:transform"]',
        "}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    part.replace(path)


def _centres(cameras: Cameras, like: Tensor) -> tuple[Tensor, ...]:
    """Height x width each: y and x of every pixel centre."""
    y = torch.arange(cameras.height, device=like.device, dtype=like.dtype) + 0.5
    x = torch.arange(cameras.width, device=like.device, dtype=like.dtype) + 0.5
    return torch.meshgrid(y, x, indexing="ij")


def _world(cameras: Cameras, frame: int, depth: Tensor) -> Tensor:
    """Height x width x 3, the point seen at each pixel centre."""
    y, x = _centres(cameras, depth)
    x = (x - cameras.width / 2) / cameras.focal
    y = (y - cameras.height / 2) / cameras.focal
    rays = torch.stack([x, y, torch.ones_like(x)], -1)
    return cameras.center[frame] + (rays * depth[..., None]) @ cameras.rotation[frame]


def _scale(cameras: Cameras, splats: Splats) -> Scale:
    # A regular grid of pixels, not a random draw: the same shot gives the same scale.
    step = max(1, round((cameras.width * cameras.height / 20_000) ** 0.5))
    points = []
    for frame in range(len(cameras)):
        _, depth, alpha, _ = draw(splats, cameras, frame)
        world = _world(cameras, frame, depth)
        points.append(world[::step, ::step][alpha[::step, ::step] > 0.5].cpu().numpy())
    every = np.concatenate(points)
    if not len(every):
        raise ValueError("the splats cover no pixel of the shot")
    low, high = np.percentile(every, PERCENTILES, axis=0)
    x, y, z = low.tolist()
    return Scale(float(1 / max((high - low).max(), 1e-9)), (x, y, z))


def _st(
    cameras: Cameras,
    reference: int,
    world: Tensor,
    alpha: Tensor,
    seen_depth: Tensor,
    seen_alpha: Tensor,
    same: bool,
) -> tuple[Tensor, Tensor]:
    """Where each point is in the reference frame, and 1 where that frame sees it."""
    size = world.new_tensor([cameras.width, cameras.height])
    if same:
        y, x = _centres(cameras, world)
        st = torch.stack([x / size[0], 1 - y / size[1]], -1)
        return st, (alpha > 0).to(world)
    pixel, depth = cameras.project(reference, world)
    part = pixel / size
    covered = (seen_alpha > 0).to(world)
    both = torch.stack([seen_depth * covered, covered])
    # Bilinear, over the covered pixels only.
    total, weight = grid_sample(
        both[None], (2 * part - 1)[None], padding_mode="border", align_corners=False
    )[0]
    inside = ((part >= 0) & (part <= 1)).all(-1)
    mask = (alpha > 0) & inside & (depth > 0) & (weight > 0)
    mask &= depth * weight <= total * (1 + HIDDEN)
    st = torch.stack([part[..., 0], 1 - part[..., 1]], -1) * (alpha > 0)[..., None]
    return st, mask.to(world)
