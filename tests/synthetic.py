"""A shot made with PyTorch whose camera, world positions and motion are known exactly.

The camera travels and turns above a textured relief. Inside one disk of the ground the texture
slides along the surface, like water, while the relief itself stays still.

Camera axes: X right, Y down, Z forward. World axes: X right, Y away, Z up. Pixel centres at 0.5.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

RELIEF = 0.6
"""Largest height of the ground, in world units; the camera flies about 4 above it."""
AREA_CENTER = (0.3, 0.2)
AREA_RADIUS = 0.8
VELOCITY = (0.02, -0.01)
"""Travel of the texture inside the disk, in world units per frame along X and Y."""
OCTAVES = ((0.03, 0.2), (0.09, 0.3), (0.27, 0.3), (0.81, 0.2))
"""Cell size in world units and weight of each layer of noise."""


@dataclass
class SyntheticShot:
    """Frames of the shot and everything that is true about them."""

    images: Tensor
    """Frames x height x width x 3, RGB from 0 to 1."""
    focal: float
    """In pixels; the principal point is the image centre."""
    rotation: Tensor
    """Frames x 3 x 3, world to camera."""
    center: Tensor
    """Frames x 3, camera position in the world."""
    positions: Tensor
    """Frames x height x width x 3, world point seen at each pixel centre."""
    moving: Tensor
    """Frames x height x width, true where the texture moves."""
    motion: Tensor
    """Frames x height x width x 2, pixels per frame once the camera is removed."""


def project(shot: SyntheticShot, frame: int, points: Tensor) -> Tensor:
    """Pixel coordinates of world points seen by one camera of the shot."""
    local = (points - shot.center[frame]) @ shot.rotation[frame].T
    height, width = shot.images.shape[1:3]
    half = torch.tensor([width / 2, height / 2], dtype=local.dtype, device=local.device)
    return shot.focal * local[..., :2] / local[..., 2:] + half


def height_at(x: Tensor, y: Tensor) -> Tensor:
    """Height of the ground."""
    waves = torch.sin(2.1 * x) * torch.cos(1.7 * y) + 0.5 * torch.sin(3.3 * y + 1.1 * x)
    return RELIEF * waves / 1.5


def _in_area(points: Tensor) -> Tensor:
    center = torch.tensor(AREA_CENTER, dtype=points.dtype, device=points.device)
    return (points[..., :2] - center).norm(dim=-1) < AREA_RADIUS


def _noise(xy: Tensor, table: Tensor) -> Tensor:
    """Bilinear lookup of random colours that repeat every `len(table)` cells."""
    cell = xy.floor().long()
    part = xy - cell
    size = len(table)
    x0, y0 = (cell % size).unbind(-1)
    x1, y1 = ((cell + 1) % size).unbind(-1)
    wx, wy = part[..., :1], part[..., 1:]
    low = table[y0, x0] * (1 - wx) + table[y0, x1] * wx
    high = table[y1, x0] * (1 - wx) + table[y1, x1] * wx
    return low * (1 - wy) + high * wy


def _texture(points: Tensor, frame: int, tables: Tensor, slide: tuple[float, float]) -> Tensor:
    velocity = torch.tensor(slide, dtype=points.dtype, device=points.device)
    xy = points[..., :2] - velocity * frame * _in_area(points)[..., None]
    layers = zip(OCTAVES, tables, strict=True)
    return sum(weight * _noise(xy / cell, table) for (cell, weight), table in layers)


def camera_path(frames: int, device: str = "cpu") -> tuple[Tensor, Tensor]:
    """World to camera rotations and positions of the shot."""
    time = torch.linspace(-0.5, 0.5, frames, dtype=torch.float64, device=device)
    travel = torch.stack([2.4 * time, -4.0 + 0.8 * time, 4.0 + 0.3 * time], -1)
    target = torch.stack([0.6 * time, 0.0 * time, 0.0 * time], -1)
    forward = torch.nn.functional.normalize(target - travel, dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=device).expand_as(forward)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=-1)
    down = torch.linalg.cross(forward, right)
    return torch.stack([right, down, forward], 1), travel


def _cast(origin: Tensor, directions: Tensor) -> Tensor:
    """First point where each ray, going down, meets the ground."""
    top = (RELIEF - origin[2]) / directions[..., 2]
    bottom = (-RELIEF - origin[2]) / directions[..., 2]

    def above(distance: Tensor) -> Tensor:
        points = origin + directions * distance[..., None]
        return points[..., 2] > height_at(points[..., 0], points[..., 1])

    # March to the first step that is under the ground, then halve that step.
    step = (bottom - top) / 64
    near = top.clone()
    searching = torch.ones_like(near, dtype=torch.bool)
    for _ in range(64):
        searching &= above(near + step)
        near = torch.where(searching, near + step, near)
    for _ in range(30):
        step = step / 2
        near = torch.where(above(near + step), near + step, near)
    return origin + directions * near[..., None]


def make_shot(
    width: int = 320,
    height: int = 180,
    frames: int = 12,
    device: str = "cpu",
    seed: int = 0,
    still: bool = False,
) -> SyntheticShot:
    """Render the shot. Positions and motion are in 64 bit floats, images in 32 bit.

    With `still`, nothing moves but the camera.
    """
    slide = (0.0, 0.0) if still else VELOCITY
    focal = 1.1 * width
    rotation, center = camera_path(frames, device)
    random = torch.Generator().manual_seed(seed)
    tables = torch.rand(len(OCTAVES), 256, 256, 3, generator=random, dtype=torch.float64)
    tables = tables.to(device)
    kind = {"dtype": torch.float64, "device": device}
    shot = SyntheticShot(
        torch.empty(frames, height, width, 3, device=device),
        focal,
        rotation,
        center,
        torch.empty(frames, height, width, 3, **kind),
        torch.empty(frames, height, width, dtype=torch.bool, device=device),
        torch.empty(frames, height, width, 2, **kind),
    )
    y, x = torch.meshgrid(
        torch.arange(height, **kind) + 0.5, torch.arange(width, **kind) + 0.5, indexing="ij"
    )

    def see(frame: int, dx: float, dy: float) -> Tensor:
        local_x = (x + dx - width / 2) / focal
        local_y = (y + dy - height / 2) / focal
        rays = torch.stack([local_x, local_y, torch.ones_like(x)], -1)
        return _cast(center[frame], rays @ rotation[frame])

    for frame in range(frames):
        # Four samples per pixel for the colour, so that fine texture does not flicker.
        offsets = [(dx, dy) for dx in (-0.25, 0.25) for dy in (-0.25, 0.25)]
        colors = [_texture(see(frame, dx, dy), frame, tables, slide) for dx, dy in offsets]
        shot.images[frame] = torch.stack(colors).mean(0)
        points = see(frame, 0, 0)
        moving = _in_area(points) & (not still)
        after = points.clone()
        after[..., 0] += slide[0] * moving
        after[..., 1] += slide[1] * moving
        # Added as a difference, so that still pixels stay exactly still.
        rise = height_at(after[..., 0], after[..., 1]) - height_at(points[..., 0], points[..., 1])
        after[..., 2] += rise
        shot.positions[frame] = points
        shot.moving[frame] = moving
        shot.motion[frame] = project(shot, frame, after) - project(shot, frame, points)
    return shot
