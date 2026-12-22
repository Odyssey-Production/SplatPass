"""Tracks of points of the synthetic ground, made without rendering any picture."""

import torch
from torch import Tensor

from splatpass.scene import Cameras, Tracks
from synthetic import height_at

WIDTH, HEIGHT, FOCAL = 1920, 1080, 2100.0


def ground_points(count: int, seed: int = 0) -> Tensor:
    """Random points of the ground."""
    random = torch.Generator().manual_seed(seed)
    x, y = (torch.rand(2, count, dtype=torch.float64, generator=random) * 6 - 3).unbind()
    return torch.stack([x, y, height_at(x, y)], -1)


def see(
    rotation: Tensor, center: Tensor, points: Tensor, noise: float = 0.0, wrong: float = 0.0
) -> tuple[Tracks, Tensor]:
    """What the cameras see of the points.

    Args:
        rotation: World to camera, frames x 3 x 3.
        center: Camera positions, frames x 3.
        points: World points.
        noise: Standard deviation of the position of a sighting, in pixels.
        wrong: Share of sightings moved to a random pixel, as a wrong match would.

    Returns:
        Tracks of the points seen at least twice, and these points.
    """
    cameras = Cameras(WIDTH, HEIGHT, FOCAL, rotation, center)
    size = torch.tensor([WIDTH, HEIGHT], dtype=torch.float64)
    pixels, seen = [], []
    for frame in range(len(cameras)):
        pixel, depth = cameras.project(frame, points)
        pixels.append(pixel)
        seen.append((depth > 0) & ((pixel > 0) & (pixel < size)).all(-1))
    pixels, seen = torch.stack(pixels), torch.stack(seen)
    kept = seen.sum(0) >= 2
    frame, point = (seen & kept).nonzero(as_tuple=True)
    xy = pixels[frame, point]
    random = torch.Generator().manual_seed(1)
    xy = xy + noise * torch.randn(xy.shape, dtype=torch.float64, generator=random)
    bad = torch.rand(len(xy), generator=random) < wrong
    xy[bad] = torch.rand(int(bad.sum()), 2, dtype=torch.float64, generator=random) * size
    number = kept.cumsum(0) - 1
    return Tracks(frame, number[point], xy), points[kept]
