"""Types that the steps hand to each other: cameras, tracks and splats."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Cameras:
    """One lens and one pose per frame. Camera axes: X right, Y down, Z forward."""

    width: int
    height: int
    focal: float
    """In pixels; the principal point is the image centre."""
    rotation: Tensor
    """Frames x 3 x 3, world to camera."""
    center: Tensor
    """Frames x 3, camera position in the world."""

    def __len__(self) -> int:
        return len(self.center)

    def project(self, frame: int, points: Tensor) -> tuple[Tensor, Tensor]:
        """Pixel coordinates and depth of world points seen by one camera."""
        local = (points - self.center[frame]) @ self.rotation[frame].T
        half = torch.tensor([self.width / 2, self.height / 2]).to(local)
        depth = local[..., 2]
        return self.focal * local[..., :2] / depth[..., None].clamp_min(1e-6) + half, depth


@dataclass
class Tracks:
    """Points followed through the shot, one row per sighting.

    A point is seen at most once in a frame.
    """

    frame: Tensor
    point: Tensor
    """Numbered from 0, without holes."""
    xy: Tensor
    """Rows x 2, in pixels; pixel centres are at 0.5."""

    def select(self, rows: Tensor, points: Tensor) -> "Tracks":
        """Keep some rows, and renumber the points for a mask of the kept points."""
        number = points.cumsum(0) - 1
        return Tracks(self.frame[rows], number[self.point[rows]], self.xy[rows])


@dataclass
class Splats:
    """Gaussian splats of the whole shot, as they are drawn."""

    means: Tensor
    """N x 3, centres in the world."""
    quats: Tensor
    """N x 4, unit rotations of the axes, as w, x, y, z."""
    scales: Tensor
    """N x 3, size along each axis, in world units."""
    opacities: Tensor
    """N, from 0 to 1."""
    colors: Tensor
    """N x 3, RGB from 0 to 1, the same from every side."""

    def __len__(self) -> int:
        return len(self.means)
