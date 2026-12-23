"""Draw the splats as one of the cameras sees them."""

import functools

import torch
from gsplat import rasterization
from torch import Tensor

from splatpass.popsift import cache_folder
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat

NEAR, FAR = 0.1, 1e4
"""Range of depths that are drawn, in world units; the scene is about 30 away."""


@functools.cache
def _prepare() -> None:
    """Compile and load the GPU kernels, once in a process."""
    compile_gsplat(cache_folder())


def draw(
    splats: Splats, cameras: Cameras, frame: int, values: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, dict]:
    """Render one frame. The first call of a process prepares the GPU kernels of gsplat.

    Args:
        splats: What to draw.
        cameras: The cameras of the shot, on the device of the splats.
        frame: Which camera.
        values: N x C values to blend instead of the colours.

    Returns:
        Blended values (height x width x C), depth along the optical axis, divided by the
        opacity (height x width), opacity (height x width), and the details that the training
        of gsplat needs.
    """
    _prepare()
    rotation = cameras.rotation[frame].to(splats.means)
    view = torch.eye(4).to(splats.means)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ cameras.center[frame].to(splats.means)
    focal = float(cameras.focal)
    lens = [[focal, 0.0, cameras.width / 2], [0.0, focal, cameras.height / 2], [0.0, 0.0, 1.0]]
    image, alpha, details = rasterization(
        means=splats.means,
        quats=splats.quats,
        scales=splats.scales,
        opacities=splats.opacities,
        colors=splats.colors if values is None else values,
        viewmats=view[None],
        Ks=torch.tensor(lens).to(splats.means)[None],
        width=cameras.width,
        height=cameras.height,
        near_plane=NEAR,
        far_plane=FAR,
        render_mode="RGB+ED",
        packed=True,
    )
    return image[0, ..., :-1], image[0, ..., -1], alpha[0, ..., 0], details


def rotation_matrices(quats: Tensor) -> Tensor:
    """N x 3 x 3 rotations of quaternions given as w, x, y, z, of any length."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


def facing_axes(splats: Splats, center: Tensor) -> Tensor:
    """Shortest axis of every splat, a unit vector in the world, turned towards `center`.

    A flat splat lies on a surface, so this is the normal of the surface it draws.
    """
    shortest = splats.scales.argmin(dim=1)
    rows = torch.arange(len(splats), device=splats.means.device)
    axes = rotation_matrices(splats.quats)[rows, :, shortest]
    away = ((splats.means - center.to(splats.means)) * axes).sum(-1, keepdim=True) > 0
    return torch.where(away, -axes, axes)
