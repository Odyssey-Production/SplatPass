"""Train Gaussian splats on the frames of the shot, with the solved cameras.

Where the shot cannot tell the depth, the training can be held to the one of `splatpass.guide`.

Two constraints keep the splats usable for the passes, not only for the picture: no splat is a
needle, and after a while they are flattened and turned along the surface that they draw.
"""

import logging
import math
from collections.abc import Iterable

import numpy as np
import torch
from gsplat import MCMCStrategy
from torch import Tensor
from torch.nn.functional import conv2d, interpolate, normalize

from splatpass.guide import SURE_SKY
from splatpass.popsift import cache_folder
from splatpass.render import draw, facing_axes
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat

log = logging.getLogger(__name__)

STEPS = 10_000
SPLATS_PER_PIXEL = 0.4
"""About 800 000 splats for a 1080p picture."""
MAX_SPLATS = 2_000_000
MAX_AXIS_RATIO = 3.0
"""Longest axis of a splat over its middle one."""
SURFACE_WEIGHT = 0.05
"""How strongly splats follow the surface, from `SURFACE_START` of the training on."""
SURFACE_START = 0.3
DEPTH_WEIGHT = 0.1
"""How strongly splats follow the depth of the model, where it has its full weight."""
SLOPE_WEIGHT = 0.5
SLOPE_GAPS = (4, 16)
"""How far apart, in pixels at 1080p, two depths are compared to give a slope."""
SLOPE_LIMIT = 0.1
"""A step in depth larger than this, as a log ratio, is an edge: it does not pull harder."""


def train(
    frames: Iterable[np.ndarray],
    cameras: Cameras,
    points: Tensor,
    steps: int = STEPS,
    guide: tuple[Tensor, ...] | None = None,
) -> Splats:
    """Make the splats of a shot.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, one per camera, in order.
        cameras: From the solve, on the GPU.
        points: N x 3 points of the solve, where the first splats are put.
        steps: Training steps, one picture each.
        guide: Depth and weight of every frame, from `splatpass.guide`, and the sky of the model if
            there is one, at any size.

    Returns:
        The trained splats, on the device of the points.

    Raises:
        ValueError: There is not one frame per camera.
        RuntimeError: gsplat cannot be compiled, or the training diverged.
    """
    images = torch.from_numpy(np.stack([(frame >> 8).astype(np.uint8) for frame in frames]))
    if images.shape[:3] != (len(cameras), cameras.height, cameras.width):
        raise ValueError(f"{len(images)} frames for {len(cameras)} cameras, or another size")
    compile_gsplat(cache_folder())
    torch.manual_seed(0)
    cap = min(MAX_SPLATS, int(SPLATS_PER_PIXEL * cameras.width * cameras.height))
    params = _initial_splats(images, cameras, points, cap // 20)
    centers = cameras.center.to(points)
    # A camera that stays in place has no extent: the unit of the world is used.
    extent = float((centers - centers.mean(0)).norm(dim=1).max()) or 1.0
    rates = dict(means=1.6e-4 * extent, scales=5e-3, quats=1e-3, opacities=3e-2, colors=5e-3)
    optimizers = {
        name: torch.optim.Adam([params[name]], lr=rate, eps=1e-15) for name, rate in rates.items()
    }
    decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1 / steps))
    strategy = MCMCStrategy(
        cap_max=cap,
        refine_start_iter=min(300, steps // 20),
        refine_stop_iter=int(0.7 * steps),
        refine_every=100,
        min_opacity=0.01,
    )
    state = strategy.initialize_state()
    rays = _rays(cameras).to(points)
    order: list[int] = []
    for step in range(steps):
        if not order:
            order = torch.randperm(len(cameras)).tolist()
        frame = order.pop()
        splats = _activated(params)
        target = images[frame].to(points.device).float() / 255
        surface = step > SURFACE_START * steps
        values = splats.colors
        if surface:
            axes = facing_axes(splats, cameras.center[frame])
            values = torch.cat([values, axes @ cameras.rotation[frame].to(axes).T], 1)
        image, depth, alpha, details = draw(splats, cameras, frame, values)
        color = image[..., :3]
        loss = 0.8 * (color - target).abs().mean() + 0.2 * (1 - _ssim(color, target))
        loss = loss + 0.01 * splats.opacities.mean() + 0.01 * splats.scales.mean()
        if surface:
            flatness = 10 * splats.scales.amin(dim=1).mean()
            aligned = _surface_loss(image[..., 3:], rays * depth[..., None], alpha)
            loss = loss + SURFACE_WEIGHT * (aligned + flatness)
        if guide is not None:
            loss = loss + _depth_loss(depth, alpha, *(part[frame] for part in guide))
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        decay.step()
        rate = decay.get_last_lr()[0]
        strategy.step_post_backward(params, optimizers, state, step, details, lr=rate)
        _limit_needles(params["scales"])
        if step % 1000 == 0 or step == steps - 1:
            if not torch.isfinite(loss):
                raise RuntimeError(f"the training of the splats diverged at step {step}")
            log.info(
                "splats: step %d of %d, loss %.4f, %d splats", step, steps, loss.item(), len(splats)
            )
    # The centres are the optimised tensor itself: they must not leave with their gradient.
    params.requires_grad_(False)
    return _activated(params)


def _activated(params: torch.nn.ParameterDict) -> Splats:
    """The splats as they are drawn, from the values that are optimised."""
    return Splats(
        params["means"],
        normalize(params["quats"], dim=-1),
        params["scales"].exp(),
        params["opacities"].sigmoid(),
        params["colors"].sigmoid(),
    )


def _spacing(points: Tensor) -> Tensor:
    """Mean distance from every point to its three nearest neighbours."""
    nearest = [
        torch.cdist(part, points).topk(4, largest=False).values for part in points.split(1000)
    ]
    return torch.cat(nearest)[:, 1:].mean(dim=1).clamp(1e-3, 1.0)


def _initial_splats(
    images: Tensor, cameras: Cameras, points: Tensor, least: int
) -> torch.nn.ParameterDict:
    """Round splats on the points of the solve, coloured by a frame that sees them."""
    means = points.float()
    if len(means) < least:
        # The splats can only grow by a few percent at a time: start around the points.
        extra = torch.randint(len(means), (least - len(means),), device=means.device)
        jitter = torch.randn(len(extra), 3).to(means) * _spacing(means)[extra, None]
        means = torch.cat([means, means[extra] + jitter])
    size = _spacing(means)
    colors = torch.full_like(means, 0.5)
    left = torch.ones(len(means), dtype=torch.bool, device=means.device)
    for frame in sorted(range(len(cameras)), key=lambda f: abs(f - len(cameras) // 2)):
        pixel, depth = cameras.project(frame, means.to(cameras.center))
        column, row = pixel.floor().long().unbind(1)
        seen = left & (depth > 0) & (column >= 0) & (column < cameras.width)
        seen &= (row >= 0) & (row < cameras.height)
        picked = images[frame][row[seen].cpu(), column[seen].cpu()]
        colors[seen] = picked.to(colors) / 255
        left &= ~seen
    values = dict(
        means=means,
        scales=size.log()[:, None].repeat(1, 3),
        quats=torch.rand(len(means), 4).to(means),
        opacities=torch.zeros(len(means)).to(means),
        colors=torch.logit(colors.clamp(0.02, 0.98)),
    )
    return torch.nn.ParameterDict(values)


def _limit_needles(log_scales: Tensor) -> None:
    with torch.no_grad():
        middle = log_scales.median(dim=1, keepdim=True).values
        log_scales.copy_(torch.minimum(log_scales, middle + math.log(MAX_AXIS_RATIO)))


def _rays(cameras: Cameras) -> Tensor:
    """Height x width x 3, ray of every pixel centre in camera axes, one unit deep."""
    y, x = torch.meshgrid(
        torch.arange(cameras.height) + 0.5, torch.arange(cameras.width) + 0.5, indexing="ij"
    )
    local = torch.stack([x - cameras.width / 2, y - cameras.height / 2], -1)
    return torch.cat([local / float(cameras.focal), torch.ones_like(x)[..., None]], -1)


def _surface_loss(normals: Tensor, points: Tensor, alpha: Tensor) -> Tensor:
    """How far the blended axes are from the normal of the drawn surface, in camera axes."""
    across = points[1:-1, 2:] - points[1:-1, :-2]
    down = points[2:, 1:-1] - points[:-2, 1:-1]
    drawn = normalize(torch.linalg.cross(down, across), dim=-1)
    weight = alpha[1:-1, 1:-1].detach()
    return ((weight - (normals[1:-1, 1:-1] * drawn).sum(-1)) * (weight > 0.5)).mean()


def _depth_loss(
    depth: Tensor, alpha: Tensor, target: Tensor, weight: Tensor, sky: Tensor | None = None
) -> Tensor:
    """How far the drawn depth is from the guide, in value and in slope, where something is drawn.

    Both are read on the log of their ratio, so that near and far count alike.
    """
    size = depth.shape
    target, weight = (
        interpolate(x[None, None].to(depth), size, mode="bilinear")[0, 0] for x in (target, weight)
    )
    left = (depth.clamp_min(1e-6) / target).log()
    error = left.abs()
    loss = DEPTH_WEIGHT * (weight * error * (alpha > 0.5)).mean()
    # The slope of the depth too: it holds the shape of small things, which a ratio barely sees.
    weight = weight * (alpha > 0.5)
    if sky is not None:
        # A flat sky has no slope to teach, and its distance slides when asked to keep one.
        sky = interpolate(sky[None, None].to(depth), size, mode="bilinear")[0, 0]
        weight = weight * (sky < SURE_SKY)
    for at_1080p in SLOPE_GAPS:
        gap = max(1, round(at_1080p * min(size) / 1080))
        across = (left[:, gap:] - left[:, :-gap]).abs().clamp_max(SLOPE_LIMIT)
        down = (left[gap:] - left[:-gap]).abs().clamp_max(SLOPE_LIMIT)
        across = across * torch.minimum(weight[:, gap:], weight[:, :-gap])
        down = down * torch.minimum(weight[gap:], weight[:-gap])
        loss = loss + SLOPE_WEIGHT * (across.mean() + down.mean())
    return loss


def _ssim(first: Tensor, second: Tensor) -> Tensor:
    """Structural similarity of two height x width x 3 pictures, in windows of 11 pixels."""
    window = torch.exp(-0.5 * ((torch.arange(11).to(first) - 5) / 1.5) ** 2)
    window = (window / window.sum()).view(1, 1, 1, 11)

    def blur(image: Tensor) -> Tensor:
        return conv2d(conv2d(image, window), window.transpose(2, 3))

    a = first.permute(2, 0, 1)[:, None]
    b = second.permute(2, 0, 1)[:, None]
    mean_a, mean_b = blur(a), blur(b)
    var_a = blur(a * a) - mean_a**2
    var_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    top = (2 * mean_a * mean_b + 1e-4) * (2 * covariance + 9e-4)
    return (top / ((mean_a**2 + mean_b**2 + 1e-4) * (var_a + var_b + 9e-4))).mean()
