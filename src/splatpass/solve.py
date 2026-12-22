"""Camera of one continuous shot, solved from feature tracks on their device."""

import logging
import math
from dataclasses import replace

import torch
from torch import Tensor

from splatpass.bundle import DTYPE, State, adjust, sum_by
from splatpass.scene import Cameras, Tracks

log = logging.getLogger(__name__)

# Pixel thresholds are for a 1080p picture and scale with the short side of the shot.
MIN_PARALLAX_PX = 2.0
"""Least motion a turn of the camera cannot explain. Feature noise alone stays below 1."""
MAX_ERROR_PX = 2.0
"""Largest median reprojection error of a solve that can be used."""
FOCAL_GUESSES = (0.7, 1.4, 2.8)
"""First guesses of the focal length, in picture widths: wide, normal and long lens."""
MAX_FOCAL = 4.0
"""Longest lens, in picture widths. Longer ones can give a wrong camera with a small error."""
SCENE_RADIUS = 30.0
"""Median distance from the cameras to the points, in world units, after the solve."""


class NoParallaxError(ValueError):
    """The camera does not travel, so the shot holds no depth."""


def _rays(xy: Tensor, focal: float | Tensor) -> Tensor:
    ray = torch.cat([xy / focal, torch.ones_like(xy[:, :1])], -1)
    return ray / ray.norm(dim=-1, keepdim=True)


def _table(tracks: Tracks, frames: int) -> Tensor:
    """Row of the sighting of every point in every frame, or -1."""
    device = tracks.xy.device
    table = torch.full((frames, int(tracks.point.max()) + 1), -1, device=device)
    table[tracks.frame, tracks.point] = torch.arange(len(tracks.xy), device=device)
    return table


def _shared_rows(table: Tensor, first: int, second: int) -> tuple[Tensor, Tensor]:
    """Rows of the points seen in both frames."""
    before, after = table[first], table[second]
    both = (before >= 0) & (after >= 0)
    return before[both], after[both]


def _fit_rotation(a: Tensor, b: Tensor) -> Tensor:
    """Rotation that best turns the rays `a` into the rays `b`, ignoring the worst ones."""
    weight = torch.ones_like(a[:, :1])
    for _ in range(5):
        u, _, vt = torch.linalg.svd(b.T @ (a * weight))
        sign = torch.ones(3, device=a.device, dtype=a.dtype)
        sign[2] = torch.det(u @ vt)
        turn = u @ torch.diag(sign) @ vt
        error = (a @ turn.T - b).norm(dim=-1, keepdim=True)
        weight = 1 / (1 + (error / error.median().clamp_min(1e-9)) ** 2)
    return turn


def parallax(tracks: Tracks, frames: int, width: int, height: int) -> float:
    """Motion of the picture that no turn of the camera explains, in pixels at 1080p.

    Pairs of frames from neighbours to far apart are fitted with a pure rotation, for the lens that
    suits a turning camera best. What is left of the widest pairs comes from travel.

    Args:
        tracks: Pixels counted from the image centre.
        frames: Number of frames of the shot.
        width: Width of the picture.
        height: Height of the picture.

    Raises:
        ValueError: No two frames share enough features.
    """
    table = _table(tracks, frames)
    gaps = sorted({2**power for power in range(frames.bit_length())} | {frames - 1})
    pairs: list[list[tuple[Tensor, Tensor]]] = []
    for gap in (gap for gap in gaps if 0 < gap < frames):
        found = []
        starts = torch.linspace(0, frames - 1 - gap, min(8, frames - gap)).round().long()
        for first in starts.unique().tolist():
            a, b = _shared_rows(table, first, first + gap)
            if len(a) >= 30:
                stride = math.ceil(len(a) / 500)
                found.append((tracks.xy[a[::stride]], tracks.xy[b[::stride]]))
        if found:
            pairs.append(found)
    if not pairs:
        raise ValueError("too few features are shared between frames to solve the camera")

    def unexplained(focal: float) -> float:
        worst = 0.0
        for found in pairs:
            errors = []
            for before, after in found:
                a, b = _rays(before, focal), _rays(after, focal)
                errors.append((a @ _fit_rotation(a, b).T - b).norm(dim=-1).median())
            worst = max(worst, float(torch.stack(errors).median()) * focal)
        return worst

    low, high = math.log(0.3 * width), math.log(8 * width)
    best = math.inf
    for _ in range(2):  # A coarse search of the lens, then a fine one around the best.
        step = (high - low) / 24
        values = {low + step * i: unexplained(math.exp(low + step * i)) for i in range(25)}
        middle = min(values, key=values.__getitem__)
        best = min(best, values[middle])
        low, high = middle - step, middle + step
    return best * 1080 / min(width, height)


def _chain_rotations(tracks: Tracks, frames: int, focal: Tensor) -> tuple[Tensor, Tensor]:
    """First guess: the camera only turns. Returns rotations and point directions."""
    ray = _rays(tracks.xy, focal)
    table = _table(tracks, frames)
    rotations = [torch.eye(3, device=ray.device, dtype=DTYPE)]
    for frame in range(1, frames):
        a, b = _shared_rows(table, frame - 1, frame)
        if len(a) < 8:
            raise ValueError(f"frames {frame} and {frame + 1} share no feature: is there a cut?")
        rotations.append(_fit_rotation(ray[a], ray[b]) @ rotations[-1])
    rotation = torch.stack(rotations)
    turned = (rotation[tracks.frame].mT @ ray[..., None])[..., 0]
    direction = sum_by(tracks.point, turned, table.shape[1])
    return rotation, direction / direction.norm(dim=-1, keepdim=True)


def _solve_keyframes(
    tracks: Tracks, frames: int, width: int, keys: Tensor, unit: float
) -> tuple[State, Tensor]:
    """Solve a few frames from several guesses of the lens and of the travel.

    The six travel directions avoid the hollow/bump twin solution.

    Returns:
        The best solution of the keyframes, and the turning guess of all frames it started from.
    """
    device = keys.device
    number = torch.full((frames,), -1, device=device)
    number[keys] = torch.arange(len(keys), device=device)
    rows = number[tracks.frame] >= 0
    seen = torch.bincount(tracks.point[rows], minlength=int(tracks.point.max()) + 1)
    well_seen = (seen >= 4).nonzero()[:, 0]
    if len(well_seen) < 50:
        raise ValueError("too few features last through the shot to solve the camera")
    random = torch.Generator(device).manual_seed(0)
    order = torch.randperm(len(well_seen), device=device, generator=random)
    kept = torch.zeros(len(seen), dtype=torch.bool, device=device)
    kept[well_seen[order[:4000]]] = True
    part = tracks.select(rows & kept[tracks.point], kept)
    part = replace(part, frame=number[part.frame])
    travel = torch.linspace(-0.1, 0.1, len(keys), device=device, dtype=DTYPE)
    best, best_cost = None, math.inf
    for guessed in FOCAL_GUESSES:
        focal = torch.tensor(guessed * width, device=device, dtype=DTYPE)
        rotation, points = _chain_rotations(tracks, frames, focal)
        for axis in range(3):
            for sign in (1, -1):
                center = torch.zeros(len(keys), 3, device=device, dtype=DTYPE)
                center[:, axis] = sign * travel
                guess = State(rotation[keys], center, focal, points[kept])
                state, fitted = adjust(guess, part, (50 * unit, 5 * unit, 2 * unit), 25)
                error, depth = state.errors(fitted)
                in_front = float((depth > 0).double().mean()) > 0.98
                cost = float(torch.log1p((error / unit) ** 2).mean())
                if in_front and cost < best_cost:
                    best, best_cost = (state, rotation), cost
                log.debug("lens %s, travel %d %+d: cost %.3f", guessed, axis, sign, cost)
    if best is None:
        raise ValueError("the camera solve failed: no solution keeps the scene in front")
    return best


def _spread(keyframes: State, rotation: Tensor, keys: Tensor) -> tuple[Tensor, Tensor]:
    """Extend the solved keyframes to all frames, along the first rotation guess."""
    frames = torch.arange(len(rotation), device=keys.device)
    after = torch.searchsorted(keys, frames).clamp(1, len(keys) - 1)
    a, b = keys[after - 1], keys[after]
    mix = ((frames - a) / (b - a)).to(DTYPE)[:, None]
    center = keyframes.center[after - 1] * (1 - mix) + keyframes.center[after] * mix
    from_a = keyframes.rotation[after - 1] @ rotation[a].mT @ rotation
    from_b = keyframes.rotation[after] @ rotation[b].mT @ rotation
    u, _, vt = torch.linalg.svd(from_a * (1 - mix[..., None]) + from_b * mix[..., None])
    return u @ vt, center


def _triangulate(rotation: Tensor, center: Tensor, focal: Tensor, tracks: Tracks) -> Tensor:
    ray = (rotation[tracks.frame].mT @ _rays(tracks.xy, focal)[..., None])[..., 0]
    identity = torch.eye(3, device=ray.device, dtype=DTYPE)
    across = identity - ray[..., None] * ray[:, None]
    count = int(tracks.point.max()) + 1
    matrix = sum_by(tracks.point, across, count) + 1e-9 * identity
    target = sum_by(tracks.point, across @ center[tracks.frame][..., None], count)
    return torch.linalg.solve(matrix, target)[..., 0]


def _reconstruct(tracks: Tracks, frames: int, width: int, unit: float) -> tuple[State, Tracks]:
    """Solve lens, camera path and points from pixels counted from the image centre."""
    keys = torch.linspace(0, frames - 1, min(frames, 24), device=tracks.xy.device)
    keys = keys.round().long().unique()
    keyframes, rotation = _solve_keyframes(tracks, frames, width, keys, unit)
    rotation, center = _spread(keyframes, rotation, keys)
    points = _triangulate(rotation, center, keyframes.focal, tracks)
    state = State(rotation, center, keyframes.focal, points)

    _, depth = state.errors(tracks)
    nearest = torch.full((len(points),), math.inf, device=depth.device, dtype=DTYPE)
    nearest = nearest.scatter_reduce(0, tracks.point, depth, "amin")
    keep = nearest > 0.05 * depth.median()
    tracks = tracks.select(keep[tracks.point], keep)
    state, tracks = adjust(replace(state, points=points[keep]), tracks, (5 * unit, unit), 30)

    error, _ = state.errors(tracks)
    count = torch.bincount(tracks.point, minlength=len(state.points))
    keep = sum_by(tracks.point, error, len(state.points)) / count < 2 * unit
    tracks = tracks.select(keep[tracks.point] & (error < 4 * unit), keep)
    return adjust(replace(state, points=state.points[keep]), tracks, (unit,), 20)


def level_axes(rotation: Tensor, pitch: float | None) -> Tensor:
    """World axes from the camera poses: X right, Y away, Z up. The camera is taken not to roll.

    A camera that pans shows by itself which way is up. Otherwise up is that of the camera,
    corrected by `pitch`.

    Args:
        rotation: World to camera rotations, frames x 3 x 3.
        pitch: How much the camera looks down, in degrees, or None if unknown.

    Returns:
        The three axes as rows.
    """
    right, up, away = rotation[:, 0], -rotation[:, 1].mean(0), rotation[:, 2].mean(0)
    spread, vectors = torch.linalg.eigh(right.T @ right / len(right))
    if pitch is None and spread[1] > 0.05:  # The pan is wide enough, about 20 degrees each way.
        axis = vectors[:, 0]
        up = axis * torch.sign(axis @ up)
        x = rotation[len(rotation) // 2, 0]
    else:
        x = right.mean(0)
        angle = math.radians(pitch or 0.0)
        up = math.cos(angle) * up - math.sin(angle) * away
    up = up / up.norm()
    x = x - (x @ up) * up
    x = x / x.norm()
    return torch.stack([x, torch.linalg.cross(up, x), up])


def solve(
    tracks: Tracks, frames: int, width: int, height: int, pitch: float | None = None
) -> tuple[Cameras, Tensor, Tracks]:
    """Solve lens, camera path and points of a shot, in level world axes.

    Args:
        tracks: Every point is seen in at least two frames.
        frames: Number of frames of the shot.
        width: Width of the picture.
        height: Height of the picture.
        pitch: How much the camera looks down, in degrees, when the shot does not show it.

    Returns:
        Cameras, points, and the sightings of these points.

    Raises:
        NoParallaxError: The camera does not travel.
        ValueError: The shot cannot be solved; the message says why.
    """
    unit = min(width, height) / 1080
    half = torch.tensor([width / 2, height / 2]).to(tracks.xy)
    centred = replace(tracks, xy=tracks.xy.to(DTYPE) - half)
    travel = parallax(centred, frames, width, height)
    if travel < MIN_PARALLAX_PX:
        raise NoParallaxError(
            f"the camera does not travel enough to see depth: {travel:.2f} px of parallax at "
            f"1080p, {MIN_PARALLAX_PX} needed"
        )
    state, fitted = _reconstruct(centred, frames, width, unit)
    error, _ = state.errors(fitted)
    median = float(error.median()) / unit
    log.info(
        "camera: %d points, median error %.2f px at 1080p, focal %.0f px, parallax %.1f px",
        *(len(state.points), median, float(state.focal), travel),
    )
    if median > MAX_ERROR_PX:
        raise ValueError(
            f"the camera solve failed: median error {median:.1f} px at 1080p. "
            "One shot without cut, filmed with one fixed lens, is needed"
        )
    if float(state.focal) > MAX_FOCAL * width:
        raise ValueError(
            f"the camera solve cannot be trusted: a focal length of {float(state.focal):.0f} px "
            f"is more than {MAX_FOCAL:g} picture widths"
        )
    axes = level_axes(state.rotation, pitch)
    middle = state.points.median(0).values
    scale = SCENE_RADIUS / (state.points - state.center.mean(0)).norm(dim=-1).median()
    cameras = Cameras(
        width,
        height,
        float(state.focal),
        rotation=state.rotation @ axes.T,
        center=(state.center - middle) @ axes.T * scale,
    )
    points = (state.points - middle) @ axes.T * scale
    return cameras, points, replace(fitted, xy=fitted.xy + half)
