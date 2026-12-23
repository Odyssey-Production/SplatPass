"""Hold the training to the depth of the model where the shot cannot tell the depth itself.

The model gives a relative depth for each frame. It is fitted to the still tracks of the frame, and
it gets a weight per pixel: none where the camera sees enough parallax, full where the camera does
not travel enough or where there is no still track to tell.
"""

import logging
import math

import torch
from torch import Tensor
from torch.nn.functional import interpolate, max_pool2d

from splatpass.scene import Cameras, Tracks

log = logging.getLogger(__name__)

LOW, HIGH = 0.01, 0.05
"""Doubt on the depth, as track error over parallax: the weight goes from none to full."""
NEAR = 1 / 24
"""A pixel has a still track near it within this share of the picture width."""
LEAST_TRACKS = 20
"""Fewer tracks in a frame cannot fit the depth of the model to the scene."""
WINDOW = 9
"""Frames over which the fit is steadied."""
STRIDE = 4
"""The parallax is measured on one pixel of the model out of this many, each way."""
VIEWS = 16
"""Cameras against which the parallax is measured."""
LONG_TRACK = 8
"""Frames a track lasts at least to tell that its place stays still."""
STILL_PX = 1.0
"""A camera stays in place when the still part of the picture moves less than this, at 1080p."""


def fit(model: Tensor, depth: Tensor) -> tuple[float, float]:
    """Scale and shift that bring the depth of the model onto the depth of the tracks.

    The relative error is what counts, and tracks that are far off count little.
    """
    weight = 1 / depth**2
    basis = torch.stack([model, torch.ones_like(model)], 1)
    for _ in range(10):
        root = weight.sqrt()
        solved = torch.linalg.lstsq(basis * root[:, None], (depth * root)[:, None]).solution[:, 0]
        error = (basis @ solved - depth).abs() / depth
        weight = 1 / depth**2 / error.clamp_min(0.01)
    return float(solved[0]), float(solved[1])


def guide(cameras: Cameras, points: Tensor, tracks: Tracks, model: Tensor) -> tuple[Tensor, Tensor]:
    """The depth that the training is held to, and how much.

    Args:
        cameras: From the solve, on the CPU.
        points: N x 3 points of the solve.
        tracks: The sightings of these points that the solve kept.
        model: Frames x h x w relative depth, as the model gives it.

    Returns:
        Depth in world units and weight from 0 to 1, both frames x h x w.

    Raises:
        ValueError: No frame has enough tracks to fit the model.
    """
    height, width = model.shape[1:]
    to_model = torch.tensor([width / cameras.width, height / cameras.height])
    fits, pixels, errors = [], [], []
    for frame in range(len(cameras)):
        rows = tracks.frame == frame
        pixel, depth = cameras.project(frame, points[tracks.point[rows]])
        errors.append((pixel - tracks.xy[rows]).norm(dim=-1))
        cell = (tracks.xy[rows] * to_model).long()
        column, row = cell[:, 0].clamp(0, width - 1), cell[:, 1].clamp(0, height - 1)
        pixels.append((column, row))
        usable = depth > 0
        if int(usable.sum()) >= LEAST_TRACKS:
            found = model[frame][row[usable], column[usable]]
            fits.append((frame, fit(found.double(), depth[usable].double())))
    if not fits:
        raise ValueError("no frame has enough still points to place the depth of the model")
    # One fit per frame, steadied: the median of the fitted frames around it.
    at = torch.tensor([frame for frame, _ in fits])
    values = torch.tensor([value for _, value in fits])
    nearest = [(at - frame).abs().argsort()[:WINDOW] for frame in range(len(cameras))]
    steady = torch.stack([values[chosen].median(0).values for chosen in nearest])
    depth = steady[:, 0, None, None] * model.float() + steady[:, 1, None, None]
    depth = depth.clamp_min(1e-3 * float(depth.median().abs()))

    noise = float(torch.cat(errors).median())
    reach = max(1, round(NEAR * width / STRIDE))
    weights = []
    for frame in range(len(cameras)):
        coarse = depth[frame, STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE]
        parallax = _parallax(cameras, frame, coarse, (int(height), int(width)))
        doubt = noise / parallax.clamp_min(1e-9)
        weight = ((doubt - LOW) / (HIGH - LOW)).clamp(0, 1)
        column, row = pixels[frame]
        near = torch.zeros_like(coarse)
        near[
            (row // STRIDE).clamp_max(coarse.shape[0] - 1),
            (column // STRIDE).clamp_max(coarse.shape[1] - 1),
        ] = 1
        near = max_pool2d(near[None, None], 2 * reach + 1, 1, reach)[0, 0]
        weights.append(torch.where(near > 0, weight, 1.0))
    weight = interpolate(torch.stack(weights)[:, None], (height, width), mode="bilinear")[:, 0]
    log.info(
        "depth model: it guides %.0f %% of the pixels, %.0f %% of them fully",
        100 * float((weight > 0).float().mean()),
        100 * float((weight >= 1).float().mean()),
    )
    return depth, weight


def stays_in_place(tracks: Tracks, frames: int, width: int, height: int) -> bool:
    """Whether the camera neither travels nor turns, as far as the tracks tell.

    Frames an eighth of the shot apart are compared, by the quarter of their points that move
    least: the still part of the picture, when much of it moves.
    """
    gap = max(1, frames // 8)
    moved = []
    for first in range(0, frames - gap, max(1, gap // 2)):
        rows, other = tracks.frame == first, tracks.frame == first + gap
        table = torch.full((int(tracks.point.max()) + 1, 2), torch.nan).to(tracks.xy)
        table[tracks.point[rows]] = tracks.xy[rows]
        step = (tracks.xy[other] - table[tracks.point[other]]).norm(dim=-1)
        step = step[step.isfinite()]
        if len(step) >= LEAST_TRACKS:
            moved.append(float(step.quantile(0.25)))
    if not moved:
        return False
    return float(torch.tensor(moved).median()) < STILL_PX * min(width, height) / 1080


def still_depth(relative: Tensor, tracks: Tracks, width: int, height: int) -> Tensor:
    """The depth of every frame of a camera that stays in place, at the scale of the middle one.

    The model gives each frame its own scale. The ratio of two scales is read where nothing moves:
    at the quarter of the long tracks that move least, as moving things can fill most of the
    picture.

    Args:
        relative: Frames x h x w relative depth, as the model gives it.
        tracks: All the tracks of the shot, in pixels of the picture.
        width: Width of the picture.
        height: Height of the picture.

    Raises:
        ValueError: No point is followed long enough to tell what stays still.
    """
    count = int(tracks.point.max()) + 1 if len(tracks.point) else 0
    seen = torch.bincount(tracks.point, minlength=count)
    first = torch.zeros(count, 2).to(tracks.xy)
    # Written from the last sighting to the first, so that the first one stays.
    order = tracks.frame.argsort(descending=True)
    for row in order.split(max(1, count // 4)):
        first[tracks.point[row]] = tracks.xy[row]
    far = torch.zeros(count).to(tracks.xy)
    far.scatter_reduce_(0, tracks.point, (tracks.xy - first[tracks.point]).norm(dim=-1), "amax")
    long = seen >= min(LONG_TRACK, int(seen.max()) if count else 0)
    if int(long.sum()) < LEAST_TRACKS:
        raise ValueError("no points are followed long enough to tell what stays still")
    still = long & (far <= far[long].quantile(0.25))
    rows = still[tracks.point]
    size = torch.tensor([relative.shape[2], relative.shape[1]]).to(tracks.xy)
    cell = (tracks.xy[rows] * size / torch.tensor([width, height]).to(tracks.xy)).long().cpu()
    column = cell[:, 0].clamp(0, relative.shape[2] - 1)
    row = cell[:, 1].clamp(0, relative.shape[1] - 1)
    middle = relative[len(relative) // 2][row, column]
    scale = torch.stack(
        [(middle / frame[row, column].clamp_min(1e-9)).median() for frame in relative]
    )
    return relative * scale[:, None, None]


def still_points(cameras: Cameras, depth: Tensor, radius: float) -> Tensor:
    """Points to start the splats from when the camera stays in place: the depth of one frame.

    Args:
        cameras: All at the same place.
        depth: h x w relative depth of the middle frame.
        radius: Median distance the points get, in world units.
    """
    frame = len(cameras) // 2
    coarse = depth[STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE].float()
    points = _unproject(cameras, frame, coarse, (depth.shape[0], depth.shape[1]))
    center = cameras.center[frame].to(points)
    scale = radius / float((points - center).norm(dim=-1).median())
    return center + (points - center) * scale


def _unproject(cameras: Cameras, frame: int, coarse: Tensor, size: tuple[int, int]) -> Tensor:
    """World points of the pixels of a depth map taken every `STRIDE` pixels of a size."""
    y, x = torch.meshgrid(
        torch.arange(coarse.shape[0]) * STRIDE + STRIDE // 2 + 0.5,
        torch.arange(coarse.shape[1]) * STRIDE + STRIDE // 2 + 0.5,
        indexing="ij",
    )
    local_x = (x / size[1] - 0.5) * cameras.width / cameras.focal
    local_y = (y / size[0] - 0.5) * cameras.height / cameras.focal
    local = torch.stack([local_x, local_y, torch.ones_like(local_x)], -1).to(coarse)
    points = (local * coarse[..., None]).reshape(-1, 3)
    return points @ cameras.rotation[frame].to(points) + cameras.center[frame].to(points)


def _parallax(cameras: Cameras, frame: int, coarse: Tensor, size: tuple[int, int]) -> Tensor:
    """Widest parallax, in pixels of the shot, under which the cameras see each pixel."""
    points = _unproject(cameras, frame, coarse, size)
    here = torch.nn.functional.normalize(cameras.center[frame].to(points) - points, dim=-1)
    widest = torch.zeros(len(points))
    half = torch.tensor([cameras.width, cameras.height])
    for other in torch.linspace(0, len(cameras) - 1, VIEWS).round().long().unique().tolist():
        pixel, depth = cameras.project(other, points)
        seen = (depth > 0) & ((pixel >= 0) & (pixel < half)).all(-1)
        there = torch.nn.functional.normalize(cameras.center[other].to(points) - points, dim=-1)
        # The length of the difference keeps small angles, which the cosine would lose.
        angle = 2 * torch.asin(((here - there).norm(dim=-1) / 2).clamp_max(1))
        widest = torch.where(seen, torch.maximum(widest, angle), widest)
    return (widest * math.fabs(cameras.focal)).reshape(coarse.shape)
