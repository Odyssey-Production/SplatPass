"""Hold the training to the depth of the model where the shot cannot tell the depth itself.

The model gives a relative depth for each frame. It is fitted to the still tracks of the frame, and
it gets a weight per pixel: low where the camera sees enough parallax, full where the camera does
not travel enough or where there is no still track to tell.
"""

import logging
import math

import torch
from torch import Tensor
from torch.nn.functional import conv1d, conv2d, interpolate, max_pool2d, pad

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
DEPTH_STEP = 0.2
"""A track corrects what is within about this log ratio of its own depth."""
FLOOR = 0.2
"""Weight of the guide where parallax tells the depth well: the splats get the relief from it."""
SURE_SKY = 0.5
"""A pixel of this sky value or more gets no correction and no slope. Stricter than `depth.SKY`, the
threshold of the authors, as this is the value the guide was measured with."""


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


def guide(
    cameras: Cameras, points: Tensor, tracks: Tracks, model: Tensor, sky: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The depth that the training is held to, and how much.

    Args:
        cameras: From the solve, on the CPU.
        points: N x 3 points of the solve.
        tracks: The sightings of these points that the solve kept.
        model: Frames x h x w relative depth, as the model gives it.
        sky: Frames x h x w, the sky of the model: the tracks correct nothing there.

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
    fitted = depth
    depth = _onto_tracks(cameras, fitted, points, tracks, pixels, reach)
    if sky is not None:
        depth = torch.where(sky >= SURE_SKY, fitted, depth)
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
        weight = torch.where(near > 0, weight, 1.0)
        # The blur only softens outward: a patch with no track keeps its full weight, however small.
        weights.append(torch.maximum(weight, _blur(weight, reach)))
    weight = interpolate(torch.stack(weights)[:, None], (height, width), mode="bilinear")[:, 0]
    weight = FLOOR + (1 - FLOOR) * weight.clamp(0, 1)
    full = 100 * float((weight >= 1).float().mean())
    log.info("depth model: full weight on %.0f %% of the pixels, part of it on the rest", full)
    return depth, weight


def _blur(image: Tensor, sigma: int) -> Tensor:
    """Gaussian blur of a map, its borders repeated."""
    # Cut further out than the prior of the tracks, so that the cut leaves no edge.
    at = torch.arange(-4 * sigma, 4 * sigma + 1).to(image)
    window = torch.exp(-0.5 * (at / sigma) ** 2)
    window = window / window.sum()
    padded = pad(image[None, None], (4 * sigma,) * 4, mode="replicate")
    across = conv2d(padded, window.view(1, 1, 1, -1))
    return conv2d(across, window.view(1, 1, -1, 1))[0, 0]


def _onto_tracks(
    cameras: Cameras,
    depth: Tensor,
    points: Tensor,
    tracks: Tracks,
    pixels: list[tuple[Tensor, Tensor]],
    reach: int,
) -> Tensor:
    """Bring the fitted depth onto the still tracks near each pixel.

    One scale and one shift leave the model off by parts of the picture. The ratio left at the
    tracks is spread to what is near them in the picture and at about their depth, so that a track
    on a near thing does not pull what is seen behind it. It fades to none where there is no such
    track, and it is taken over up to `WINDOW` frames, so that it does not jump when a track ends.
    A fast camera gets fewer of them.
    """
    frames, height, width = depth.shape
    logs = depth.log()
    low, high = torch.quantile(
        logs.flatten()[:: max(1, logs.numel() // 10**6)], torch.tensor([0.001, 0.999])
    )
    bins = int((high - low) / DEPTH_STEP) + 2
    size = (bins, height // STRIDE, width // STRIDE)
    sums = torch.zeros(frames, 2, *size)
    for frame in range(frames):
        column, row = pixels[frame]
        _, z = cameras.project(frame, points[tracks.point[tracks.frame == frame]])
        seen = z > 0
        column, row, z = column[seen], row[seen], z[seen]
        there = logs[frame][row, column]
        left = (z.float().log() - there).clamp(-0.5, 0.5)
        level = ((there - low) / DEPTH_STEP).clamp(0, bins - 1.001)
        cell = ((row // STRIDE).clamp_max(size[1] - 1), (column // STRIDE).clamp_max(size[2] - 1))
        # Each track is shared between the two levels of depth around its own.
        for step, share in ((0, 1 - level.frac()), (1, level.frac())):
            at = (level.long() + step, *cell)
            sums[frame, 0].index_put_(at, left * share, accumulate=True)
            sums[frame, 1].index_put_(at, share, accumulate=True)
    # Half the weight of one track two reaches away: further, the fit of the frame is kept.
    prior = 0.5 * math.exp(-2) / (2 * math.pi * reach**2) / math.sqrt(2 * math.pi)
    around = torch.tensor([math.exp(-0.5 * k**2) for k in range(-3, 4)])
    around = around / around.sum()
    window = _window(tracks, STRIDE * cameras.width / width)
    result = torch.empty_like(depth)
    for frame in range(frames):
        first = max(0, min(frame - window // 2, frames - window))
        total = sums[first : first + window].mean(0)
        total = torch.stack([_blur(level, reach) for level in total.flatten(0, 1)])
        # Along the depth: every place in the picture is one line of levels.
        lines = total.view(2, bins, -1).permute(0, 2, 1).reshape(-1, 1, bins)
        lines = conv1d(lines, around.view(1, 1, -1), padding=3)
        total = lines.view(2, -1, bins).permute(0, 2, 1).reshape(2, *size)
        field = total[0] / (total[1] + prior)
        field = interpolate(field[None], (height, width), mode="bilinear")[0]
        level = ((logs[frame] - low) / DEPTH_STEP).clamp(0, bins - 1.001)
        under = level.long()[None]
        below, above = field.gather(0, under)[0], field.gather(0, under + 1)[0]
        result[frame] = depth[frame] * torch.lerp(below, above, level.frac()).exp()
    return result


def _window(tracks: Tracks, cell: float) -> int:
    """Frames whose grids can be averaged: the picture moves less than a cell over them."""
    order = (tracks.point * (int(tracks.frame.max()) + 2) + tracks.frame).argsort()
    point, frame, xy = tracks.point[order], tracks.frame[order], tracks.xy[order]
    follows = (point[1:] == point[:-1]) & (frame[1:] == frame[:-1] + 1)
    steps = (xy[1:] - xy[:-1]).norm(dim=-1)[follows]
    if len(steps) == 0:
        return 1
    fast = float(steps[:: max(1, len(steps) // 10**6)].quantile(0.9))
    return min(WINDOW, 1 + int(cell / max(fast, 1e-9)))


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
