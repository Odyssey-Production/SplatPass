"""Find what really moves in every frame, from what still moves once the camera is removed.

The dense flow between two frames is compared with the flow the camera alone would give to the
depth of the splats. What is left is the own motion of the scene: the region where it is clear is
the moving region of the frame, and a splat that is often in it moves. No depth model.
"""

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from splatpass.render import draw
from splatpass.scene import Cameras, Splats

log = logging.getLogger(__name__)

GAP = 3
"""Frames to the frame compared with to find the region: slow things show over a longer time."""
FLOOR_PX = 0.25
"""Least own motion counted, in pixels per frame in a picture 1512 wide."""
ABOVE_MEDIAN = 3.0
"""The threshold is also this many times the median of the picture: its noise is not motion."""
WINDOW = 13
"""Frames of which the median own motion decides the region, and nothing else. The median of the
vectors, not the mean of their sizes: the flow has rare large errors, which a mean keeps."""
ROWS = 128
"""Rows of the median computed at a time, to bound its memory."""
SPECK = 0.001
"""Moving areas smaller than this share of the picture are dropped."""
GROWTH = 1 / 300
"""The region is grown by this share of the picture width."""
SHARE = 0.5
"""A splat moves when it is in the region in more than this share of the frames that see it."""
BEHIND = 1.05
"""A splat deeper than this times the drawn depth is hidden."""
THREADS = 8
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32) / 65535


def frame_file(folder: Path, frame: int) -> Path:
    """The file of one frame: `region`, height x width booleans, and `own`, height x width x 2.

    `own` is the own motion in pixels a frame towards the next one, 0 where it is not known.
    """
    return folder / f"frame_{frame:05d}.pt"


def find_moving(
    frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats, folder: Path
) -> Tensor:
    """Write the own motion and the moving region of every frame, and tell which splats move.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, one per camera, in order.
        cameras: From the solve, on the device of the splats.
        splats: From the training.
        folder: Where one file per frame is written, see `frame_file`.

    Returns:
        One boolean per splat.

    Raises:
        ValueError: There is not one frame per camera.
    """
    folder.mkdir(parents=True, exist_ok=True)
    count = len(cameras)
    seen = torch.zeros(len(splats), device=splats.means.device)
    taken = torch.zeros_like(seen)
    held: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    half = WINDOW // 2
    done = 0
    threads = cv2.getNumThreads()
    cv2.setNumThreads(min(THREADS, threads))
    try:
        for frame, measured in enumerate(_own_motion(frames, cameras, splats)):
            held[frame] = measured
            while done < count and frame >= min(done + half, count - 1):
                around = [held[i][0] for i in range(max(0, done - half), frame + 1) if i in held]
                region = _region(_steady_speed(around))
                _, own, depth = held[done]
                torch.save({"region": region.cpu(), "own": own.cpu()}, frame_file(folder, done))
                inside, visible = _splats_in(cameras, splats, done, region, depth)
                seen += visible
                taken += visible & inside
                held.pop(done - half, None)
                done += 1
    finally:
        cv2.setNumThreads(threads)
    moving = taken > SHARE * seen
    log.info("motion: %d of %d splats move", int(moving.sum()), len(splats))
    return moving


def _own_motion(
    frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """For every frame: two own motions and the depth of the splats.

    The own motion over `GAP` frames, then the one to the next frame. Few frames are in memory.
    """
    count = len(cameras)
    flow_of = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_of.setFinestScale(0)
    flow_of.setPatchSize(8)
    flow_of.setPatchStride(3)
    source = iter(frames)
    grays: dict[int, np.ndarray] = {}
    read = 0
    for frame in range(count):
        while read <= min(frame + GAP, count - 1):
            picture = next(source, None)
            if picture is None:
                raise ValueError(f"{read} frames for {count} cameras")
            grays[read] = np.rint(picture.astype(np.float32) @ LUMA * 255).astype(np.uint8)
            read += 1
        _, depth, alpha, _ = draw(splats, cameras, frame)
        depth, solid = depth.detach(), alpha.detach() > 0.9
        points = _world(cameras, frame, depth)
        grid = _pixel_grid(cameras, depth)

        def own(other: int) -> Tensor:
            flow = flow_of.calc(grays[frame], grays[other], None)  # type: ignore  # noqa: B023
            pixel, far = cameras.project(other, points)  # noqa: B023
            known = solid & (far > 0)  # noqa: B023
            known &= (pixel[..., 0] > 0) & (pixel[..., 0] < cameras.width)
            known &= (pixel[..., 1] > 0) & (pixel[..., 1] < cameras.height)
            left = torch.from_numpy(flow).to(pixel) - (pixel - grid)  # noqa: B023
            return torch.where(known[..., None], left / (other - frame), 0.0)  # noqa: B023

        near = frame + 1 if frame + 1 < count else frame - 1
        far_frame = frame + GAP if frame + GAP < count else max(frame - GAP, 0)
        far_frame = near if far_frame == frame else far_frame
        to_near = own(near)
        yield own(far_frame).half(), to_near.half(), depth
        grays.pop(frame - GAP, None)
    if next(source, None) is not None:
        raise ValueError(f"more frames than the {count} cameras")


def _steady_speed(motions: list[Tensor]) -> Tensor:
    """Size of the median own motion of some frames, pixel by pixel."""
    rows = zip(*(motion.split(ROWS) for motion in motions), strict=True)
    return torch.cat([torch.stack(band).float().median(dim=0).values.norm(dim=-1) for band in rows])


def _region(speed: Tensor) -> Tensor:
    """The moving region of a frame, from the size of its steady own motion in pixels a frame."""
    height, width = speed.shape
    moved = speed[speed > 0]
    usual = float(moved.median()) if len(moved) else 0.0
    mask = (speed > max(FLOOR_PX * width / 1512, ABOVE_MEDIAN * usual)).cpu().numpy()
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    kept = np.asarray(stats)[:, cv2.CC_STAT_AREA] >= SPECK * width * height
    kept[0] = False
    radius = max(1, round(width * GROWTH))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = cv2.dilate(kept[np.asarray(label, np.int32)].astype(np.uint8), disk)
    return torch.from_numpy(grown.astype(bool)).to(speed.device)


def _splats_in(
    cameras: Cameras, splats: Splats, frame: int, region: Tensor, depth: Tensor
) -> tuple[Tensor, Tensor]:
    """Which splats fall in the region in this frame, and which are seen at all."""
    pixel, far = cameras.project(frame, splats.means.to(cameras.center))
    column, row = pixel.floor().long().unbind(1)
    visible = (far > 0) & (column >= 0) & (column < cameras.width)
    visible &= (row >= 0) & (row < cameras.height)
    row, column = row.clamp(0, cameras.height - 1), column.clamp(0, cameras.width - 1)
    visible &= far <= depth[row, column] * BEHIND
    return region[row, column], visible


def _pixel_grid(cameras: Cameras, like: Tensor) -> Tensor:
    """Height x width x 2 pixel centres."""
    y, x = torch.meshgrid(
        torch.arange(cameras.height).to(like) + 0.5,
        torch.arange(cameras.width).to(like) + 0.5,
        indexing="ij",
    )
    return torch.stack([x, y], -1)


def _world(cameras: Cameras, frame: int, depth: Tensor) -> Tensor:
    """World point drawn at every pixel centre."""
    half = torch.tensor([cameras.width / 2, cameras.height / 2]).to(depth)
    local = (_pixel_grid(cameras, depth) - half) / cameras.focal
    local = torch.cat([local, torch.ones_like(depth)[..., None]], -1) * depth[..., None]
    return local @ cameras.rotation[frame].to(depth) + cameras.center[frame].to(depth)
