"""Find the frames that a shot skips or repeats, as a change of frame rate leaves them.

At a skipped frame everything moves twice as far: the camera, and the points of the picture. At a
repeated one nothing moves. Both have to show it, so that a sudden move of either alone, a jolt of
the camera or a thing that crosses the picture, is not taken for a fault of the video.
"""

import torch

from splatpass.scene import Cameras, Tracks

AROUND = 5
"""Frames on each side whose median step is the usual one."""
SKIPPED = 1.5
"""A step this many times the usual one, on the mean of the camera and the picture, is a skip."""
SKIPPED_EACH = 1.3
"""Both have to be this many times the usual one. No step that is not a skip has been seen with
both above it."""
REPEATED = 0.25
"""A step under this share of the usual one, for both, is a repeat."""
MIN_PX = 0.2
"""When the picture usually moves less than this, in pixels a frame, nothing can be told."""


def time_steps(cameras: Cameras, tracks: Tracks) -> list[int]:
    """Count the frames of the original that each frame of the shot is from the next one.

    Args:
        cameras: From the solve.
        tracks: The points it was solved from.

    Returns:
        One number per frame but the last: 1, 0 for a repeated frame, 2 or more after a skip.
    """
    count = len(cameras)
    # By point, then frame: a point seen in two frames in a row is on two rows that follow.
    order = torch.argsort(tracks.point * count + tracks.frame)
    frame, point, xy = tracks.frame[order], tracks.point[order], tracks.xy[order]
    follows = (point[1:] == point[:-1]) & (frame[1:] == frame[:-1] + 1)
    start, moved = frame[:-1][follows], (xy[1:] - xy[:-1]).norm(dim=-1)[follows]
    picture = torch.stack(
        [
            moved[start == i].median() if (start == i).any() else moved.new_tensor(0.0)
            for i in range(count - 1)
        ]
    ).cpu()
    camera = (cameras.center[1:] - cameras.center[:-1]).norm(dim=-1).cpu()
    steps = []
    for i in range(count - 1):
        near = slice(max(0, i - AROUND), i + AROUND + 1)
        usual_picture, usual_camera = float(picture[near].median()), float(camera[near].median())
        step = 1
        if usual_picture > MIN_PX and usual_camera > 0:
            seen, travelled = float(picture[i]) / usual_picture, float(camera[i]) / usual_camera
            if min(seen, travelled) > SKIPPED_EACH and seen + travelled > 2 * SKIPPED:
                step = max(2, round((seen + travelled) / 2))
            elif max(seen, travelled) < REPEATED:
                step = 0
        steps.append(step)
    return steps
