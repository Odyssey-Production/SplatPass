from itertools import pairwise

import torch

from splatpass.scene import Cameras, Tracks
from splatpass.timing import time_steps
from synthetic import camera_path


def _shot(frames: list[int]) -> tuple[Cameras, Tracks]:
    """These frames of one smooth camera path, with the ground points each of them sees."""
    rotation, center = camera_path(40)
    cameras = Cameras(640, 360, 700.0, rotation[frames], center[frames])
    random = torch.Generator().manual_seed(0)
    points = torch.rand(200, 3, generator=random, dtype=torch.float64) * 4 - 2
    points[:, 2] *= 0.2
    xy = torch.cat([cameras.project(i, points)[0] for i in range(len(frames))])
    frame = torch.arange(len(frames)).repeat_interleave(len(points))
    return cameras, Tracks(frame, torch.arange(len(points)).repeat(len(frames)), xy)


def test_a_steady_shot_has_steps_of_one() -> None:
    assert time_steps(*_shot(list(range(40)))) == [1] * 39


def test_skipped_and_repeated_frames_are_found() -> None:
    kept = list(range(40))
    kept.remove(20)
    kept.insert(10, 9)
    steps = time_steps(*_shot(kept))
    expected = [b - a for a, b in pairwise(kept)]
    assert steps == expected and sorted(set(steps)) == [0, 1, 2]


def test_a_skip_just_before_the_end_is_found() -> None:
    kept = list(range(40))
    kept.remove(38)
    assert time_steps(*_shot(kept)) == [b - a for a, b in pairwise(kept)]


def test_a_jolt_of_the_camera_alone_is_no_skip() -> None:
    cameras, tracks = _shot(list(range(40)))
    cameras.center[20] += 0.3
    assert time_steps(cameras, tracks) == [1] * 39
