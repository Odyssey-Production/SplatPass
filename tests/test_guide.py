import functools

import pytest
import torch

from splatpass import guide
from splatpass.scene import Cameras, Tracks
from synthetic import make_shot


@functools.cache
def _scene(travel: float) -> tuple[Cameras, torch.Tensor, Tracks, torch.Tensor]:
    """A still synthetic shot, points on its left half, and its true depth.

    The camera path is shrunk by `travel` towards its middle: 0 is a camera that stays in place.
    """
    shot = make_shot(width=320, height=180, frames=12, still=True)
    middle = shot.center[6]
    center = middle + (shot.center - middle) * travel
    cameras = Cameras(320, 180, shot.focal, shot.rotation, center)
    seen = shot.positions[6, 2::5, 2:160:5].reshape(-1, 3)
    truth = (shot.positions - shot.center[:, None, None]) * shot.rotation[:, 2][:, None, None]
    truth = truth.sum(-1)
    frames, points, xy = [], [], []
    random = torch.Generator().manual_seed(0)
    for frame in range(len(cameras)):
        pixel, _ = cameras.project(frame, seen)
        inside = ((pixel >= 0) & (pixel < torch.tensor([320, 180]))).all(-1)
        frames.append(torch.full((int(inside.sum()),), frame))
        points.append(inside.nonzero()[:, 0])
        xy.append(pixel[inside] + 0.2 * torch.randn(int(inside.sum()), 2, generator=random))
    tracks = Tracks(torch.cat(frames), torch.cat(points), torch.cat(xy))
    return cameras, seen, tracks, truth.float()


def test_a_wrong_model_depth_does_not_guide_where_the_camera_tells_it() -> None:
    cameras, points, tracks, truth = _scene(1.0)
    wrong = truth * (1 + 0.3 * torch.sin(torch.linspace(0, 9, 320)))
    _, weight = guide.guide(cameras, points, tracks, wrong)
    # Left of the middle there are still tracks, and the camera travels.
    assert float(weight[:, 40:140, 40:120].max()) == 0
    # On the far right there is no track, so nothing tells but the model.
    assert float(weight[:, :, 250:].min()) == 1


def test_a_relative_depth_is_fitted_to_the_scene() -> None:
    cameras, points, tracks, truth = _scene(1.0)
    depth, _ = guide.guide(cameras, points, tracks, 0.25 * truth - 0.5)
    assert float((depth / truth - 1).abs()[:, :, :150].median()) < 0.02


def test_without_parallax_the_model_guides_everywhere() -> None:
    cameras, points, tracks, truth = _scene(0.001)
    _, weight = guide.guide(cameras, points, tracks, truth)
    assert float(weight.min()) == 1


def test_points_to_start_from_lie_at_the_depth_given() -> None:
    cameras, _, _, truth = _scene(0.0)
    points = guide.still_points(cameras, truth[6], radius=30.0)
    pixel, depth = cameras.project(6, points)
    assert float((points - cameras.center[6]).norm(dim=-1).median()) == pytest.approx(30.0)
    column, row = pixel.long().unbind(1)
    ratio = depth / truth[6][row, column]
    assert float(ratio.std() / ratio.mean()) < 1e-3
