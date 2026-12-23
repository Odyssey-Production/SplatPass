import functools

import pytest
import torch

from splatpass import guide, train
from splatpass.scene import Cameras, Tracks
from synthetic import _cast, camera_path


@functools.cache
def _shot() -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lens, rotations, centres and seen world points of a synthetic shot of 320 x 180."""
    focal = 1.1 * 320
    rotation, center = camera_path(12, "cpu")
    y, x = torch.meshgrid(
        torch.arange(180, dtype=torch.float64) + 0.5,
        torch.arange(320, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    rays = torch.stack([(x - 160) / focal, (y - 90) / focal, torch.ones_like(x)], -1)
    positions = torch.stack(
        [_cast(at, rays @ turn) for turn, at in zip(rotation, center, strict=True)]
    )
    return focal, rotation, center, positions


@functools.cache
def _scene(travel: float) -> tuple[Cameras, torch.Tensor, Tracks, torch.Tensor]:
    """A still synthetic shot, points on its left half, and its true depth.

    The camera path is shrunk by `travel` towards its middle: 0 is a camera that stays in place.
    """
    focal, rotation, centers, positions = _shot()
    middle = centers[6]
    cameras = Cameras(320, 180, focal, rotation, middle + (centers - middle) * travel)
    seen = positions[6, 2::5, 2:160:5].reshape(-1, 3)
    truth = (positions - centers[:, None, None]) * rotation[:, 2][:, None, None]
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
    assert float(weight[:, 40:140, 40:120].max()) < guide.FLOOR + 0.1
    # On the far right there is no track, so nothing tells but the model.
    assert float(weight[:, :, 250:].min()) > 0.99


def test_a_relative_depth_is_fitted_to_the_scene() -> None:
    cameras, points, tracks, truth = _scene(1.0)
    depth, _ = guide.guide(cameras, points, tracks, 0.25 * truth - 0.5)
    assert float((depth / truth - 1).abs()[:, :, :150].median()) < 0.02


def test_without_parallax_the_model_guides_everywhere() -> None:
    cameras, points, tracks, truth = _scene(0.001)
    _, weight = guide.guide(cameras, points, tracks, truth)
    assert float(weight.min()) == pytest.approx(1)


def test_points_to_start_from_lie_at_the_depth_given() -> None:
    cameras, _, _, truth = _scene(0.0)
    points = guide.still_points(cameras, truth[6], radius=30.0)
    pixel, depth = cameras.project(6, points)
    assert float((points - cameras.center[6]).norm(dim=-1).median()) == pytest.approx(30.0)
    column, row = pixel.long().unbind(1)
    ratio = depth / truth[6][row, column]
    assert float(ratio.std() / ratio.mean()) < 1e-3


def _tracks(shift: float, moving: float) -> Tracks:
    """100 points over 40 frames: the picture slides by `shift` pixels a frame, and a share of the
    points moves on its own."""
    random = torch.Generator().manual_seed(0)
    start = torch.rand(100, 2, generator=random) * 1000
    frame = torch.arange(40).repeat_interleave(100)
    point = torch.arange(100).repeat(40)
    xy = start[point] + frame[:, None] * torch.tensor([shift, 0.0])
    own = point < int(100 * moving)
    xy = xy + torch.where(own[:, None], frame[:, None] * 3.0, 0.0)
    return Tracks(frame, point, xy + 0.1 * torch.randn(len(xy), 2, generator=random))


def test_a_camera_stays_in_place_even_when_much_of_the_picture_moves() -> None:
    assert guide.stays_in_place(_tracks(0.0, 0.0), 40, 1920, 1080)
    assert guide.stays_in_place(_tracks(0.0, 0.6), 40, 1920, 1080)


def test_a_camera_that_turns_does_not_stay_in_place() -> None:
    # 20 degrees over the shot, with a lens of 1100 px: 10 px a frame.
    assert not guide.stays_in_place(_tracks(10.0, 0.0), 40, 1920, 1080)


def test_a_still_camera_gets_one_scale_though_most_of_the_picture_moves() -> None:
    truth = (5 + torch.rand(1080 // 8, 1920 // 8) * 20).repeat(40, 1, 1)
    scales = torch.linspace(0.8, 1.3, 40)
    scales[20] = 1.0
    tracks = _tracks(0.0, 0.6)
    moved = truth.clone()
    # What moves changes depth everywhere but around the still points.
    still = tracks.xy[tracks.point >= 60]
    keep = torch.zeros(truth.shape[1:], dtype=torch.bool)
    column, row = (still / 8).long().unbind(1)
    keep[row.clamp(0, 134), column.clamp(0, 239)] = True
    moved[:, ~keep] *= torch.linspace(1.0, 3.0, 40)[:, None]
    depth = guide.still_depth(moved * scales[:, None, None], tracks, 1920, 1080)
    assert float((depth[:, keep] / truth[:, keep] - 1).abs().median()) < 0.01


def test_the_depth_loss_pulls_the_right_way_and_only_where_weighted() -> None:
    depth = torch.full((8, 8), 2.0, requires_grad=True)
    target, weight = torch.full((4, 4), 4.0), torch.zeros(4, 4)
    weight[:, 2:] = 1
    train._depth_loss(depth, torch.ones(8, 8), target, weight).backward()
    assert depth.grad is not None
    # Too near: the loss falls when the depth grows.
    assert float(depth.grad[:, 6:].max()) < 0
    assert float(depth.grad[:, :2].abs().max()) == 0


def test_the_depth_is_brought_onto_the_tracks_near_each_pixel() -> None:
    """A model that is off on one side only, which one scale and shift cannot mend."""
    cameras, points, tracks, truth = _scene(1.0)
    wrong = truth.clone()
    wrong[:, :, :80] *= 1.2
    depth, _ = guide.guide(cameras, points, tracks, wrong)
    assert float((depth / truth - 1).abs()[:, 40:140, 20:60].median()) < 0.05


def test_a_track_does_not_correct_across_a_depth_edge() -> None:
    """Tracks on a near wall the model has wrong, in front of a far one where there is no track."""
    cameras, points, tracks, truth = _scene(1.0)
    depth = truth.clone()
    depth[:, :, :160] *= 1.2
    depth[:, :, 200:] = truth.max() * 8
    found, _ = guide.guide(cameras, points, tracks, depth)
    # In the middle frame the tracks are all on the left half.
    plain = found[6, :, 200:] / depth[6, :, 200:]
    # The far wall keeps one ratio to the model, that of the fit: no correction, near the edge too.
    assert float(plain.std() / plain.mean()) < 0.01


def test_the_tracks_correct_nothing_in_the_sky() -> None:
    cameras, points, tracks, truth = _scene(1.0)
    sky = torch.zeros_like(truth)
    sky[:, :60] = 1
    # A model that is off everywhere, so that the tracks have something to correct.
    wrong = truth.clone()
    wrong[:, :, :80] *= 1.2
    with_sky = guide.guide(cameras, points, tracks, wrong, sky)[0]
    fitted = guide.guide(cameras, points, tracks, wrong, torch.ones_like(truth))[0]
    torch.testing.assert_close(with_sky[:, :60], fitted[:, :60])
    assert float((with_sky / fitted - 1).abs()[:, 60:].max()) > 0.01


def test_a_fast_camera_gets_a_shorter_window() -> None:
    assert guide._window(_tracks(0.0, 0.0), 15.0) == guide.WINDOW
    assert guide._window(_tracks(6.0, 0.0), 15.0) == 3
    assert guide._window(_tracks(40.0, 0.0), 15.0) == 1


def test_the_depth_loss_asks_for_the_shape_but_not_on_the_sky() -> None:
    target = torch.full((40, 40), 5.0)
    drawn, weight = torch.ones_like(target), torch.ones_like(target)
    bumps = target * (1 + 0.05 * (torch.arange(40) % 8 < 4))
    ground, sky = torch.zeros_like(target), torch.ones_like(target)

    def loss(depth: torch.Tensor, sky: torch.Tensor) -> float:
        return float(train._depth_loss(depth, drawn, target, weight, sky))

    assert loss(target, ground) == 0
    # Where the model sees sky, only the distance counts, not the slope.
    assert loss(bumps, ground) > 2 * loss(bumps, sky) > 0


def test_the_slope_is_read_at_the_same_size_of_picture_at_any_resolution() -> None:
    """Bumps of a size in pixels at 1080p cost the same when the picture is twice as large."""

    def loss(scale: int) -> float:
        x = torch.arange(960 * scale) // scale
        target = torch.full((540 * scale, 960 * scale), 5.0)
        bumps = target * (1 + 0.05 * (x % 16 < 8))
        ones = torch.ones_like(target)
        return float(train._depth_loss(bumps, ones, target, ones))

    assert loss(2) == pytest.approx(loss(1), rel=0.05)


def test_a_small_patch_without_tracks_keeps_the_full_weight() -> None:
    """As under a person who walks: too small to outlast a blur of the weights."""
    cameras, points, tracks, truth = _scene(1.0)
    # No track within 28 px of this pixel; the weight is read from the tracks up to 12 px away.
    kept = (tracks.xy - torch.tensor([90.0, 90.0])).norm(dim=-1) > 28
    holed = Tracks(tracks.frame[kept], tracks.point[kept], tracks.xy[kept])
    _, weight = guide.guide(cameras, points, holed, truth)
    assert float(weight[6, 90, 90]) > 0.99
    assert float(weight[6, 90, 40]) < guide.FLOOR + 0.1
