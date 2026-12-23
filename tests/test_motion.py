import numpy as np
import pytest
import torch

from splatpass import motion, render, train
from splatpass.popsift import cache_folder
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat
from synthetic import SyntheticShot, make_shot

SCALE = 7.5


def _depth(shot: SyntheticShot, frame: int) -> torch.Tensor:
    return ((shot.positions[frame] - shot.center[frame]) @ shot.rotation[frame].T)[..., 2].float()


def _pictures(shot: SyntheticShot) -> list[np.ndarray]:
    return [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]


@pytest.fixture(params=[False, True], ids=["slide", "still"])
def measured(request, tmp_path, monkeypatch):
    """The step on the synthetic shot, with the exact depth in place of the one of the splats."""
    shot = make_shot(width=640, height=360, frames=12, still=request.param)
    cameras = Cameras(640, 360, shot.focal, shot.rotation.float(), shot.center.float())
    points = shot.positions[6].reshape(-1, 3)[::97].float()
    splats = Splats(points, None, None, None, None)

    def draw(splats, cameras, frame, values=None):
        depth = _depth(shot, frame)
        return None, depth, torch.ones_like(depth), {}

    def weights(cameras, splats, frame, region):
        # The points are the surface itself, one pixel each.
        pixel, far = cameras.project(frame, splats.means)
        column, row = pixel.floor().long().unbind(1)
        seen = (far > 0) & (column >= 0) & (column < 640) & (row >= 0) & (row < 360)
        return (region[row.clamp(0, 359), column.clamp(0, 639)] & seen).float(), seen.float()

    monkeypatch.setattr(motion, "draw", draw)
    monkeypatch.setattr(motion, "_weights", weights)
    moving = motion.find_moving(_pictures(shot), cameras, splats, tmp_path)
    frames = [torch.load(motion.frame_file(tmp_path, i), weights_only=True) for i in range(12)]
    return request.param, shot, cameras, points, moving, frames  # one tuple per case


def test_the_region_and_the_own_motion_of_the_slide(measured) -> None:
    still, shot, _, points, moving, frames = measured
    for frame in frames:
        assert frame["known"].float().mean() > 0.9
        assert not frame["own"][~frame["known"]].any()
    if still:
        share = [float(f["region"].float().mean()) for f in frames]
        print(f"region at most {max(share):.4f}, splats {float(moving.float().mean()):.4f}")
        assert max(share) < 0.02
        assert moving.float().mean() < 0.005
        return
    overlap, inside, outside = [], [], []
    for number, frame in enumerate(frames):
        truth, region, own = shot.moving[number], frame["region"], frame["own"].float()
        overlap.append(float((truth & region).sum() / (truth | region).sum()))
        # Away from the border of the picture and from the rim of the slide.
        middle = torch.zeros_like(truth)
        middle[20:-20, 20:-20] = True
        rim = torch.nn.functional.max_pool2d(truth[None].float(), 21, 1, 10)[0] > 0
        core = -torch.nn.functional.max_pool2d(-truth[None].float(), 21, 1, 10)[0] > 0
        error = (own - shot.motion[number].float()).norm(dim=-1)
        inside.append(float(error[core & middle].median()))
        outside.append(float(own.norm(dim=-1)[~rim & middle].median()))
    print(f"overlap {min(overlap):.3f}, inside {max(inside):.3f}, outside {max(outside):.3f}")
    assert min(overlap) > 0.7
    assert max(inside) < 0.2 and max(outside) < 0.1
    truth = (points[:, :2] - points.new_tensor([0.3, 0.2])).norm(dim=-1)
    found = float(moving[truth < 0.6].float().mean())
    wrong = float(moving[truth > 1.1].float().mean())
    print(f"splats found {found:.3f}, wrong {wrong:.3f}")
    assert found > 0.9 and wrong < 0.03


def test_specks_are_dropped_and_areas_grown() -> None:
    speed = torch.zeros(200, 300)
    speed[:] = 0.01
    speed[50:80, 50:90] = 1.0
    speed[150:153, 200:203] = 1.0
    region = motion._region(speed)
    assert region[50:80, 50:90].all() and region[49, 60] and not region[47, 60]
    assert not region[140:170, 190:220].any()


@pytest.mark.gpu
def test_a_lump_in_the_region_a_third_of_the_time_moves() -> None:
    compile_gsplat(cache_folder())
    cameras = Cameras(64, 48, 50.0, torch.eye(3).repeat(9, 1, 1), torch.zeros(9, 3))
    # A lump on the left, another on the right.
    means = torch.tensor([[-0.6, 0.0, 2.0], [0.6, 0.0, 2.0]], device="cuda")
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(2, 1)
    scales, opacities = torch.full((2, 3), 0.1).cuda(), torch.full((2,), 0.9).cuda()
    splats = Splats(means, quats, scales, opacities, torch.ones(2, 3).cuda())
    taken, seen = torch.zeros(2).cuda(), torch.zeros(2).cuda()
    for frame in range(9):
        region = torch.zeros(48, 64, dtype=torch.bool, device="cuda")
        region[:, :32] = frame < 3
        inside, total = motion._weights(cameras, splats, frame, region)
        taken, seen = taken + inside, seen + total
    assert (taken > motion.SHARE * seen).tolist() == [True, False]


def _find(still: bool, folder) -> tuple[float, float]:
    """Share of the moving pixels that are marked, and share of the still pixels."""
    shot = make_shot(width=960, height=540, frames=24, device="cuda", still=still)
    images = _pictures(shot)
    cameras = Cameras(960, 540, shot.focal, shot.rotation, shot.center * SCALE)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    # On a smaller picture or with less training, the noise of a still scene joins into areas.
    splats = train.train(images, cameras, points, steps=10_000)
    moving = motion.find_moving(images, cameras, splats, folder)
    frame = 12
    flags = moving.float()[:, None].repeat(1, 3)
    marked = render.draw(splats, cameras, frame, flags)[0][..., 0] > 0.5
    truth = shot.moving[frame]
    ground = shot.positions[frame]
    # The rim of the moving disk is left out: splats straddle it.
    distance = (ground[..., :2] - ground.new_tensor([0.3, 0.2])).norm(dim=-1)
    inner, outer = truth & (distance < 0.55), ~truth & (distance > 1.15)
    found = float(marked[inner].float().mean()) if not still else 0.0
    wrong = float(marked[outer if not still else ~truth].float().mean())
    print(f"found {found:.4f}, wrong {wrong:.4f}")
    return found, wrong


@pytest.mark.gpu
def test_what_slides_on_a_still_scene_is_marked(tmp_path) -> None:
    found, wrong = _find(still=False, folder=tmp_path)
    assert found > 0.9
    assert wrong < 0.07


@pytest.mark.gpu
def test_little_is_marked_when_nothing_moves(tmp_path) -> None:
    _, wrong = _find(still=True, folder=tmp_path)
    assert wrong < 0.05
