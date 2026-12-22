import numpy as np
import pytest
import torch

from splatpass import motion, render, settle, train
from splatpass.scene import Cameras, Splats
from synthetic import make_shot

SCALE = 7.5


def test_a_flat_slope_is_carried_across_a_hole() -> None:
    y, x = torch.meshgrid(torch.arange(96.0), torch.arange(128.0), indexing="ij")
    slope = 1 + 0.002 * x + 0.004 * y
    known = torch.ones_like(slope, dtype=torch.bool)
    known[30:70, 40:100] = False
    filled = settle._fill(torch.where(known, slope, 0.0), known)
    assert torch.equal(filled[known], slope[known])
    assert (filled / slope - 1).abs().max() < 0.01


def test_nothing_is_done_when_nothing_moves() -> None:
    one = torch.ones(2, 3)
    splats = Splats(one, torch.ones(2, 4), one, one[:, 0], one)
    cameras = Cameras(8, 8, 8.0, torch.eye(3)[None], torch.zeros(1, 3))
    assert settle.settle([], cameras, splats, torch.zeros(2, dtype=torch.bool)) is splats


@pytest.mark.gpu
def test_lumps_are_laid_back_on_the_scene() -> None:
    shot = make_shot(width=480, height=270, frames=24, device="cuda")
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(480, 270, shot.focal, shot.rotation, shot.center * SCALE)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    splats = train.train(images, cameras, points, steps=2000)
    moving = motion.find_moving(images, cameras, splats)
    # Make lumps, as dust does: pull what moves a fifth of the way towards the middle camera.
    eye = cameras.center[12].to(splats.means)
    lumps = torch.where(moving[:, None], eye + (splats.means - eye) * 0.8, splats.means)
    trained = splats
    splats = Splats(lumps, splats.quats, splats.scales, splats.opacities, splats.colors)
    settled = settle.settle(images, cameras, splats, moving, steps=1000)

    frame = 8
    local = (shot.positions[frame] * SCALE - cameras.center[frame]) @ cameras.rotation[frame].T
    ground = shot.positions[frame]
    distance = (ground[..., :2] - ground.new_tensor([0.3, 0.2])).norm(dim=-1)
    under, away = distance < 0.7, distance > 1.3

    def depth_error(cloud: Splats) -> tuple[float, float, torch.Tensor]:
        depth = render.draw(cloud, cameras, frame)[1]
        error = (depth / local[..., 2] - 1).abs()
        return float(error[under].median()), float(error[away].median()), depth

    _, _, original = depth_error(trained)
    before_under, before_away, _ = depth_error(splats)
    after_under, after_away, after = depth_error(settled)
    print(
        f"under {before_under:.4f} -> {after_under:.4f}, away {before_away:.4f} -> {after_away:.4f}"
    )
    assert before_under > 0.1
    # Nothing is seen under the disk: the depth is carried across a ground that waves by several
    # percent, so it cannot come back exactly.
    assert after_under < 0.06
    assert after_away < before_away * 1.1
    # Away from the disk the depth is that of the training, before the lumps were made.
    unchanged = float(((after / original - 1).abs()[away] < 0.01).float().mean())
    print(f"unchanged away {unchanged:.4f}")
    assert unchanged > 0.95
