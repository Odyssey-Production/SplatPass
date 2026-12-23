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


def test_the_band_vanishes_at_the_rim() -> None:
    known = torch.ones(200, 300, dtype=torch.bool)
    known[40:160, 60:240] = False
    known[180:184, 10:14] = False
    inside = settle._inside(known)
    assert inside[100, 60] < 0.2
    assert inside[100, 150] == 1
    assert inside[180:184, 10:14].max() == 0


def test_nothing_is_done_when_nothing_moves() -> None:
    one = torch.ones(2, 3)
    splats = Splats(one, torch.ones(2, 4), one, one[:, 0], one)
    cameras = Cameras(8, 8, 8.0, torch.eye(3)[None], torch.zeros(1, 3))
    assert settle.settle([], cameras, splats, torch.zeros(2, dtype=torch.bool)) is splats


@pytest.mark.gpu
def test_lumps_are_laid_back_on_the_scene(tmp_path) -> None:
    # A slow camera and a full training: else the noise of the flow marks much of the still ground.
    shot = make_shot(width=960, height=540, frames=96, device="cuda")
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(960, 540, shot.focal, shot.rotation, shot.center * SCALE)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    splats = train.train(images, cameras, points, steps=10_000)
    moving = motion.find_moving(images, cameras, splats, tmp_path)
    # Make lumps, as dust does: pull what moves a fifth of the way towards the middle camera.
    eye = cameras.center[48].to(splats.means)
    lumps = torch.where(moving[:, None], eye + (splats.means - eye) * 0.8, splats.means)
    trained = splats
    splats = Splats(lumps, splats.quats, splats.scales, splats.opacities, splats.colors)
    # Part of the lumps is not reported, as when dust is too slow to be seen moving.
    missed = moving & (torch.rand(len(splats), device="cuda") < 0.2)
    found = settle._stragglers(cameras, splats, moving & ~missed)
    # Judged on all that truly slides and draws, marked or not: what the step marks changes with
    # the training, and what draws nothing cannot be seen.
    xy = trained.means[:, :2] / SCALE
    slides = (xy - xy.new_tensor([0.3, 0.2])).norm(dim=-1) < 0.8
    nowhere = torch.zeros(540, 960, device="cuda")
    frames = range(0, 96, 8)
    drawn = sum(motion._weights(cameras, splats, frame, nowhere)[1] for frame in frames)
    shown = slides & (drawn > 1)
    left = shown & ~(moving & ~missed) & ~found
    others = int((found & ~moving).sum())
    print(f"stragglers: {int(left.sum())} of {int(shown.sum())} lumps left, {others} others")
    assert left.sum() < 0.05 * shown.sum()
    assert others < 0.05 * len(splats)
    settled = settle.settle(images, cameras, splats, moving & ~missed, steps=1000)

    frame = 32
    local = (shot.positions[frame] * SCALE - cameras.center[frame]) @ cameras.rotation[frame].T
    ground = shot.positions[frame]
    distance = (ground[..., :2] - ground.new_tensor([0.3, 0.2])).norm(dim=-1)
    under, away = distance < 0.7, distance > 1.3
    rim = (distance > 0.75) & (distance < 1.0)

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
    # Beside a near ridge the ground behind it is not seen, and the marked area changes with the
    # training: the error is compared with the best that carrying the true depth over it can do.
    marked = (moving & ~missed) | found
    share = render.draw(splats, cameras, frame, marked.float()[:, None])[0][..., 0]
    true = local[..., 2].float()
    known = settle._dilate((share > 0.1).float(), 9) == 0
    best = 1 / settle._fill(torch.where(known, 1 / true, 0.0), known)

    def error(depth: torch.Tensor, area: torch.Tensor) -> float:
        return float((depth / local[..., 2] - 1).abs()[area].median())

    lumps_depth = render.draw(splats, cameras, frame)[1]
    for name, area in (("disk", under), ("rim", rim)):
        left, reachable, bad = (error(d, area) for d in (after, best, lumps_depth))
        print(f"{name}: settled {left:.4f}, best {reachable:.4f}, lumps {bad:.4f}")
        assert left < reachable + 0.01
        assert left < bad / 2

    # Away from the disk, settle must not take still ground further from the truth than the
    # training had it. A pixel it brings closer is no harm, whether a splat of it moved or not.
    def relative(depth: torch.Tensor) -> torch.Tensor:
        return (depth / local[..., 2] - 1).abs()

    harmed = float((relative(after) - relative(original) > 0.01)[away].float().mean())
    print(f"harmed away {harmed:.4f}")
    assert harmed < 0.02
