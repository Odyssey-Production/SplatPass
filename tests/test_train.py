import numpy as np
import pytest
import torch

from splatpass import render, train
from splatpass.scene import Cameras
from synthetic import make_shot

SCALE = 7.5
"""The synthetic ground is about 4 units away; the solve places scenes about 30 away."""


def _scene(width: int, height: int, frames: int, device: str):
    shot = make_shot(width=width, height=height, frames=frames, device=device)
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(width, height, shot.focal, shot.rotation, shot.center * SCALE)
    return shot, images, cameras


def test_splats_start_on_the_points_with_their_colour() -> None:
    shot, images, cameras = _scene(96, 54, 3, "cpu")
    points = shot.positions[1, 5::10, 5::10].reshape(-1, 3) * SCALE
    frames = torch.from_numpy(np.stack([(image >> 8).astype(np.uint8) for image in images]))
    params = train._initial_splats(frames, cameras, points, 200)
    assert len(params["means"]) == 200
    torch.testing.assert_close(params["means"][: len(points)], points.float())
    colors = params["colors"][: len(points)].sigmoid()
    expected = frames[1, 5::10, 5::10].reshape(-1, 3) / 255
    assert (colors - expected.clamp(0.02, 0.98)).abs().mean() < 0.02


def test_frames_must_match_the_cameras() -> None:
    _, images, cameras = _scene(96, 54, 3, "cpu")
    with pytest.raises(ValueError, match="2 frames for 3 cameras"):
        train.train(images[:2], cameras, torch.zeros(10, 3))


@pytest.mark.gpu
def test_the_splats_give_back_the_synthetic_shot() -> None:
    shot, images, cameras = _scene(320, 180, 12, "cuda")
    random = torch.Generator().manual_seed(0)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    points = seen[torch.randperm(len(seen), generator=random)[:2000]].cuda()
    splats = train.train(images, cameras, points, steps=2000)
    assert not any(value.requires_grad for value in vars(splats).values())
    longest, middle, _ = splats.scales.sort(dim=1, descending=True).values.unbind(1)
    assert (longest / middle).max() <= train.MAX_AXIS_RATIO * 1.001
    frame = 6
    color, depth, alpha, _ = render.draw(splats, cameras, frame)
    still = ~shot.moving[frame] & (alpha > 0.9)
    assert still.float().mean() > 0.7
    assert (color - shot.images[frame]).abs()[still].mean() < 0.03
    local = (shot.positions[frame] * SCALE - cameras.center[frame]) @ cameras.rotation[frame].T
    error = (depth / local[..., 2] - 1).abs()[still]
    assert error.median() < 0.01
