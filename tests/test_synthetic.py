import torch
from torch import Tensor

from synthetic import VELOCITY, SyntheticShot, height_at, make_shot, project


def _color_at(image: Tensor, pixels: Tensor) -> Tensor:
    height, width = image.shape[:2]
    grid = pixels / torch.tensor([width, height], dtype=pixels.dtype) * 2 - 1
    sampled = torch.nn.functional.grid_sample(
        image.permute(2, 0, 1)[None], grid[None, None].float(), align_corners=False
    )
    return sampled[0, :, 0].T


def _error_in_next_frame(shot: SyntheticShot, chosen: Tensor, points: Tensor) -> float:
    pixels = project(shot, 1, points)
    height, width = shot.images.shape[1:3]
    inside = ((pixels > 1) & (pixels < torch.tensor([width - 1, height - 1]))).all(-1)
    seen = _color_at(shot.images[1], pixels[inside])
    return (seen - shot.images[0][chosen][inside]).abs().mean(-1).median().item()


def test_positions_project_back_on_their_pixels() -> None:
    shot = make_shot(160, 90, frames=3)
    pixels = project(shot, 2, shot.positions[2])
    y, x = torch.meshgrid(torch.arange(90) + 0.5, torch.arange(160) + 0.5, indexing="ij")
    assert torch.allclose(pixels, torch.stack([x, y], -1).double(), atol=1e-6)
    ground = height_at(shot.positions[..., 0], shot.positions[..., 1])
    assert (shot.positions[..., 2] - ground).abs().max() < 1e-6


def test_motion_is_zero_outside_the_moving_area() -> None:
    shot = make_shot(160, 90, frames=2)
    assert 0.02 < shot.moving.float().mean() < 0.5
    assert shot.motion[~shot.moving].abs().max() == 0
    assert shot.motion[shot.moving].norm(dim=-1).median() > 0.5


def test_next_frame_agrees_with_the_known_camera_and_motion() -> None:
    shot = make_shot(320, 180, frames=2)
    still = ~shot.moving[0]
    assert _error_in_next_frame(shot, still, shot.positions[0][still]) < 0.02

    moving = shot.moving[0]
    points = shot.positions[0][moving]
    after = points.clone()
    after[:, 0] += VELOCITY[0]
    after[:, 1] += VELOCITY[1]
    after[:, 2] = height_at(after[:, 0], after[:, 1])
    moved = _error_in_next_frame(shot, moving, after)
    assert moved < 0.02
    assert _error_in_next_frame(shot, moving, points) > 3 * moved
