import pytest
import torch

from sightings import FOCAL, HEIGHT, WIDTH, ground_points, see
from splatpass import bundle
from splatpass.bundle import State, adjust, rotation_from_vector
from splatpass.scene import Tracks
from synthetic import camera_path


def test_adjust_finds_the_lens_again_from_a_rough_guess() -> None:
    rotation, center = camera_path(8)
    tracks, points = see(rotation, center, ground_points(300), noise=0.5, wrong=0.05)
    half = torch.tensor([WIDTH / 2, HEIGHT / 2], dtype=torch.float64)
    tracks = Tracks(tracks.frame, tracks.point, tracks.xy - half)
    random = torch.Generator().manual_seed(2)

    def shaken(values: torch.Tensor, amount: float) -> torch.Tensor:
        return values + amount * torch.randn(values.shape, dtype=values.dtype, generator=random)

    turn = rotation_from_vector(shaken(torch.zeros(8, 3, dtype=torch.float64), 0.02))
    guess = State(
        turn @ rotation,
        shaken(center, 0.1),
        torch.tensor(1.15 * FOCAL, dtype=torch.float64),
        shaken(points, 0.1),
    )
    state, tracks = adjust(guess, tracks, (50.0, 5.0, 1.0), 30)
    error, depth = state.errors(tracks)
    assert error.median() < 1.0
    assert (depth > 0).float().mean() > 0.99  # a wrong match can put its point behind
    assert abs(float(state.focal) / FOCAL - 1) < 0.01


def test_adjust_stops_when_no_step_lowers_the_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    rotation, center = camera_path(8)
    tracks, points = see(rotation, center, ground_points(100))
    half = torch.tensor([WIDTH / 2, HEIGHT / 2], dtype=torch.float64)
    tracks = Tracks(tracks.frame, tracks.point, tracks.xy - half)
    trials = []
    step = bundle._damped_step
    monkeypatch.setattr(bundle, "_damped_step", lambda *args: trials.append(1) or step(*args))
    truth = State(rotation, center, torch.tensor(FOCAL, dtype=torch.float64), points)
    adjust(truth, tracks, (1.0,), 300, tolerance=1e-9)
    assert len(trials) <= 40  # 2400 when only a small gain at a low damping could end it


def test_rotation_from_vector_is_a_turn_by_its_length() -> None:
    quarter = rotation_from_vector(torch.tensor([[0.0, 0.0, torch.pi / 2]], dtype=torch.float64))
    expected = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
    assert torch.allclose(quarter[0], expected, atol=1e-12)
