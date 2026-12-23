import torch

from splatpass import settle
from splatpass.scene import Cameras, Splats

WIDTH, HEIGHT, FRAMES = 64, 32, 8


def test_only_what_has_known_scenery_behind_is_settled(monkeypatch) -> None:
    """Three splats carried to depth 10: the place of the first is free in the second half of the
    shot, the place of the second never is, as water, and the third is behind a nearer thing."""
    cameras = Cameras(WIDTH, HEIGHT, 64.0, torch.eye(3).repeat(FRAMES, 1, 1), torch.zeros(8, 3))
    means = torch.tensor([[-1.8, 0.0, 5.0], [0.2, 0.0, 5.0], [-1.8, 0.8, 5.0]])
    splats = Splats(means, torch.ones(3, 4), torch.ones(3, 3), torch.ones(3), torch.ones(3, 3))

    def draw(_, __, frame, values=None):
        share = torch.zeros(HEIGHT, WIDTH, 1)
        if frame < FRAMES // 2:
            share[:, :24] = 1
        share[:, 24:] = 1
        depth = torch.full((HEIGHT, WIDTH), 10.0)
        depth[24:] = 4.0
        return share, depth

    monkeypatch.setattr(settle, "draw", draw)
    anchor = settle._Anchor(
        torch.ones(3, dtype=torch.bool),
        torch.zeros(3, 3),
        torch.tensor([0.0, 0.0, 1.0]).repeat(3, 1),
        torch.full((3,), 10.0),
        torch.zeros(3),
    )
    moving = torch.ones(3, dtype=torch.bool)
    assert settle._backed(cameras, splats, anchor, moving).tolist() == [True, False, False]
