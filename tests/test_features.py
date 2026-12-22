from collections.abc import Iterator

import numpy as np
import pytest
import torch

from splatpass import features
from synthetic import AREA_CENTER, AREA_RADIUS, make_shot, project

POINTS = 40


class FakeDetector:
    """Stands in for PopSift. A picture holds, in each pixel of its first row, one point seen."""

    def __enter__(self) -> "FakeDetector":
        return self

    def __exit__(self, *error: object) -> None:
        pass

    def extract(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen = np.round(gray[0] * 65535).astype(int)
        seen = seen[seen > 0] - 1
        descriptors = np.random.default_rng(0).normal(size=(1000, 128)).astype(np.float32)
        xy = np.stack([seen, np.full(len(seen), 0.5)], 1).astype(np.float32)
        return xy, 1000.0 - seen, descriptors[seen]


def _pictures(seen: list[list[int]]) -> Iterator[np.ndarray]:
    """One picture per frame that shows these points."""
    for points in seen:
        image = np.zeros((2, POINTS, 3), np.uint16)
        image[0, : len(points)] = np.array(points, np.uint16)[:, None] + 1
        yield image


def _tracks(seen: list[list[int]]) -> list[tuple[int, list[int]]]:
    """Point of the fake picture and frames of every track."""
    tracks, count = features.find_tracks(_pictures(seen), device="cpu")
    assert count == len(seen)
    found = []
    for point in range(int(tracks.point.max()) + 1):
        rows = tracks.point == point
        names = set(tracks.xy[rows, 0].tolist())
        assert len(names) == 1, "a track holds two different points"
        found.append((int(names.pop()), sorted(tracks.frame[rows].tolist())))
    return sorted(found)


@pytest.fixture(autouse=True)
def _fake(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if "gpu" not in request.keywords:
        monkeypatch.setattr(features, "PopSift", FakeDetector)
        monkeypatch.setattr(features, "CHUNK", 7)


def test_a_point_is_followed_through_its_frames() -> None:
    everything = list(range(20))
    seen = [everything, everything[:15], [*everything[:10], 30]]
    found = dict(_tracks(seen))
    assert sorted(found) == list(range(15))  # 30 and 15 to 19 are seen once only
    assert found[0] == [0, 1, 2]
    assert found[12] == [0, 1]


def test_a_point_lost_for_too_long_starts_a_new_track() -> None:
    hidden = [[1, 2]] * features.MATCH_SPAN
    found = _tracks([[0, 1], [0, 1], *hidden, [0, 1], [0, 1]])
    last = len(hidden) + 3
    assert [frames for point, frames in found if point == 0] == [[0, 1], [last - 1, last]]


def test_a_track_with_two_features_in_one_frame_is_dropped() -> None:
    frame = np.array([0, 1, 1, 1, 2])
    rows, point = features._chain(frame, np.array([0, 0, 3]), np.array([1, 2, 4]))
    assert rows.tolist() == [3, 4]
    assert point.tolist() == [0, 0]


def test_every_frame_keeps_its_longest_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features, "TRACKS_PER_FRAME", 2)
    early, late = [0, 1, 2, 3], [20, 21, 22]
    found = dict(_tracks([early, early, early, late, late]))
    assert sorted(found) == [0, 1, 20, 21]


def test_look_alike_points_are_not_matched() -> None:
    descriptors = torch.eye(4)[:2]
    first, _ = features._match(descriptors[:1], descriptors[[0, 0]])
    assert len(first) == 0


def test_frames_with_nothing_to_follow_are_refused() -> None:
    with pytest.raises(ValueError, match="no point can be followed"):
        features.find_tracks(_pictures([[0, 1], [2, 3]]), device="cpu")


@pytest.mark.gpu
def test_tracks_of_the_synthetic_shot_follow_the_ground() -> None:
    shot = make_shot(width=960, height=540, frames=16, device="cuda")
    images = (shot.images * 65535).round().cpu().numpy().astype(np.uint16)
    tracks, count = features.find_tracks(iter(images))
    assert count == 16
    column, row = tracks.xy.long().unbind(1)
    # The ground under the first sighting of each point, then seen from the other frames.
    first = torch.full((int(tracks.point.max()) + 1,), len(tracks.point), device="cuda")
    rows = torch.arange(len(tracks.point), device="cuda")
    first.scatter_reduce_(0, tracks.point, rows, "amin")
    ground = shot.positions[tracks.frame, row, column][first][tracks.point]
    # Features near the sliding disk hold some of its texture: they are left out of the measure.
    area = torch.tensor(AREA_CENTER).to(ground)
    still = (ground[:, :2] - area).norm(dim=1) > AREA_RADIUS + 0.4
    errors = []
    for frame in range(count):
        chosen = (tracks.frame == frame) & still
        expected = project(shot, frame, ground[chosen])
        errors.append((expected - tracks.xy[chosen]).norm(dim=1))
    errors = torch.cat(errors)
    lengths = tracks.point.bincount()
    assert len(lengths) > 500
    assert lengths.float().median() >= 4
    # The ground is read at the nearest pixel, which alone gives up to 0.7 px of error.
    assert errors.median() < 0.8
    assert (errors < 3).float().mean() > 0.9
