"""Points followed through the shot: SIFT features, matched between near frames and chained."""

import logging
from collections import deque
from collections.abc import Iterable

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from splatpass.popsift import PopSift
from splatpass.scene import Tracks

log = logging.getLogger(__name__)

MAX_FEATURES = 8192
"""Features kept per frame, the largest ones: they are the ones found again most often."""
MATCH_SPAN = 10
"""A frame is matched with this many frames before it."""
MAX_RATIO = 0.8
"""A match is kept when it is this much closer than the second best one (Lowe's ratio test)."""
MAX_DISTANCE = 0.7
"""Largest distance between the unit descriptors of a match."""
TRACKS_PER_FRAME = 1000
"""The longest tracks of each frame are kept, so that no part of the shot is left without."""
CHUNK = 4096
"""Features compared at once: all at once can fill the memory of the GPU."""
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32) / 65535
"""BT.709 grey from 16 bit RGB, as values from 0 to 1."""


def find_tracks(frames: Iterable[np.ndarray], device: str = "cuda") -> tuple[Tracks, int]:
    """Follow points through a shot.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, in order.
        device: Where the matching runs and where the tracks are returned.

    Returns:
        The tracks, each point seen in at least two frames, and the number of frames.

    Raises:
        ValueError: No point can be followed from a frame to another.
        RuntimeError: PopSift cannot be compiled or failed.
    """
    recent: deque[tuple[int, Tensor]] = deque(maxlen=MATCH_SPAN)
    positions: list[np.ndarray] = []
    links = [np.empty((2, 0), np.int64)]
    total = 0
    with PopSift() as detector:
        for image in frames:
            xy, scale, descriptors = detector.extract(image.astype(np.float32) @ LUMA)
            largest = np.argsort(-scale, kind="stable")[:MAX_FEATURES]
            current = torch.from_numpy(descriptors[largest]).to(device)
            current = torch.nn.functional.normalize(current, dim=1)
            for start, earlier in recent:
                first, second = _match(earlier, current)
                links.append(torch.stack([first + start, second + total]).cpu().numpy())
            recent.append((total, current))
            positions.append(xy[largest])
            total += len(largest)
    count = len(positions)
    frame = np.repeat(np.arange(count), [len(xy) for xy in positions])
    rows, point = _chain(frame, *np.concatenate(links, axis=1))
    if not len(rows):
        raise ValueError(
            f"no point can be followed between the {count} frames: a shot of at least two frames "
            "with some texture is needed"
        )
    xy = np.concatenate(positions)[rows]
    log.info("features: %d frames, %d points, %d sightings", count, point.max() + 1, len(rows))
    tracks = Tracks(*(torch.from_numpy(a).to(device) for a in (frame[rows], point, xy)))
    return tracks, count


def _match(first: Tensor, second: Tensor) -> tuple[Tensor, Tensor]:
    """Pairs of rows of two sets of unit descriptors that are each other's clear best match."""
    if len(first) == 0 or len(second) < 2:
        empty = torch.zeros(0, dtype=torch.long, device=first.device)
        return empty, empty
    values, indices = [], []
    back_value = torch.full((len(second),), -2.0, device=first.device)
    back = torch.zeros(len(second), dtype=torch.long, device=first.device)
    for start in range(0, len(first), CHUNK):
        similarity = first[start : start + CHUNK] @ second.T
        best = similarity.topk(2, dim=1)
        values.append(best.values)
        indices.append(best.indices[:, 0])
        value, row = similarity.max(dim=0)
        back = torch.where(value > back_value, row + start, back)
        back_value = torch.maximum(value, back_value)
    distance = (2 - 2 * torch.cat(values)).clamp_min(0).sqrt()
    nearest = torch.cat(indices)
    rows = torch.arange(len(first), device=first.device)
    keep = distance[:, 0] < MAX_RATIO * distance[:, 1]
    keep &= (distance[:, 0] < MAX_DISTANCE) & (back[nearest] == rows)
    return rows[keep], nearest[keep]


def _chain(frame: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
    """Join matches into tracks and keep the longest of each frame.

    Args:
        frame: Frame of every feature, in increasing order.
        first: One feature of every match.
        second: The other feature of every match.

    Returns:
        The features that are kept, and the number of the track of each, from 0 without holes.
    """
    size = len(frame)
    graph = coo_matrix((np.ones(len(first), np.int8), (first, second)), (size, size))
    _, track = connected_components(graph, directed=False)
    length = np.bincount(track)
    # A track that holds two features of one frame has a wrong match somewhere.
    order = np.lexsort((frame, track))
    twice = (np.diff(track[order]) == 0) & (np.diff(frame[order]) == 0)
    length[track[order][1:][twice]] = 0
    rows = np.flatnonzero(length[track] >= 2)
    ranked = rows[np.lexsort((track[rows], -length[track[rows]], frame[rows]))]
    rank = np.arange(len(ranked)) - np.searchsorted(frame[ranked], frame[ranked])
    chosen = track[ranked[rank < TRACKS_PER_FRAME]]
    rows = rows[np.isin(track[rows], chosen)]
    return rows, np.unique(track[rows], return_inverse=True)[1]
