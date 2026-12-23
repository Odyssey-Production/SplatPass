import logging
import re

import numpy as np
import OpenEXR
import pytest
import torch
from torch.nn.functional import normalize

from splatpass import export, train
from splatpass.media import Shot
from splatpass.scene import Cameras, Splats
from synthetic import SyntheticShot, _cast, make_shot, project

SIZE = (320, 180)


def _channels(path, name: str) -> tuple[dict, dict]:
    with OpenEXR.File(str(path), separate_channels=True) as file:
        header = dict(file.header())
        channels = {
            key.removeprefix(f"{name}."): value.pixels.copy()
            for key, value in file.channels().items()
        }
    return header, channels


def _truth(shot: SyntheticShot, frame: int) -> torch.Tensor:
    local = (shot.positions[frame] - shot.center[frame]) @ shot.rotation[frame].T
    return local[..., 2].float()


@pytest.fixture
def exact(monkeypatch):
    """A synthetic shot, and `draw` answering with its true depth: no GPU, no splats."""
    shot = make_shot(width=SIZE[0], height=SIZE[1], frames=8)
    hole = torch.zeros(SIZE[1], SIZE[0], dtype=torch.bool)
    hole[:20, :30] = True

    def draw(splats, cameras, frame, values=None):
        alpha = torch.where(hole, 0.0, 1.0)
        image = torch.tensor([0.0, 0.0, 2.0]).expand(SIZE[1], SIZE[0], 3) * alpha[..., None]
        return image, _truth(shot, frame) * alpha, alpha, {}

    monkeypatch.setattr(export, "draw", draw)
    monkeypatch.setattr(export, "compile_gsplat", lambda folder: None)
    cameras = Cameras(*SIZE, shot.focal, shot.rotation, shot.center)
    one = torch.ones(1, 3)
    splats = Splats(one, torch.ones(1, 4), one, torch.ones(1), one)
    return shot, cameras, splats, hole


def test_the_passes_agree_with_the_shot(exact, tmp_path) -> None:
    shot, cameras, splats, hole = exact
    folder = tmp_path / "passes é"
    numbers = list(range(11, 19))
    scale = export.export(cameras, splats, folder, "shot", numbers)

    assert sorted(p.name for p in folder.iterdir()) == [f"shot.{n:04d}.exr" for n in numbers]
    header, passes = _channels(folder / "shot.0012.exr", "shot")
    assert set(passes) == {
        "WorldP.X", "WorldP.Y", "WorldP.Z", "Depth.Z", "Normal.x", "Normal.y", "Normal.z",
        "ST.S", "ST.T", "ST.mask", "Opacity.A",
    }  # fmt: skip
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in passes.values())
    assert header["splatpassScale"] == pytest.approx(scale.factor, rel=1e-6)

    world = np.stack([passes[f"WorldP.{c}"] for c in "XYZ"], -1)
    original = torch.from_numpy(world / scale.factor + np.array(scale.origin)).double()
    solid = ~hole
    assert (original - shot.positions[1])[solid].norm(dim=-1).max() < 1e-4
    assert (world[hole.numpy()] == 0).all() and (passes["ST.mask"][hole.numpy()] == 0).all()
    assert np.percentile(world[solid.numpy()], 99, axis=0).max() == pytest.approx(1, abs=0.1)
    depth = _truth(shot, 1)[solid].numpy() * scale.factor
    np.testing.assert_allclose(passes["Depth.Z"][solid.numpy()], depth, rtol=1e-5)
    assert (passes["Normal.z"][solid.numpy()] == 1).all()

    # ST leads to the pixel of the reference frame that shows the same point.
    pixel = project(shot, 4, shot.positions[1])
    there = np.stack([passes["ST.S"] * SIZE[0], (1 - passes["ST.T"]) * SIZE[1]], -1)
    np.testing.assert_allclose(there[solid.numpy()], pixel[solid].numpy(), atol=0.01)

    _, same = _channels(folder / "shot.0015.exr", "shot")
    x = (np.arange(SIZE[0], dtype=np.float32) + 0.5) / SIZE[0]
    np.testing.assert_array_equal(same["ST.S"], np.tile(x, (SIZE[1], 1)))
    np.testing.assert_array_equal(same["ST.mask"], solid.numpy().astype(np.float32))

    assert export.export(cameras, splats, folder, "shot", numbers) == scale


def test_the_mask_of_st_keeps_what_the_reference_frame_sees(exact, tmp_path) -> None:
    shot, cameras, splats, hole = exact
    export.export(cameras, splats, tmp_path, "shot", range(8))
    for frame in (0, 7):
        points = shot.positions[frame]
        rays = points - shot.center[4]
        length = rays.norm(dim=-1, keepdim=True)
        first = _cast(shot.center[4], rays / length)
        pixel = project(shot, 4, points)
        inside = ((pixel > 1) & (pixel < torch.tensor(SIZE) - 1)).all(-1)
        # Seen: nothing of the ground lies between the reference camera and the point.
        seen = ((first - points).norm(dim=-1) < 0.01) & inside & ~hole
        mask = torch.from_numpy(_channels(tmp_path / f"shot.{frame:04d}.exr", "shot")[1]["ST.mask"])
        lost = float((mask[seen] == 0).float().mean())
        print(f"frame {frame}: {int(seen.sum())} seen pixels, {lost:.4f} masked")
        assert lost < 0.02


def test_the_camera_sees_each_world_position_on_its_pixel(exact, tmp_path) -> None:
    _, cameras, splats, hole = exact
    numbers = list(range(101, 109))
    scale = export.export(cameras, splats, tmp_path, "shot", numbers)
    export.write_camera(tmp_path / "shot.usda", cameras, numbers, 25.0, scale)
    text = (tmp_path / "shot.usda").read_text(encoding="utf-8")

    def value(key: str) -> float:
        return float(re.search(rf"{key} = ([-0-9.e+]+)", text)[1])

    assert 'upAxis = "Z"' in text and value("metersPerUnit") == 1
    assert value("timeCodesPerSecond") == 25 and value("endTimeCode") == 108
    near, far = (float(v) for v in re.search(r"clippingRange = \((.+), (.+)\)", text).groups())
    focal, wide, high = (
        value(k) for k in ("focalLength", "horizontalAperture", "verticalAperture")
    )
    assert wide / high == pytest.approx(SIZE[0] / SIZE[1])
    for frame in (0, 5):
        row = re.search(rf"\b{numbers[frame]}: \((.+)\),", text)[1]
        matrix = torch.tensor([float(v) for v in re.findall(r"[-0-9.e+]+", row)]).double()
        matrix = matrix.reshape(4, 4)
        _, passes = _channels(tmp_path / f"shot.{numbers[frame]:04d}.exr", "shot")
        world = torch.from_numpy(np.stack([passes[f"WorldP.{c}"] for c in "XYZ"], -1))
        world = torch.cat([world, torch.ones_like(world[..., :1])], -1).double()
        # As USD does: row vectors, the camera looks along -Z with Y up.
        local = (world @ torch.linalg.inv(matrix))[~hole]
        depth = -local[..., 2]
        u = (local[..., 0] / depth * focal / wide + 0.5) * SIZE[0]
        v = (0.5 - local[..., 1] / depth * focal / high) * SIZE[1]
        y, x = torch.meshgrid(
            torch.arange(SIZE[1]) + 0.5, torch.arange(SIZE[0]) + 0.5, indexing="ij"
        )
        off = torch.stack([u - x[~hole], v - y[~hole]], -1).norm(dim=-1)
        print(f"frame {frame}: largest reprojection error {float(off.max()):.5f} px")
        assert off.max() < 0.05
        assert near < depth.min() and depth.max() < far


def test_a_measure_gives_the_passes_in_metres(exact, tmp_path) -> None:
    shot, cameras, splats, _ = exact
    # Two pixels of frame 2, counted from the bottom left.
    first, second = (100.5, 40.5), (220.5, 90.5)
    a = shot.positions[2][SIZE[1] - 1 - 40, 100]
    b = shot.positions[2][SIZE[1] - 1 - 90, 220]
    metres = 2 * float((a - b).norm())
    scale = export.measured_scale(cameras, splats, 2, first, second, metres)
    assert scale.factor == pytest.approx(2, rel=1e-5)
    assert export.export(cameras, splats, tmp_path, "shot", range(8), scale=scale) == scale
    _, passes = _channels(tmp_path / "shot.0002.exr", "shot")
    world = np.stack([passes[f"WorldP.{c}"] for c in "XYZ"], -1)
    near, far = world[SIZE[1] - 41, 100], world[SIZE[1] - 91, 220]
    assert np.abs(near).max() < 1e-4
    assert np.linalg.norm(far - near) == pytest.approx(metres, rel=1e-5)


@pytest.mark.parametrize(
    "frame, first, second, metres, message",
    [
        (0, (100, 40), (220, 90), 0.0, "above 0"),
        (0, (100, 40), (220, 90), float("nan"), "above 0"),
        (8, (100, 40), (220, 90), 1.0, "no frame"),
        (0, (100, 40), (320, 90), 1.0, "outside"),
        (0, (100, 40), (104, 43), 1.0, "apart"),
        # The hole of the synthetic depth is at the top left.
        (0, (5, 175), (220, 90), 1.0, "Opacity"),
    ],
)
def test_a_measure_that_cannot_be_used_is_refused(
    exact, frame, first, second, metres, message
) -> None:
    _, cameras, splats, _ = exact
    with pytest.raises(ValueError, match=message):
        export.measured_scale(cameras, splats, frame, first, second, metres)


def test_a_file_that_cannot_be_written_stops_the_export(exact, tmp_path) -> None:
    _, cameras, splats, _ = exact
    # A folder where a file must go.
    (tmp_path / "shot.0003.exr").mkdir()
    (tmp_path / "shot.0003.exr" / "kept").touch()
    with pytest.raises(IsADirectoryError, match=r"0003\.exr: it is a folder"):
        export.export(cameras, splats, tmp_path, "shot", range(8))


def test_frame_numbers(tmp_path) -> None:
    for number in (8, 9, 10):
        (tmp_path / f"plate_v2.{number:03d}.png").touch()
    folder = Shot(tmp_path, 4, 4, 24.0, None)
    assert export.frame_numbers(folder, 3) == [8, 9, 10]
    assert export.frame_numbers(folder, 3, first=1) == [1, 2, 3]
    video = Shot(tmp_path / "plate_v2.008.png", 4, 4, 24.0, None)
    assert export.frame_numbers(video, 2) == [1001, 1002]


@pytest.mark.gpu
def test_the_passes_of_trained_splats(tmp_path, caplog) -> None:
    shot = make_shot(width=480, height=270, frames=24, device="cuda")
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(480, 270, shot.focal, shot.rotation, shot.center * 7.5)
    seen = shot.positions.reshape(-1, 3).cpu() * 7.5
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    splats = train.train(images, cameras, points, steps=3000)
    with caplog.at_level(logging.INFO):
        scale = export.export(cameras, splats, tmp_path, "shot", range(24))

    _, passes = _channels(tmp_path / "shot.0005.exr", "shot")
    world = np.stack([passes[f"WorldP.{c}"] for c in "XYZ"], -1)
    original = torch.from_numpy(world / scale.factor + np.array(scale.origin)).cuda()
    solid = torch.from_numpy(passes["Opacity.A"] > 0.5).cuda()
    error = (original - shot.positions[5] * 7.5)[solid].norm(dim=-1) * scale.factor
    # The exact normal of the relief, from the positions of the neighbouring pixels.
    across = shot.positions[5][1:-1, 2:] - shot.positions[5][1:-1, :-2]
    down = shot.positions[5][2:, 1:-1] - shot.positions[5][:-2, 1:-1]
    exact = normalize(torch.linalg.cross(down, across), dim=-1)
    normal = torch.from_numpy(np.stack([passes[f"Normal.{c}"] for c in "xyz"], -1)).cuda()
    cosine = (normal[1:-1, 1:-1].double() * exact).sum(-1)[solid[1:-1, 1:-1]]
    angle = torch.rad2deg(torch.arccos(cosine.clamp(-1, 1)))
    print(f"WorldP median error {float(error.median()):.5f} of the scene")
    print(f"Normal median angle error {float(angle.median()):.1f} degrees")
    assert float(solid.float().mean()) > 0.99
    assert float(error.median()) < 0.01
    assert float(angle.median()) < 20
