import pytest
import torch

from splatpass import render, toolchain
from splatpass.popsift import cache_folder
from splatpass.scene import Cameras, Splats
from synthetic import camera_path


def test_gcc_flags_are_left_out() -> None:
    seen = []
    compile_function = toolchain._without_gcc_flags(lambda *args, **kwargs: seen.append(args))
    compile_function("name", [], ["-O3", "-Wno-attributes"], ["-O3"])
    assert seen == [("name", [], ["-O3"], ["-O3"])]


def test_the_flat_axis_is_turned_to_the_camera() -> None:
    # A quarter turn about X sends the local Z axis, the shortest one, to -Y.
    quats = torch.tensor([[1.0, 1.0, 0.0, 0.0]] * 2)
    means = torch.tensor([[0.0, 5.0, 0.0], [0.0, -5.0, 0.0]])
    splats = Splats(means, quats, torch.tensor([[1.0, 1.0, 0.1]] * 2), torch.ones(2), means)
    axes = render.facing_axes(splats, torch.zeros(3))
    torch.testing.assert_close(axes, torch.tensor([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]))


@pytest.mark.gpu
def test_a_splat_is_drawn_where_the_camera_projects_it() -> None:
    toolchain.compile_gsplat(cache_folder())
    rotation, center = camera_path(3, "cuda")
    cameras = Cameras(160, 90, 176.0, rotation, center * 7.5)
    point = torch.tensor([[3.0, 2.0, 0.0]], device="cuda")
    one = torch.ones(1, 3, device="cuda")
    splats = Splats(point, torch.eye(4, device="cuda")[:1], 0.3 * one, one[0, :1], one)
    _, depth, alpha, _ = render.draw(splats, cameras, 0)
    pixel, expected = cameras.project(0, point.double())
    row, column = divmod(int(alpha.argmax()), 160)
    assert abs(column + 0.5 - float(pixel[0, 0])) <= 0.5
    assert abs(row + 0.5 - float(pixel[0, 1])) <= 0.5
    assert float(depth[row, column]) == pytest.approx(float(expected[0]), rel=1e-4)


def test_the_first_drawing_of_a_process_prepares_gsplat(monkeypatch) -> None:
    called = []

    def fake(**_):
        return torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 1), {}

    monkeypatch.setattr(render, "compile_gsplat", called.append)
    monkeypatch.setattr(render, "rasterization", fake)
    render._prepare.cache_clear()
    one = torch.ones(1, 3)
    splats = Splats(one, torch.ones(1, 4), one, one[:, 0], one)
    cameras = Cameras(4, 4, 4.0, torch.eye(3)[None], torch.zeros(1, 3))
    render.draw(splats, cameras, 0)
    render.draw(splats, cameras, 0)
    assert len(called) == 1
    render._prepare.cache_clear()
