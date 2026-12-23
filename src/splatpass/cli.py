"""The command line: `splatpass run <shot> <output folder>`.

The steps run in order. Each result is kept in the work folder, so that a run that stopped, or that
is started again with other export options, does not compute it twice.
"""

import argparse
import functools
import logging
import math
import re
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from splatpass import cache
from splatpass.check import requirements
from splatpass.depth import SIZE, estimate, fetch_weights, is_expected, load_model, weights_file
from splatpass.export import (
    check_measure,
    export,
    frame_numbers,
    measured_scale,
    write_camera,
)
from splatpass.features import find_tracks
from splatpass.guide import guide, stays_in_place, still_depth, still_points
from splatpass.media import Shot, open_shot, read_frames
from splatpass.motion import find_moving
from splatpass.region import frame_file, write_regions
from splatpass.scene import Cameras, Splats, Tracks
from splatpass.settle import settle
from splatpass.solve import SCENE_RADIUS, NoParallaxError, level_axes, solve
from splatpass.timing import time_steps
from splatpass.train import train

log = logging.getLogger("splatpass")

BYTES_PER_PIXEL = 35
"""Size of the written passes, measured on a real shot: 72 MB for a frame of 1920 x 1080."""
STEPS = 8
STILL_FOV = 60.0
"""Horizontal angle of view of a camera that stays in place, unless --fov gives it: a still camera
does not show its lens."""


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code: 0, 1 for an error, 130 when interrupted."""
    options = _parser().parse_args(arguments)
    # On the logger of the package only, so that whoever calls this keeps their own handlers.
    package = logging.getLogger("splatpass")
    handler = logging.StreamHandler()
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    work = None
    try:
        if options.command == "check":
            return _check()
        work = options.work or options.output / "work"
        run(options.shot, options.output, work, options)
    except KeyboardInterrupt:
        log.error("stopped; run the same command again to go on from the last finished step")
        return 130
    except Exception as error:
        message = str(error).strip().split("\n")[0] or type(error).__name__
        if isinstance(error, (MemoryError, torch.cuda.OutOfMemoryError)):
            message = f"not enough memory: {message}"
        expected = isinstance(error, (ValueError, OSError, MemoryError, RuntimeError))
        log.error("error: %s", message if expected else f"{type(error).__name__}: {message}")
        if not isinstance(error, (ValueError, OSError, MemoryError)) and work and work.is_dir():
            # A failed build or a fault of ours: the whole report is needed to tell.
            report = work / "error.log"
            report.write_text(traceback.format_exc(), encoding="utf-8")
            log.error("details in %s", report)
        return 1
    finally:
        package.removeHandler(handler)
    return 0


def run(shot_path: Path, output: Path, work: Path, options: argparse.Namespace) -> None:
    """Make the passes and the camera of one shot.

    Args:
        shot_path: Video file or folder of pictures.
        output: Where the EXR files and the camera go.
        work: Where the result of each step is kept.
        options: As parsed from the command line.
    """
    started = time.monotonic()
    if not shot_path.exists():
        raise ValueError(f"no file or folder {shot_path}")
    shot = open_shot(shot_path, options.fps, options.layer)
    if shot.layer:
        log.info("colours from the layer %s", shot.layer)
    # Every option that can be told wrong now is, before any long step.
    focal = _focal(options.fov, shot.width)
    if options.first_frame is not None and options.first_frame < 0:
        raise ValueError(f"--first-frame must not be below 0, not {options.first_frame}")
    measure = None if options.measure is None else _measure(options.measure, shot)
    if not torch.cuda.is_available():
        raise RuntimeError("an NVIDIA GPU is needed, and none was found")
    name = _name(shot_path)
    work.mkdir(parents=True, exist_ok=True)
    files = shot.images if shot.path.is_dir() else [shot.path]

    def step(
        number: int,
        title: str,
        module: str,
        previous: str,
        settings: dict[str, Any],
        compute: Callable[[], dict[str, Any]],
    ) -> tuple[dict[str, Any], str]:
        log.info("step %d/%d: %s", number, STEPS, title)
        made_of = cache.key(module, previous, settings)
        result, read = cache.cached(work, title, made_of, compute)
        if read:
            log.info("%s: from the work folder", title)
        moved = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in result.items()}
        return moved, made_of[0]

    def find() -> dict[str, Any]:
        tracks, count = find_tracks(read_frames(shot))
        return {"frame": tracks.frame, "point": tracks.point, "xy": tracks.xy, "count": count}

    # Another layer of the same files is another picture: nothing made from the first is reused.
    read_from = {} if shot.layer is None else {"layer": shot.layer}
    data, key = step(1, "tracks", "features", cache.input_key(files), read_from, find)
    count = data["count"]
    tracks = Tracks(data["frame"], data["point"], data["xy"])
    numbers = frame_numbers(shot, count, options.first_frame)
    # Told now rather than after the long steps.
    reference = _index(numbers, options.reference_frame)
    measured = None if measure is None else _index(numbers, measure[0])

    def camera() -> dict[str, Any]:
        try:
            cameras, points, kept = solve(
                tracks, count, shot.width, shot.height, options.pitch, focal
            )
        except NoParallaxError as error:
            # A camera that turns on the spot shows no depth either, and is not one still pose.
            still = stays_in_place(tracks, count, shot.width, shot.height)
            if not (options.depth_model and still):
                raise
            log.warning("%s: one still camera, and the depth of the model alone", error)
            cameras = _still_cameras(count, shot.width, shot.height, focal, options.pitch)
            points = cameras.center[:0]
            kept = Tracks(tracks.frame[:0], tracks.point[:0], tracks.xy[:0])
        lens = {"focal": float(cameras.focal)}
        poses = {"rotation": cameras.rotation, "center": cameras.center, "points": points}
        return lens | poses | {"frame": kept.frame, "point": kept.point, "xy": kept.xy}

    chosen = {"focal": focal, "pitch": options.pitch, "depth_model": options.depth_model}
    data, key = step(2, "camera", "solve", key, chosen, camera)
    cameras = Cameras(shot.width, shot.height, data["focal"], data["rotation"], data["center"])
    points = data["points"]
    kept = Tracks(data["frame"], data["point"], data["xy"])
    still = len(points) == 0
    if not still:
        _tell_time_faults(time_steps(cameras, tracks), numbers)

    model = None
    if options.depth_model:

        def depths() -> dict[str, Any]:
            return estimate(read_frames(shot), load_model(fetch_weights(), "cuda"))

        model, key = step(3, "depth", "depth", key, {}, depths)

    @functools.cache
    def held() -> tuple[torch.Tensor, torch.Tensor]:
        """The depth of the model, fitted to the scene, and its weight, on the CPU."""
        assert model is not None
        on_cpu = Cameras(
            shot.width, shot.height, cameras.focal, cameras.rotation.cpu(), cameras.center.cpu()
        )
        relative = model["depth"].float().cpu()
        if not still:
            sightings = Tracks(kept.frame.cpu(), kept.point.cpu(), kept.xy.cpu())
            return guide(on_cpu, points.cpu(), sightings, relative, model["sky"].cpu())
        # From the units of the model to those of the points the splats start from.
        middle = len(on_cpu) // 2
        _, at_start = on_cpu.project(middle, start_points().cpu())
        followed = Tracks(tracks.frame.cpu(), tracks.point.cpu(), tracks.xy.cpu())
        depth = still_depth(relative, followed, shot.width, shot.height)
        depth = depth * float(at_start.median() / depth[middle].median())
        return depth, torch.ones_like(depth)

    def start_points() -> torch.Tensor:
        if not still:
            return points
        assert model is not None
        on_cpu = Cameras(
            shot.width, shot.height, cameras.focal, cameras.rotation.cpu(), cameras.center.cpu()
        )
        middle = model["depth"][len(on_cpu) // 2].float().cpu()
        return still_points(on_cpu, middle, SCENE_RADIUS).cuda()

    def training() -> dict[str, Any]:
        guided = None if model is None else (*held(), model["sky"].float().cpu())
        return vars(train(read_frames(shot), cameras, start_points(), guide=guided))

    data, key = step(4, "splats", "train", key, {"depth_model": options.depth_model}, training)
    splats = Splats(**data)

    # One file per frame, in the folder of the step: a shot does not fit in memory.
    folder = work / f"region-{cache.key('region', key, {})[0]}"
    frames = folder / "frames"
    _forget_without_frames(folder / "region.pt", frames, count)

    def regions() -> dict[str, Any]:
        write_regions(read_frames(shot), cameras, splats, frames)
        return {}

    step(5, "region", "region", key, {}, regions)

    # A training that the depth model guided is not settled: it moved under 1 % of the splats.
    if model is None:

        def motion() -> dict[str, Any]:
            return {"moving": find_moving(read_frames(shot), cameras, splats)}

        data, key = step(6, "motion", "motion", key, {}, motion)
        moving = data["moving"]

        def settling() -> dict[str, Any]:
            return vars(settle(read_frames(shot), cameras, splats, moving))

        data, key = step(7, "settled", "settle", key, {}, settling)
        splats = Splats(**data)
    else:
        log.info("steps 6 and 7 of %d: skipped, the depth model guided the training", STEPS)

    log.info("step %d/%d: export", STEPS, STEPS)
    _check_space(output, shot, name, numbers)
    scale = None
    if measure is not None and measured is not None:
        scale = measured_scale(cameras, splats, measured, *measure[1:])
    scale = export(cameras, splats, output, name, numbers, reference, scale)
    write_camera(output / f"{name}.usda", cameras, numbers, shot.fps, scale)
    _warn_about_others(output, name, numbers)
    angle = math.degrees(2 * math.atan(shot.width / 2 / cameras.focal))
    seconds = time.monotonic() - started
    log.info("lens: %.1f degrees across", angle)
    log.info("passes and camera in %s", output.resolve())
    log.info("done in %d min %d s", *divmod(round(seconds), 60))


def _check() -> int:
    missing = 0
    for name, problem in requirements():
        if problem is None:
            log.info("ok       %s", name)
        else:
            log.error("missing  %s: %s", name, problem)
            missing += 1
    if is_expected(weights_file()):
        log.info("ok       depth model: %s", weights_file())
    else:
        log.info("later    depth model: %.1f GB, downloaded at first use", SIZE / 1e9)
    return 1 if missing else 0


def _name(shot_path: Path) -> str:
    """Name of the shot in file and channel names: a dot would make another layer in the EXR."""
    path = shot_path.resolve()
    stem = path.name if path.is_dir() else path.stem
    name = re.sub(r"[^\w-]", "_", stem, flags=re.ASCII)
    return name if name.strip("_") else "shot"


def _index(numbers: list[int], number: int | None) -> int | None:
    """Index of the frame with a written number."""
    if number is None:
        return None
    if number not in numbers:
        raise ValueError(f"no frame {number}: the frames are {numbers[0]} to {numbers[-1]}")
    return numbers.index(number)


def _focal(fov: float | None, width: int) -> float | None:
    """Focal length in pixels of a horizontal angle of view."""
    if fov is None:
        return None
    if not 0 < fov < 180:
        raise ValueError(f"--fov is an angle between 0 and 180 degrees, not {fov}")
    return width / 2 / math.tan(math.radians(fov) / 2)


def _still_cameras(
    frames: int, width: int, height: int, focal: float | None, pitch: float | None
) -> Cameras:
    """The same camera for every frame, at the origin of level world axes."""
    focal = focal or width / 2 / math.tan(math.radians(STILL_FOV) / 2)
    eye = torch.eye(3, dtype=torch.float64).expand(frames, 3, 3)
    rotation = eye @ level_axes(eye, pitch).T
    center = torch.zeros(frames, 3, dtype=torch.float64)
    return Cameras(width, height, float(focal), rotation, center)


def _measure(
    values: list[str], shot: Shot
) -> tuple[int, tuple[float, float], tuple[float, float], float]:
    """The frame number, the two pixels and the distance of --measure, checked."""
    try:
        frame = int(values[0])
        x1, y1, x2, y2, metres = (float(value) for value in values[1:])
    except ValueError:
        message = "--measure takes a frame number and five numbers, not "
        raise ValueError(message + " ".join(values)) from None
    check_measure(shot.width, shot.height, (x1, y1), (x2, y2), metres)
    return frame, (x1, y1), (x2, y2), metres


def _forget_without_frames(result: Path, frames: Path, count: int) -> None:
    """Remove the result of the region step when a file of a frame is gone, so that it is redone."""
    if not all(frame_file(frames, number).is_file() for number in range(count)):
        result.unlink(missing_ok=True)


def _tell_time_faults(steps: list[int], numbers: list[int]) -> None:
    """Log the frames after which the video skips or repeats."""
    skipped = [str(numbers[i]) for i, step in enumerate(steps) if step > 1]
    repeated = [str(numbers[i]) for i, step in enumerate(steps) if step == 0]
    if skipped:
        log.warning("the video skips frames after %s", ", ".join(skipped))
    if repeated:
        log.warning("the video repeats frames after %s", ", ".join(repeated))


def _check_space(output: Path, shot: Shot, name: str, numbers: list[int]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    needed = BYTES_PER_PIXEL * shot.width * shot.height * len(numbers)
    # What this run writes over takes no more room.
    written = (output / f"{name}.{number:04d}.exr" for number in numbers)
    needed -= sum(path.stat().st_size for path in written if path.is_file())
    free = shutil.disk_usage(output).free
    if needed > free:
        raise OSError(
            f"the passes need about {needed / 1e9:.1f} GB and {output} has {free / 1e9:.1f} GB free"
        )


def _warn_about_others(output: Path, name: str, numbers: list[int]) -> None:
    written = {f"{name}.{number:04d}.exr" for number in numbers}
    others = sorted(p.name for p in output.glob(f"{name}.*.exr") if p.name not in written)
    if others:
        message = "%s also holds %d EXR of this shot that this run did not write, such as %s"
        log.warning(message + ": they are left as they are", output, len(others), others[0])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splatpass", description="Compositing passes from one shot, with Gaussian splats."
    )
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("check", help="name everything this machine misses")
    run_command = commands.add_parser("run", help="make the passes and the camera of a shot")
    add = run_command.add_argument
    add("shot", type=Path, help="video file, or folder of PNG, JPEG or TIFF pictures")
    add("output", type=Path, help="folder for the EXR files and the USD camera")
    add("--fps", type=float, help="frames per second, instead of the rate of the file")
    add("--layer", metavar="NAME", help="layer of EXR pictures to take the colours from")
    add(
        "--fov",
        type=float,
        metavar="DEGREES",
        help="horizontal angle of view when known: 2 atan(aperture / (2 focal length))",
    )
    add(
        "--pitch",
        type=float,
        metavar="DEGREES",
        help="how much the camera looks down, when the shot does not show it",
    )
    add("--first-frame", type=int, metavar="N", help="number of the first frame")
    add(
        "--reference-frame",
        type=int,
        metavar="N",
        help="number of the frame that ST points into; the middle one by default",
    )
    add(
        "--measure",
        nargs=6,
        metavar=("FRAME", "X1", "Y1", "X2", "Y2", "METRES"),
        help="real units: two pixels of a frame, from its bottom left, and their distance",
    )
    add(
        "--no-depth-model",
        dest="depth_model",
        action="store_false",
        help="train without the depth model; a camera that does not travel then cannot be done",
    )
    add("--work", type=Path, help="where each step keeps its result; <output>/work by default")
    return parser


if __name__ == "__main__":
    sys.exit(main())
