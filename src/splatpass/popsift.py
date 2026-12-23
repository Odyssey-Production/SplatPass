"""SIFT features on the GPU with PopSift, fetched and compiled at first use.

PopSift (MPL 2.0, https://github.com/alicevision/popsift) is not part of this repository.
"""

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import TracebackType

import numpy as np
import torch

from splatpass import prebuilt
from splatpass.toolchain import build_environment

log = logging.getLogger(__name__)

URL = "https://github.com/alicevision/popsift"
COMMIT = "ef9f1c07bcb53f0bd7346318a6c74195bf284b3e"
WRAPPER = Path(__file__).parent / "popsift_wrapper"
MAX_DOUBLED = 4096
"""Longest side, in pixels, of the doubled picture in which features are looked for.

A larger picture is searched at its own size: doubled, a 4K one takes about 3 GB of GPU memory
instead of 1 GB.
"""
LIBRARY = "popsiftwrap.dll" if sys.platform == "win32" else "libpopsiftwrap.so"


class PopSift:
    """A running detector. Use it as a context manager; only one can run at a time."""

    def __init__(self) -> None:
        """Compile the library if it is not there yet. The detector starts with the first picture.

        Raises:
            RuntimeError: There is no GPU, or a build tool is missing, or the build failed.
        """
        self._library = ctypes.CDLL(str(build_library()))
        self._library.sp_error.restype = ctypes.c_char_p
        self._library.sp_start.argtypes = [ctypes.c_float]
        self._doubled: bool | None = None

    def __enter__(self) -> "PopSift":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._library.sp_stop()

    def extract(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find the features of one picture.

        Args:
            gray: Height x width, 32 bit floats from 0 to 1.

        Returns:
            Positions (N x 2, in pixels, pixel centres at 0.5), scales (N, in pixels) and
            descriptors (N x 128). A point with several orientations is returned once for each.

        Raises:
            ValueError: The picture does not have the type or the number of axes expected.
            RuntimeError: PopSift failed.
        """
        if gray.dtype != np.float32 or gray.ndim != 2:
            raise ValueError(f"a grey picture of 32 bit floats is needed, not {gray.dtype}")
        gray = np.ascontiguousarray(gray)
        height, width = gray.shape
        self._start(2 * max(width, height) <= MAX_DOUBLED)
        floats = ctypes.POINTER(ctypes.c_float)
        count = self._library.sp_extract(width, height, gray.ctypes.data_as(floats))
        self._check(count)
        points = np.empty((count, 3), np.float32)
        descriptors = np.empty((count, 128), np.float32)
        self._library.sp_copy(points.ctypes.data_as(floats), descriptors.ctypes.data_as(floats))
        # PopSift puts the centre of the first pixel at 0.
        return points[:, :2] + 0.5, points[:, 2], descriptors

    def _start(self, doubled: bool) -> None:
        if doubled != self._doubled:
            self._library.sp_stop()
            self._check(self._library.sp_start(-1 if doubled else 0))
            self._doubled = doubled

    def _check(self, status: int) -> None:
        if status < 0:
            raise RuntimeError(f"PopSift failed: {self._library.sp_error().decode()}")


def cache_folder() -> Path:
    """Where compiled code is kept: `SPLATPASS_CACHE`, or the cache folder of the user."""
    if chosen := os.environ.get("SPLATPASS_CACHE"):
        return Path(chosen)
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "splatpass"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "splatpass"


def build_library() -> Path:
    """Compile the PopSift library for the current GPU, unless it was done before.

    Returns:
        The path of the compiled library.

    Raises:
        RuntimeError: There is no GPU, or a build tool is missing, or the build failed.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("an NVIDIA GPU is needed")
    if shipped := prebuilt.popsift():
        return shipped
    major, minor = torch.cuda.get_device_capability()
    sources = b"".join(path.read_bytes() for path in sorted(WRAPPER.iterdir()))
    version = hashlib.sha1(sources).hexdigest()[:8]
    folder = cache_folder() / f"popsift-{COMMIT[:8]}-{major}{minor}-{version}"
    if (folder / LIBRARY).is_file():
        return folder / LIBRARY
    return compile_library(folder, [f"{major}{minor}"])


def compile_library(folder: Path, architectures: list[str]) -> Path:
    """Download and compile PopSift and its wrapper in a folder, for these CUDA architectures.

    Raises:
        RuntimeError: A build tool is missing, or the build failed.
    """
    library = folder / LIBRARY
    log.info("compiling PopSift in %s, once; this takes a few minutes", folder)
    folder.mkdir(parents=True, exist_ok=True)
    environment = build_environment()
    log_file = folder / "build.log"
    log_file.unlink(missing_ok=True)
    source = folder / "source"
    _run(["git", "init", "-q", source], environment, log_file)
    _run(["git", "-C", source, "fetch", "-q", "--depth", "1", URL, COMMIT], environment, log_file)
    _run(["git", "-C", source, "checkout", "-q", "--force", COMMIT], environment, log_file)
    build = folder / "build"
    configure: list[str | Path] = ["cmake", "-G", "Ninja", "-S", WRAPPER, "-B", build]
    configure += [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(architectures)}",
    ]
    configure += [f"-DPOPSIFT_SOURCE={source.as_posix()}"]
    if sys.platform == "win32":
        configure += ["-DCMAKE_CXX_COMPILER=cl"]
    _run(configure, environment, log_file)
    _run(["cmake", "--build", build], environment, log_file)
    # Renamed at the end, so that an interrupted build is never taken for a finished one.
    partial = folder / f"{LIBRARY}.part"
    shutil.copyfile(build / LIBRARY, partial)
    partial.replace(library)
    return library


def _run(command: list[str | Path], environment: dict[str, str], log_file: Path) -> None:
    name = str(command[0])
    program = shutil.which(name, path=environment["PATH"])
    if program is None:
        raise RuntimeError(f"{name} is not installed, or not on the path")
    with log_file.open("ab") as output:
        result = subprocess.run(
            [program, *command[1:]], env=environment, stdout=output, stderr=subprocess.STDOUT
        )
    if result.returncode:
        tail = log_file.read_text(errors="replace").splitlines()[-20:]
        message = "\n".join([f"compiling PopSift failed, full log in {log_file}", *tail])
        raise RuntimeError(message)
