"""`splatpass check`: name everything this machine misses to run the command."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import torch

from splatpass import prebuilt
from splatpass.popsift import cache_folder
from splatpass.toolchain import build_environment

# Oldest drivers for CUDA 12, from NVIDIA's release notes.
MIN_DRIVER = (528, 33) if os.name == "nt" else (525, 60)


def requirements() -> list[tuple[str, str | None]]:
    """Each requirement with what to do when it is missing, or None when it is there."""
    found: list[tuple[str, str | None]] = []
    gpu = torch.cuda.is_available()
    found.append(("NVIDIA GPU", None if gpu else "none found: check the card and its driver"))
    # Nothing is compiled when both libraries are shipped and load.
    shipped = gpu and prebuilt.popsift() is not None and prebuilt.gsplat()
    programs = [("ffmpeg", "FFmpeg"), ("ffprobe", "FFprobe")]
    if (problem := _driver()) != "":
        found.append(("NVIDIA driver", problem))
    for program, name in programs + ([] if shipped else [("git", "Git")]):
        there = shutil.which(program)
        found.append((name, None if there else f"install it and put {program} on the path"))
    if shipped:
        found.append(("compiled libraries", None))
    else:
        found += _build_tools()
    found.append(("cache folder", _writable(cache_folder())))
    return found


def _driver() -> str | None:
    """What is wrong with the driver, None when it is new enough, "" when it cannot be read."""
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        answer = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""
    version = re.match(r"\s*(\d+)\.(\d+)", answer)
    if not version:
        return ""
    if (int(version[1]), int(version[2])) >= MIN_DRIVER:
        return None
    wanted = "{}.{}".format(*MIN_DRIVER)
    return f"version {version[1]}.{version[2]} is too old: install {wanted} or newer"


def _build_tools() -> list[tuple[str, str | None]]:
    found: list[tuple[str, str | None]] = []
    try:
        environment = build_environment()
        found.append(("C++ compiler", _compiler(environment)))
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        environment = dict(os.environ)
        found.append(("C++ compiler", str(error)))
    found.append(("CUDA toolkit 12", _cuda_toolkit(environment)))
    return found


def _compiler(environment: dict[str, str]) -> str | None:
    name = "cl" if os.name == "nt" else "g++"
    return None if shutil.which(name, path=environment["PATH"]) else f"{name} is not on the path"


def _cuda_toolkit(environment: dict[str, str]) -> str | None:
    wanted = "install the CUDA toolkit 12 and put nvcc on the path, or set CUDA_PATH"
    home = environment.get("CUDA_PATH") or environment.get("CUDA_HOME")
    places = [str(Path(home) / "bin")] if home else []
    program = shutil.which("nvcc", path=os.pathsep.join([*places, environment.get("PATH", "")]))
    if not program:
        return wanted
    result = subprocess.run([program, "--version"], capture_output=True, text=True)
    version = re.search(r"release (\d+)\.(\d+)", result.stdout)
    if not version:
        return f"{program} does not say its version"
    return None if version[1] == "12" else f"{wanted}: {program} is version {version[0][8:]}"


def _writable(folder: Path) -> str | None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / "write_test"
        probe.touch()
        probe.unlink()
    except OSError as error:
        return f"cannot write in {folder}: {error.strerror}; set SPLATPASS_CACHE to another one"
    return None
