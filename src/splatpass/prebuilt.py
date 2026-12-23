"""The GPU libraries shipped already compiled, used when they match this installation."""

import ctypes
import functools
import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

import torch

log = logging.getLogger(__name__)

VERSIONS = "versions.json"
"""Written beside the libraries by the script that builds them."""
GSPLAT = "gsplat_cuda.pyd"
POPSIFT = "popsiftwrap.dll"


def folder() -> Path:
    """Where the compiled libraries are: `SPLATPASS_PREBUILT`, or `prebuilt` beside `src`."""
    if chosen := os.environ.get("SPLATPASS_PREBUILT"):
        return Path(chosen)
    return Path(__file__).parents[2] / "prebuilt"


def versions() -> dict[str, str]:
    """What a library must have been built with to be loaded here."""
    from importlib.metadata import version

    from splatpass.popsift import COMMIT, WRAPPER

    # Line endings differ between a checkout and a zip; the code does not.
    wrapper = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(WRAPPER.iterdir()))
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": str(torch.__version__),
        "gsplat": version("gsplat"),
        "popsift": COMMIT,
        "wrapper": hashlib.sha1(wrapper).hexdigest(),
    }


def covers(architectures: list[str], capability: tuple[int, int]) -> bool:
    """Whether code compiled for one of the architectures runs on a card of this capability.

    A card runs code made for its own major version, up to its own minor version.
    """
    major, minor = capability
    return any(
        int(one) // 10 == major and int(one) % 10 <= minor for one in map(str, architectures)
    )


@functools.cache
def _matches() -> bool:
    """Whether the shipped libraries were built for this installation; says why not, once."""
    try:
        built = json.loads((folder() / VERSIONS).read_text(encoding="utf-8"))
        wrong = [f"{w} {built.get(w)}" for w, here in versions().items() if built.get(w) != here]
        if not wrong and not covers(built["architectures"], torch.cuda.get_device_capability()):
            wrong = ["other graphics cards than this one"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        wrong = [f"unknown versions, {VERSIONS} cannot be read: {error}"]
    if wrong:
        log.warning(
            "the compiled libraries in %s are not used, they were built for %s: compiling instead",
            folder(),
            ", ".join(wrong),
        )
    return not wrong


def _find(name: str) -> Path | None:
    """The library of this name, or None when there is none that may be loaded."""
    library = folder() / name
    return library if library.is_file() and _matches() else None


@functools.cache
def popsift() -> Path | None:
    """The shipped PopSift library, once it has loaded; None when it must be compiled."""
    library = _find(POPSIFT)
    if library is None:
        return None
    try:
        # torch is imported above: the CUDA runtime it brings is what the library needs.
        ctypes.CDLL(str(library))
    except OSError as error:
        log.warning("%s is not used: it does not load: %s", POPSIFT, error)
        return None
    return library


@functools.cache
def gsplat() -> bool:
    """Give the shipped gsplat kernels to gsplat, if they load.

    Must run before the first use of gsplat, which takes `gsplat.csrc` over compiling.
    """
    library = _find(GSPLAT)
    if library is None:
        return False
    try:
        # Named, so that the file is taken as an extension whatever its suffix means here.
        loader = importlib.machinery.ExtensionFileLoader("gsplat_cuda", str(library))
        spec = importlib.util.spec_from_file_location("gsplat_cuda", library, loader=loader)
        module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        loader.exec_module(module)
    except (ImportError, OSError) as error:
        log.warning("%s is not used: it does not load: %s", GSPLAT, error)
        return False
    sys.modules["gsplat.csrc"] = module
    return True
