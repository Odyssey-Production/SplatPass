"""Compile gsplat and PopSift for every architecture of the locked torch, for the package.

    uv run python packaging/build_prebuilt.py [output folder]

Needs what compiling needs (`splatpass check`) and takes about half an hour.
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from splatpass import popsift, prebuilt
from splatpass.toolchain import compile_gsplat


def main() -> None:
    """Build both libraries and write beside them what they were built with."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, nargs="?", default=prebuilt.folder())
    parser.add_argument("--jobs", type=int, default=8, help="files compiled at once")
    options = parser.parse_args()
    if sys.platform != "win32":
        parser.error("the package is for Windows")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    architectures = [a[3:] for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    output: Path = options.output
    output.mkdir(parents=True, exist_ok=True)
    # Written last: a folder without it is not used.
    (output / prebuilt.VERSIONS).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        os.environ["SPLATPASS_PREBUILT"] = str(work / "none")
        os.environ["TORCH_EXTENSIONS_DIR"] = str(work / "torch")
        os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(f"{a[:-1]}.{a[-1]}" for a in architectures)
        os.environ["MAX_JOBS"] = os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = str(options.jobs)
        compile_gsplat(work)
        shutil.copyfile(work / "torch/gsplat_cuda" / prebuilt.GSPLAT, output / prebuilt.GSPLAT)
        library = popsift.compile_library(work / "popsift", [f"{a}-real" for a in architectures])
        shutil.copyfile(library, output / prebuilt.POPSIFT)
    built = {**prebuilt.versions(), "architectures": architectures}
    (output / prebuilt.VERSIONS).write_text(json.dumps(built, indent=2), encoding="utf-8")
    logging.info("written in %s", output)


if __name__ == "__main__":
    main()
