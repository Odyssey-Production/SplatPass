"""The environment in which the GPU code is compiled."""

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from splatpass import prebuilt

VCVARS = Path("VC/Auxiliary/Build/vcvars64.bat")


def build_environment() -> dict[str, str]:
    """Environment variables to compile C++ and CUDA code.

    The tools of the Python environment, such as CMake and Ninja, come first on the path. On
    Windows, the variables of the Visual Studio compiler are added when `cl` is not on the path.

    Raises:
        RuntimeError: No C++ compiler is installed.
    """
    environment = dict(os.environ)
    tools = str(Path(sys.executable).parent)
    environment["PATH"] = os.pathsep.join([tools, environment.get("PATH", "")])
    if sys.platform != "win32" or shutil.which("cl", path=environment["PATH"]):
        return environment
    return _visual_studio(environment)


def compile_gsplat(cache: Path) -> None:
    """Compile and load the GPU kernels of gsplat; the first time takes a few minutes.

    Args:
        cache: Where the compiled kernels are kept, unless `TORCH_EXTENSIONS_DIR` is set.

    Raises:
        RuntimeError: A build tool is missing, or the build failed.
    """
    if prebuilt.gsplat():
        return
    from torch.utils import cpp_extension

    saved = dict(os.environ)
    original = cpp_extension._jit_compile
    if sys.platform == "win32":
        # gsplat takes this function when it is imported, so it is replaced before.
        cpp_extension._jit_compile = _without_gcc_flags(original)
    try:
        os.environ.update(build_environment())
        if sys.platform == "win32":
            os.environ["DISTUTILS_USE_SDK"] = "1"
        arch = "none"
        if torch.cuda.is_available():
            # Compile for the GPU at hand only.
            major, minor = torch.cuda.get_device_capability()
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
            arch = f"{major}{minor}"
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(cache / _kernel_folder(arch)))
        from gsplat.cuda._backend import _C

        if _C is None:
            raise RuntimeError("gsplat needs the CUDA toolkit to compile its kernels")
    finally:
        cpp_extension._jit_compile = original
        os.environ.clear()
        os.environ.update(saved)


def _kernel_folder(arch: str) -> str:
    # One folder for everything compiled kernels depend on, so that none is loaded where it cannot.
    python = "".join(platform.python_version_tuple()[:2])
    return f"gsplat-{version('gsplat')}-torch{torch.__version__}-py{python}-sm{arch}"


def _without_gcc_flags(compile_function: Callable[..., Any]) -> Callable[..., Any]:
    """Leave out `-Wno-attributes`, which gsplat passes and MSVC refuses."""

    def compile_without(
        name: str, sources: list[str], extra_cflags: list[str], *args: Any, **kwargs: Any
    ) -> Any:
        flags = [flag for flag in extra_cflags if flag != "-Wno-attributes"]
        return compile_function(name, sources, flags, *args, **kwargs)

    return compile_without


def _visual_studio(environment: dict[str, str]) -> dict[str, str]:
    missing = "no Visual Studio C++ compiler found: install the Visual Studio Build Tools"
    programs = Path(os.environ.get("PROGRAMFILES(X86)", ""))
    vswhere = programs / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        raise RuntimeError(missing)
    query = ["-latest", "-products", "*", "-property", "installationPath", "-utf8"]
    query += ["-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"]
    found = subprocess.run([vswhere, *query], capture_output=True, check=True)
    install = found.stdout.decode("utf-8-sig").strip()
    if not install:
        raise RuntimeError(missing)
    # /u makes `set` write UTF-16, which keeps non-ASCII folder names.
    command = f'cmd /u /s /c ""{Path(install) / VCVARS}" >nul && set"'
    result = subprocess.run(command, capture_output=True, env=environment, check=True)
    lines = result.stdout.decode("utf-16-le").splitlines()
    pairs = (line.split("=", 1) for line in lines if "=" in line[1:])
    return {name.upper(): value for name, value in pairs}
