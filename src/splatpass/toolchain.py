"""The environment in which the GPU code is compiled."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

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
