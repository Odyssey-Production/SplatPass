"""Assemble the Windows package: one zip that a user unzips and drops a video on.

    uv run python packaging/build_zip.py [output folder] --prebuilt <folder>

The libraries come from `packaging/build_prebuilt.py`. uv and FFmpeg are downloaded once, into the
downloads folder, and only used when they have the pinned sha256.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import subprocess
import tomllib
import urllib.request
import zipfile
from pathlib import Path

from splatpass import prebuilt
from splatpass.toolchain import build_environment

log = logging.getLogger("build_zip")

ROOT = Path(__file__).parents[1]
TOP = "SplatPass"

UV_VERSION = "0.12.23"
UV = (
    f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip",
    "75d05de6762778c31ee183398de7dd15093fad0ed90b1f236d8205ea5ec00c90",
)
FFMPEG_BUILD = "autobuild-2026-11-30-12-45"
FFMPEG_COMMIT = "945159fc5b"
FFMPEG = (
    f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{FFMPEG_BUILD}/"
    "ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip",
    "ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e",
)
RUNTIME = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
"""Microsoft C++ runtime files the libraries and torch need."""


def fetch(url: str, sha256: str, folder: Path) -> Path:
    """The file of this address from the folder, downloaded first when it is not there.

    Raises:
        ValueError: The file does not have the pinned sha256.
    """
    path = folder / url.rsplit("/", 1)[1]
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s", url)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != sha256:
        raise ValueError(f"{path} has sha256 {found}, not {sha256}: delete it and run again")
    return path


def check_prebuilt(folder: Path) -> None:
    """Refuse libraries that the package would not load.

    Raises:
        ValueError: A file is missing, or was built for other versions than these sources.
    """
    for name in (prebuilt.GSPLAT, prebuilt.POPSIFT, prebuilt.VERSIONS):
        if not (folder / name).is_file():
            raise ValueError(f"{folder / name} is missing: run packaging/build_prebuilt.py")
    built = json.loads((folder / prebuilt.VERSIONS).read_text(encoding="utf-8"))
    for what, here in prebuilt.versions().items():
        if built.get(what) != here:
            raise ValueError(f"{folder} was built for {what} {built.get(what)}, not {here}")


def sources() -> list[tuple[Path, str]]:
    """The files of this repository the package holds, with their place in it."""
    command = ["git", "-C", str(ROOT), "ls-files", "-z", "src"]
    listed = subprocess.run(command, capture_output=True, check=True, encoding="utf-8").stdout
    names = [name for name in listed.split("\0") if name]
    names += ["pyproject.toml", "uv.lock", "README.md", "LICENSE", "CREDITS.md"]
    files = [(ROOT / name, name) for name in names]
    files += [(p, p.name) for p in sorted((ROOT / "packaging/windows").iterdir())]
    files += [(ROOT / "docs/windows.md", "How to use.txt")]
    files += [(p, f"licences/{p.name}") for p in sorted((ROOT / "packaging/licences").iterdir())]
    return files


def gsplat_licences() -> list[tuple[Path, str]]:
    """The licences of gsplat and of GLM, which is compiled into it, from the installed gsplat."""
    installed = importlib.metadata.distribution("gsplat")
    found = []
    for name, ending in (("gsplat", "licenses/LICENSE"), ("GLM", "glm/copying.txt")):
        path = next(f for f in installed.files or [] if f.as_posix().endswith(ending))
        found.append((Path(str(installed.locate_file(path))), f"licences/{name}.txt"))
    return found


def source_notes() -> str:
    """Where the source of what is shipped compiled can be found."""
    from splatpass.popsift import COMMIT, URL

    return (
        "Source of the programs and libraries shipped compiled in this package.\n\n"
        f"FFmpeg (LGPL): https://github.com/FFmpeg/FFmpeg at commit {FFMPEG_COMMIT}, built by\n"
        f"https://github.com/BtbN/FFmpeg-Builds (release {FFMPEG_BUILD}). The libraries in\n"
        "ffmpeg/bin are separate files and may be replaced.\n\n"
        f"PopSift (MPL 2.0): {URL} at commit {COMMIT}.\n\n"
        f"gsplat (Apache 2.0): https://github.com/nerfstudio-project/gsplat, version "
        f"{importlib.metadata.version('gsplat')}.\n\n"
        f"uv (MIT): https://github.com/astral-sh/uv, version {UV_VERSION}.\n\n"
        "msvcp140.dll, vcruntime140.dll and vcruntime140_1.dll: Microsoft Visual C++\n"
        "Redistributable, under the licence terms of Visual Studio.\n"
    )


def build(output: Path, libraries: Path, downloads: Path, runtime: Path) -> Path:
    """Write the zip in the output folder.

    Raises:
        ValueError: Something to put in it is missing or is not the expected file.
    """
    check_prebuilt(libraries)
    uv = fetch(*UV, downloads)
    ffmpeg = fetch(*FFMPEG, downloads)
    missing = [name for name in RUNTIME if not (runtime / name).is_file()]
    if missing:
        raise ValueError(f"{', '.join(missing)} not found in {runtime}: give --vcredist")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"SplatPass-{version}-windows.zip"
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as package:
        for path, name in sources() + gsplat_licences():
            package.write(path, f"{TOP}/{name}")
        for name in (prebuilt.GSPLAT, prebuilt.POPSIFT, prebuilt.VERSIONS):
            package.write(libraries / name, f"{TOP}/prebuilt/{name}")
        for name in RUNTIME:
            package.write(runtime / name, f"{TOP}/vcredist/{name}")
        with zipfile.ZipFile(uv) as archive:
            package.writestr(f"{TOP}/uv.exe", archive.read("uv.exe"))
        with zipfile.ZipFile(ffmpeg) as archive:
            for member in archive.namelist():
                _, _, inner = member.partition("/")
                name = inner.rsplit("/", 1)[-1]
                if inner == "LICENSE.txt":
                    package.writestr(f"{TOP}/licences/FFmpeg.txt", archive.read(member))
                elif inner.startswith("bin/") and name and name != "ffplay.exe":
                    package.writestr(f"{TOP}/ffmpeg/bin/{name}", archive.read(member))
        package.writestr(f"{TOP}/licences/SOURCES.txt", source_notes())
    part.replace(target)
    return target


def main() -> None:
    """Build the zip and print its size and sha256."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "dist")
    parser.add_argument("--prebuilt", type=Path, default=prebuilt.folder())
    parser.add_argument("--downloads", type=Path, help="where uv and FFmpeg are kept")
    parser.add_argument("--vcredist", type=Path, help="folder with the Microsoft C++ runtime")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runtime = options.vcredist
    if runtime is None:
        redist = Path(build_environment().get("VCTOOLSREDISTDIR", ""))
        runtime = next(redist.glob("x64/Microsoft.VC*.CRT"), redist)
    downloads = options.downloads or options.output / "downloads"
    target = build(options.output, options.prebuilt, downloads, runtime)
    with target.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    log.info("%s: %.0f MB, sha256 %s", target, target.stat().st_size / 1e6, digest)


if __name__ == "__main__":
    main()
