"""Keep the result of each step, under a key of everything that made it.

The key of a step covers the key of the step before it, its settings, the source of the modules it
runs and the versions it computes with: a result is never reused after one of them changed. The GPU
architecture is left out, because a result computed on one card is valid on another.
"""

import ast
import hashlib
import json
import platform
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

PACKAGE = Path(__file__).parent
TRIES = 20
"""How often a replacement is tried, half a second apart, while another program holds the file."""


def replace(part: Path, path: Path) -> None:
    """Move a finished file to its name, over the one that may be there.

    Windows refuses while another program has the file open: an antivirus or an indexer for a
    moment, a viewer for longer.

    Raises:
        IsADirectoryError: A folder has the name of the file.
        PermissionError: The file stayed held, or is read-only.
    """
    if path.is_dir():
        raise IsADirectoryError(f"cannot write {path}: it is a folder; move it and run again")
    for _ in range(TRIES - 1):
        try:
            part.replace(path)
            return
        except PermissionError:
            time.sleep(0.5)
    try:
        part.replace(path)
    except PermissionError as error:
        message = f"cannot replace {path}: another program has it open, or it is read-only"
        raise PermissionError(f"{message}; then run again") from error


def sources(module: str) -> list[Path]:
    """Source files of a module of this package and of every module of it that it imports.

    Files that are not Python, such as the C++ of a wrapper, are all included: any step may
    compile them.

    Args:
        module: Name inside the package, such as `train`.
    """
    found: set[Path] = set()
    wanted = [module]
    while wanted:
        path = PACKAGE / f"{wanted.pop()}.py"
        if path in found or not path.is_file():
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            wanted += [n.removeprefix("splatpass.") for n in names if n.startswith("splatpass.")]
    others = (p for p in PACKAGE.rglob("*") if p.suffix not in {".py", ".pyc"} and p.is_file())
    return sorted(found | set(others))


def key(module: str, previous: str, settings: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The key of the result of one step, and what it is made of.

    Args:
        module: The module that runs the step.
        previous: Key of the step before, or what identifies the input.
        settings: What the user chose that changes the result; values that JSON can write.
    """
    ingredients = {
        "previous": previous,
        "settings": settings,
        "sources": {
            str(path.relative_to(PACKAGE).as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources(module)
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gsplat": version("gsplat"),
        },
    }
    text = json.dumps(ingredients, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16], ingredients


def input_key(files: list[Path]) -> str:
    """What identifies the files of a shot: their names, sizes and modification times."""
    seen = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:16]


def cached(
    work: Path,
    step: str,
    made_of: tuple[str, dict[str, Any]],
    compute: Callable[[], dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """The result of a step: read from the work folder, or computed and then written there.

    Args:
        work: The work folder.
        step: Name of the step, first part of its folder.
        made_of: From `key`.
        compute: Makes the result, a dict of tensors and numbers.

    Returns:
        The result, with its tensors on the CPU when it was read, and whether it was read.
    """
    step_key, ingredients = made_of
    folder = work / f"{step}-{step_key}"
    data = folder / f"{step}.pt"
    if data.is_file():
        try:
            return torch.load(data, map_location="cpu", weights_only=True), True
        except Exception as error:
            raise ValueError(f"cannot read {data}: move it aside and run again") from error
    result = compute()
    folder.mkdir(parents=True, exist_ok=True)
    note = json.dumps(ingredients, indent=2, sort_keys=True)
    (folder / "key.json").write_text(note, encoding="utf-8")
    # The result appears only once complete.
    part = data.with_suffix(".part")
    torch.save(result, part)
    replace(part, data)
    return result, False
