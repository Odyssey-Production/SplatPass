# Contributing

## Setup

```shell
uv sync
uv run lefthook install   # optional, needs lefthook
```

## Checks

Run these before you push. CI runs them on every pull request, except the GPU tests, and then builds
the package.

```shell
uv run ruff format
uv run ruff check
uv run mypy
uv run pytest -m "not gpu"
uv run pytest -m gpu       # needs an NVIDIA GPU; CI cannot run it, paste the result in the PR
uv build
```

## Code format

Python formatted by Ruff (PEP 8, 100 columns), Google docstrings, every function annotated and checked
by mypy, one statement per line. The code works for any shot: nothing tuned on, or named after, one
shot. The full rules are in [docs/style.md](docs/style.md).

## Pull requests

1. Work in a fork, on a branch made from an up-to-date `main`: `feat/camera-solve`, `fix/exr-names`.
2. One topic per pull request, under about 400 changed lines without the lock file.
3. The title follows [Conventional Commits](https://www.conventionalcommits.org): `feat(solve): …`,
   `fix(export): …`, `docs: …`, `test: …`, `chore: …`. It becomes the commit on `main` (squash merge).
4. Fill in the template: what and why, how it was tested, what was not.
5. The review happens on the pull request. Answer each comment there, with the commit that fixes it.
6. Only the maintainer merges, never a developer. Before merging, the maintainer:
   - reads the whole diff, against the code rules and the design;
   - has a green CI, and every comment settled;
   - runs the tests of the branch, GPU tests included when the change touches GPU code, and writes the
     result on the pull request.

The structure of the code is in [docs/design.md](docs/design.md).
