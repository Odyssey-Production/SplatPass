# Contributing

## Setup

```shell
uv sync
uv run lefthook install   # optional, needs lefthook
```

## Checks

CI runs these on every pull request. Run them before you push.

```shell
uv run ruff format
uv run ruff check
uv run mypy
uv run pytest -m "not gpu"
uv run pytest -m gpu       # needs an NVIDIA GPU; CI cannot run it, paste the result in the PR
```

## Pull requests

1. Work in a fork, on a branch made from an up-to-date `main`: `feat/camera-solve`, `fix/exr-names`.
2. One topic per pull request, under about 400 changed lines without the lock file.
3. The title follows [Conventional Commits](https://www.conventionalcommits.org): `feat(solve): …`,
   `fix(export): …`, `docs: …`, `test: …`, `chore: …`. It becomes the commit on `main` (squash merge).
4. Fill in the template: what and why, how it was tested, what was not.
5. The review happens on the pull request. Answer each comment there, with the commit that fixes it.
6. The maintainer merges, when CI is green and every comment is settled.

Code rules are in [docs/style.md](docs/style.md), the structure in [docs/design.md](docs/design.md).
