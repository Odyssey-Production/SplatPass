# Code style

Tools decide the format, not people.

| Topic | Rule | Tool |
|---|---|---|
| Format | PEP 8 as written by Ruff, 100 columns | `ruff format` |
| Lint | rule set in `pyproject.toml` | `ruff check` |
| Types | every function of `src` and `packaging` is annotated; test functions are exempt | `mypy` |
| Docstrings | Google style, on every public module, class and function | `ruff check` (`D`) |
| Names | full words, `snake_case`; single capitals only for matrices | `ruff check` (`N`) |
| Commits | Conventional Commits | review |

## Rules the tools cannot check

- **Generic first.** No value, name or path that comes from one shot. A threshold is either
  scale-free, or measured in pixels at 1080p and scaled to the image. Say where it comes from.
- **Readable beats short.** One statement per line, one job per function. No dense one-liners.
- **Units and spaces are explicit.** Say pixels, frames, seconds or world units, and which axes.
- **Fail early and say why.** An unusable shot gives an error that names the cause, never a bad pass.
- **Comments say why**, not what.
- **No unused flexibility.** Add an option only when a real shot needs it.
- **No speculative dependency.** Its licence must allow commercial use; add it to `CREDITS.md`.
- English everywhere.
