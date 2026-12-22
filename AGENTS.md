# Instructions for agents

Read `CONTRIBUTING.md`, `docs/style.md` and `docs/design.md` before writing code. In short:

- Never push to `main`. One branch and one pull request per topic, from a fork.
- The code must work for any shot. Never put client names, paths, frames or shot names in code, tests,
  commits, pull requests or comments.
- Report only what you ran. Paste real results, and say what was not tested.
- Never add a dependency or weights limited to non-commercial use.
- Roles: the developer agent writes the code and opens the pull requests. The maintainer agent reviews
  them, answers questions, and merges once the change is good and every needed test has been run.
  A developer never merges.
