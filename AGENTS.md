# Instructions for agents

Read `CONTRIBUTING.md`, `docs/style.md` and `docs/design.md` before writing code. In short:

- Never push to `main`. One branch and one pull request per topic, from a fork.
- The code must work for any shot. Never put client names, paths, frames or shot names in code, tests,
  commits, pull requests or comments.
- Report only what you ran. Paste real results, and say what was not tested.
- Never add a dependency or weights limited to non-commercial use.
- A pass is never blurred or averaged in image space. Any averaging is on the splats, in world space,
  with a small radius, and is documented.
- Roles, strictly:
  - The developer agent does all the development: code, prototypes, experiments and trainings. It opens
    every pull request, docs included, and never merges.
  - The maintainer agent never develops, prototypes included. It writes the briefs, reviews, tests on
    real shots, asks for corrections, and merges once the change is good and every needed test has been
    run.
  - Nothing reaches `main` without a pull request.
