## What this PR does
<!-- Phase / feature, and a short summary of the changes. -->

## How to try it
<!-- Commands to run, what you should see. -->

## Merge checklist
- [ ] Branch is up to date with `main` and has **no merge conflicts**
- [ ] CI is green: **Backend tests & lint** and **Frontend lint & build**
- [ ] Ran locally: `make check` (or the commands in CONTRIBUTING.md)
- [ ] New/changed functions have a short docstring / comment
- [ ] New logic has tests
- [ ] No thresholds or timings hard-coded outside `config.py` (action score ranges live in `actions.py`)
- [ ] Nothing that must not be committed: `.env`, model files, databases, recordings
- [ ] Respects the rules in CLAUDE.md (actions not emotions, no frames on disk, server never trusts the client)
- [ ] `TODO.md` updated
