# Contributing to FaceKey

## Branches
- `main` is always working: every test and lint check passes.
- Each phase or feature gets its own branch from `main`, e.g. `phase-1-action-detection`, `phase-2-identity`, `fix-camera-mirroring`.
- Changes reach `main` only through a **pull request** (PR).

## Rules before merging into `main`
A PR may be merged only when **all** of these hold:

1. **No merge conflicts.** If GitHub reports conflicts, update the branch first:
   ```bash
   git switch <your-branch>
   git fetch origin
   git merge origin/main        # resolve conflicts, then commit
   ```
   and re-run the checks below, since the merge can break things.
2. **All checks pass**, both locally and in CI:
   - backend: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`
   - frontend: `npm run lint`, `npm run build`
   - shortcut: `make check` from the repo root
3. **CI is green** on the PR (GitHub Actions jobs **Backend tests & lint** and **Frontend lint & build**, defined in `.github/workflows/ci.yml`).
4. The PR checklist (`.github/pull_request_template.md`) is ticked.

### Enforcing it on GitHub (one-time, repository owner)
GitHub can block the merge button until the rules hold:

**Settings → Branches → Add branch protection rule** (or **Rules → Rulesets**) for `main`:
- ✅ Require a pull request before merging
- ✅ Require status checks to pass before merging, and select **Backend tests & lint** and **Frontend lint & build**. They appear in the list after CI has run once.
- ✅ Require branches to be up to date before merging
- (optional) ✅ Do not allow bypassing the above settings

GitHub always refuses to merge a PR that has conflicts, whatever the settings.

## Code style
- **Every function, class and module has a short docstring** (one line is enough) saying what it does. Ruff enforces this for Python (`D1` rules). TypeScript functions get a `/** ... */` comment.
- Type hints everywhere in Python; small modules.
- Tests for all core logic (`backend/tests/`). Use synthetic data (`tests/synthetic.py`), never real face images.
- Thresholds and timings go in `backend/facekey/config.py`. Action score ranges are the one exception: they live in `facekey/core/actions.py`, so all action tuning is in one place.

## Never commit
`.env`, model files (`backend/models/`), databases (`*.db`), recordings or `data/`. They are all gitignored; don't force-add them.
