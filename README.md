# FaceKey

Multi-layer face authentication research prototype: **identity** (ArcFace face recognition) + **liveness** (a random, unpredictable challenge of 3 voluntary facial actions) + **behavior** (the way you perform each action, matched with DTW against your enrolled signature).

FaceKey verifies voluntary facial **actions**, never emotions. Everything runs locally; camera frames are processed in memory and never stored — only encrypted numerical templates are saved.

- Specification: [docs/SPEC.md](docs/SPEC.md)
- Progress: [TODO.md](TODO.md)
- Rules for contributors / Claude Code: [CLAUDE.md](CLAUDE.md)
- Branches, merge rules, code style: [CONTRIBUTING.md](CONTRIBUTING.md)

> Status: **Phase 7b** — the web page and all tools for recording, tuning and evaluation exist. Next: tuning and recordings with real people, then the experiments (7c).

## Prerequisites

| Tool | Version | Install (Windows) |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | ≥ 0.5 | `winget install astral-sh.uv` (restart the terminal afterwards) |
| Python | 3.11 | installed automatically by uv (MediaPipe needs ≤ 3.12) |
| Node.js | ≥ 20 | <https://nodejs.org> |
| GNU make | optional | ships with Git for Windows' tooling; otherwise run the commands below by hand |

InsightFace 2.1 ships a ready-made wheel, so no C++ build tools are needed (older versions needed Microsoft C++ Build Tools on Windows).

## Setup

```bash
# 1. Backend dependencies (creates backend/.venv with Python 3.11)
cd backend
uv sync

# 2. Local config. Generate an encryption key and paste it after FACEKEY_ENCRYPTION_KEY= in .env
cp .env.example .env
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

# 3. Model files -> backend/models/ (gitignored)
uv run python scripts/download_models.py --insightface   # ~4 MB MediaPipe + ~340 MB face recognition

# 4. Frontend dependencies
cd ../frontend
npm install
```

With make: `make install && make models`.

## Run

Two terminals:

```bash
# Terminal 1 — backend on http://127.0.0.1:8000
cd backend
uv run uvicorn facekey.api.main:app --reload

# Terminal 2 — frontend on http://localhost:5173
cd frontend
npm run dev
```

Or `make backend` / `make frontend`.

Open <http://localhost:5173> and allow camera access:

1. **Set up:** accept the privacy notice, create an account with a PIN, switch off actions you cannot perform, then follow the instructions on the camera picture (5 repetitions per action).
2. **Demo bank:** press "Confirm transfer" and perform the 3 actions shown, or use the PIN.
3. **Account:** see what is stored, or delete everything.

Set `FACEKEY_DEBUG=true` in `backend/.env` to see live action scores while you use the page. If port 5173 is taken by another project, stop that one first: the backend accepts the page only from this port. The API docs are at <http://127.0.0.1:8000/docs>.

The API is described in [docs/SPEC.md](docs/SPEC.md) §4.5. Without an encryption key the server starts, but every request that needs the database answers `NO_ENCRYPTION_KEY`. Keep the key: if it is lost, stored data cannot be read and all accounts must be created again. To start from scratch, stop the backend and delete `backend/facekey.db`.

## Live action debug window (tuning tool)

Shows your webcam next to a live score bar (0–1) for each of the 6 facial actions, plus a face-recognition similarity bar:

```bash
cd backend
uv run python scripts/live_debug.py        # or: make debug
```

- **Bar colours:** grey means below the activation threshold. Green means the action is detected and the conflicting actions are low. Orange means it's detected but a conflicting action is also high, so it would fail the specificity check.
- **Tick marks:** white marks the neutral level, red marks the minimum activation threshold.
- **Identity:** press `e` and look at the camera. It captures a template from 20 frames, kept in memory only. The identity bar then shows how similar the current face is to that template: green with MATCH at or above `identity_threshold` (red tick), red below it. Let someone else look in to see it drop. `x` clears the template.
- **Challenge:** press `c` (capture a template with `e` first) to run a real random 3-action challenge. The current instruction appears above the video, then PASSED or FAILED with the reason. Reaction times per step are printed in the terminal.
- **Enrollment:** press `s` to enroll your expression signature: a relaxed face first, then each of the 6 actions 5 times. The calibrated thresholds are printed in the terminal. After that, `c` uses your personal thresholds and also prints the final decision with the identity, signature and fused scores. Pressing `e` or `x` forgets the signature.
- **Keys:** `e` capture template, `x` clear it, `s` enroll your signature, `c` start a challenge, `b` raw blendshape values, `m` toggle mirroring, `q`/`Esc` quit.
- `--no-identity` skips loading face recognition for a faster start.
- Nothing is recorded or saved.

To tune an action, change its `SCORE_RANGES` entry or its score function in `backend/facekey/core/actions.py`.

## Research recordings and evaluation

Only for the study, with written or typed consent of every participant. This is separate from the app, and the only part that saves video (to `backend/data/`, gitignored and **not encrypted**).

Follow [docs/STUDY_PROTOCOL.md](docs/STUDY_PROTOCOL.md). In short:

```bash
cd backend
uv run python scripts/record_session.py session T01 --tuning   # tuning group (codes, never names)
uv run python scripts/tune.py                                  # suggests SCORE_RANGES

uv run python scripts/record_session.py session P01            # test group, guided; continues if stopped
uv run python scripts/record_session.py attack P02 --claims P01 --type printed_photo
uv run python scripts/record_session.py status                 # what is missing
uv run python scripts/record_session.py delete P01             # withdraw consent

uv run python scripts/evaluate.py                              # report, without the tuning group
```

The report is written to `backend/data/reports/<date>/report.md`, with charts and `attempts.csv`. The first run analyzes all images and is slow; later runs with other thresholds are fast. Tune and re-enable the per-step time limit **before** recording: if a setting changes when the prompts appear, old recordings cannot be used (docs/SPEC.md §6.2).

## Test & lint

```bash
cd backend
uv run pytest                 # tests
uv run ruff check .           # lint
uv run ruff format --check .  # formatting

cd ../frontend
npm run lint                  # oxlint
npm run build                 # type-check + production build
```

Or `make test` / `make lint` / `make format`.

## Configuration

> ⚠️ **Temporarily disabled: per-step time limit.** `challenge_step_window_s` defaults to `None`, so after a prompt there is no limit on how long the user may take to perform the action. The brief's 1.5 s felt too short during live testing while the action scores are still untuned. Every challenge still ends at the overall expiry (`challenge_expiry_s`, 30 s), so a photo fails with `EXPIRED` instead of `TIMEOUT`. Re-enable it before the evaluation (Phase 7) by setting e.g. `FACEKEY_CHALLENGE_STEP_WINDOW_S=2.5`. The window limits how long an attacker has to respond to a prompt, for example with a real-time deepfake.

All thresholds, weights and timings are in [`backend/facekey/config.py`](backend/facekey/config.py) and can be overridden in `backend/.env` with the `FACEKEY_` prefix (see [`backend/.env.example`](backend/.env.example)).

## Privacy

- Raw camera frames are never written to disk in the product flow.
- Only encrypted numerical templates are stored (Fernet; key from `.env`).
- The backend listens on localhost only.
- Never commit `.env`, model files, databases or recordings (all gitignored).

## Licensing note

InsightFace `buffalo_l` models are licensed for **non-commercial research use** only.
