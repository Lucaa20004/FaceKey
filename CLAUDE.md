# CLAUDE.md — FaceKey

## What this project is
FaceKey is a research prototype of a **multi-layer face authentication system** built by Team FaceKey. On top of normal face recognition (Layer 1 — *identity*, ArcFace embedding vs. enrolled template), it asks the user to perform a short, **unpredictable sequence of 3 voluntary facial actions** chosen from 6 (Layer 2 — *liveness*, 120 possible sequences), and compares how each action was performed with the user's personal "expression signature" recorded at enrollment using Dynamic Time Warping (Layer 3 — *behavior*). A printed photo, replayed video, mask or deepfake cannot answer a challenge it could not predict. The challenge is used for high-risk actions (e.g. confirming a transfer), not for every login.

The full specification is in [docs/SPEC.md](docs/SPEC.md). Progress is tracked in [TODO.md](TODO.md) (source of truth).

## Non-negotiable rules
1. **Actions, not emotions.** FaceKey verifies voluntary facial *actions* (muscle movements performed on request), never emotions. A smile is a movement, not evidence of happiness. **Never add emotion classification** anywhere in the product or name things after emotions. (Barrett et al., 2019.)
2. **Privacy by design.**
   - Raw camera frames are processed in memory and discarded. **Never write frames or video to disk** in the product flow.
   - Only **encrypted numerical templates** (Fernet, key from env) are stored. No images, ever.
   - The backend runs locally (localhost); face data does not leave the device.
   - Recording is allowed only in the separate, explicit-consent research mode (Phase 7), into `data/`, never in the product flow.
3. **Server never trusts the client.** The browser only sends camera frames. All detection, timing, challenge selection and pass/fail decisions happen on the backend. The client never chooses the challenge and never reports "passed".
4. **No hard-coded thresholds.** Every threshold, weight and timing lives in `backend/facekey/config.py` (overridable from `.env`).
5. **Pure core logic.** The verifier is a pure-Python state machine consuming timestamped `FrameFeatures` — no FastAPI, no camera inside `core/`. This keeps it unit-testable and reusable by the evaluation harness.
6. Use `secrets` (not `random`) for anything security-relevant (challenges, nonces).
7. Accessibility: users may disable actions they cannot perform; PIN fallback exists.

## Stack
- **Backend:** Python 3.11, uv, FastAPI + Uvicorn (WebSockets), MediaPipe Face Landmarker (blendshapes), InsightFace `buffalo_l` on onnxruntime CPU, numpy, opencv-python-headless, SQLite via SQLModel, cryptography (Fernet), pydantic-settings, pytest, ruff.
- **Frontend:** React + TypeScript + Vite, Tailwind CSS, `getUserMedia` → canvas → JPEG (~640×480, ~15 fps) → WebSocket.
- Ask before adding big dependencies not listed here, or before changing the architecture.

## Layout
```
backend/   pyproject.toml, facekey/ (config, core/, storage/, api/), scripts/, tests/, models/ (gitignored)
frontend/  Vite React TS app
docs/      SPEC.md, ARCHITECTURE.md
```

## How to run / test / lint
From the repo root (requires `uv`, Node 20+, GNU make; or run the commands shown in the Makefile directly):
```
make install          # uv sync (backend) + npm install (frontend)
make models           # download MediaPipe face_landmarker.task into backend/models/
make backend          # uvicorn on http://127.0.0.1:8000  (GET /health)
make frontend         # vite dev server on http://localhost:5173
make test             # pytest
make lint             # ruff check + ruff format --check + frontend type-check/build
make format           # ruff format + ruff check --fix
```
Backend manually: `cd backend && uv run uvicorn facekey.api.main:app --reload`, `uv run pytest`, `uv run ruff check .`.

## Workflow
- Work **one phase at a time** (phases in TODO.md). Keep TODO.md checkboxes in sync as items are done.
- Write tests for all core logic. Small, readable modules with type hints and docstrings.
- At the end of each phase: run tests and lint, summarize what was done and how to run it, then **stop and wait for approval** before starting the next phase.
- **Do not `git commit` or `git push`.** The user commits to GitHub themselves; leave changes in the working tree.
- Never commit/stage model files, `.env`, databases (`*.db`, `*.sqlite`) or recorded videos/`data/`.
