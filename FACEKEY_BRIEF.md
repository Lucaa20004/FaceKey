# FaceKey — Project Brief for Claude Code

You are helping a student team (Team FaceKey) implement a research prototype called **FaceKey**. This repository is currently empty. Read this whole brief before doing anything, then follow the "How to work" section.

---

## 1. What FaceKey is

FaceKey is a **multi-layer face authentication system** that uses **voluntary facial actions as an extra security layer** on top of normal face recognition.

Normal face recognition can be fooled by a printed photo, a video replay, a mask or a deepfake. FaceKey adds a **random facial-action challenge**: after the user's identity is verified, the system asks them to perform a short, unpredictable sequence of facial actions (for example: *smile → raise eyebrows → open mouth*). A photo or a pre-recorded video cannot answer a challenge it could not predict.

### The three layers

| Layer | Question | How |
|---|---|---|
| 1. Identity | Who are you? | Face recognition: face embedding compared with the enrolled template (cosine similarity). |
| 2. Liveness | Are you live? | Random challenge of 3 actions chosen from 6, in random order (6·5·4 = 120 sequences). Each action must be detected in the right order and time window. |
| 3. Behavior | Is it really you? | The intensity/timing curve of each performed action is compared with the user's personal "expression signature" recorded at enrollment (Dynamic Time Warping). |

### Core design principle (very important)
**FaceKey verifies voluntary facial ACTIONS, never EMOTIONS.** A smile is treated as a muscle movement performed on request, not as evidence that the user is happy. Do not add emotion classification anywhere in the product. (Basis: Barrett et al., 2019: emotions cannot be reliably inferred from facial movements.)

### Other requirements
- **Privacy by design:** raw camera frames are processed in memory and discarded. Never write frames or video to disk in the product flow. Only encrypted numerical templates are stored.
- **Runs locally:** the backend runs on the user's own machine (localhost), so face data does not leave the device.
- **Risk-based use:** the challenge is used for high-risk actions (e.g. confirming a money transfer in a demo page), not for every login.
- **Accessibility:** users who cannot perform some actions (e.g. facial palsy) can disable them at enrollment, and there is a PIN fallback.
- **Server never trusts the client:** the browser only sends camera frames. All detection, timing and decisions happen on the backend. The client never chooses the challenge and never reports "passed".

---

## 2. Technology stack

**Backend (Python 3.11)**
- Package/env manager: **uv** (`pyproject.toml`)
- API: **FastAPI** + **Uvicorn**, **WebSockets** for streaming frames
- Facial actions: **MediaPipe Face Landmarker** (Tasks API, `face_landmarker.task` model, `output_face_blendshapes=True`). It returns 52 ARKit-style blendshape scores (0–1) per frame, which closely correspond to FACS action units.
- Face recognition: **InsightFace** (`buffalo_l`, ArcFace embeddings) on **onnxruntime** (CPU)
- Numerics: **numpy**, **opencv-python-headless** (frame decoding)
- Signature matching: Dynamic Time Warping (implement in numpy, or use `dtaidistance`)
- Storage: **SQLite** via **SQLModel**
- Encryption of templates: **cryptography** (Fernet), key from an environment variable
- Config: **pydantic-settings** (`.env`)
- Tests: **pytest**; lint/format: **ruff**

**Frontend**
- **React + TypeScript + Vite**
- **Tailwind CSS**
- Camera via `getUserMedia`; frames drawn to a canvas, encoded as JPEG (~640×480, ~15 fps) and sent over WebSocket
- A dev-only debug overlay showing live blendshape bars and detector state

**Dev tools:** git, a `Makefile` or simple scripts for `dev`, `test`, `lint`.

Notes:
- MediaPipe needs Python ≤ 3.12, so use **Python 3.11**.
- InsightFace's `buffalo_l` models are licensed for non-commercial research use (fine for this project). If `pip install insightface` fails on Windows, it needs Microsoft C++ Build Tools.
- The research paper describes an AU model trained on BP4D/DISFA with meta-learning (MAML). Those datasets require license agreements, so the **MVP uses MediaPipe blendshapes as the action-unit detector** and personalizes with per-user calibration thresholds. A trained AU model and MAML are research extensions (see upcoming todos).

---

## 3. The six facial actions (MediaPipe blendshapes ≈ AUs)

| Action id | Instruction shown | Blendshapes used | Approx. AU |
|---|---|---|---|
| `SMILE` | "Smile" | mouthSmileLeft, mouthSmileRight (+ cheekSquintLeft/Right) | AU6 + AU12 |
| `RAISE_EYEBROWS` | "Raise your eyebrows" | browInnerUp, browOuterUpLeft, browOuterUpRight | AU1 + AU2 |
| `FROWN` | "Frown" | browDownLeft, browDownRight | AU4 |
| `OPEN_MOUTH` | "Open your mouth" | jawOpen | AU25 + AU26 |
| `CLOSE_EYES` | "Close your eyes" | eyeBlinkLeft, eyeBlinkRight | AU43 |
| `HALF_SMILE` | "Smile with one side" | mouthSmileLeft vs mouthSmileRight (asymmetry) | AU12 unilateral |

Put these definitions in ONE module (`actions.py`) so they are easy to tune. Each action has: an activation score function (from blendshapes → 0..1), and a list of "conflicting" actions used for the specificity check. Beware of camera mirroring for left/right.

---

## 4. How a FaceKey check works (backend logic)

### 4.1 Enrollment
1. User creates an account (username + PIN for fallback).
2. **Identity:** capture ~20 frames of the neutral face; average the ArcFace embeddings into an identity template.
3. **Neutral baseline:** record the user's resting blendshape levels.
4. **Actions:** for each enabled action, the user performs it **5 times** (guided). For each repetition store the activation curve (onset → apex → offset).
5. Compute per-user calibration from enrollment: activation threshold per action (e.g. 50% of the user's mean peak, with an absolute minimum), typical reaction time, and the signature acceptance threshold (from leave-one-out DTW distances between the user's own repetitions).
6. Encrypt and store everything. Store no images.

### 4.2 Authentication (challenge-response)
1. Client opens a WebSocket session. Server creates a **challenge**: a random nonce, 3 distinct actions from the user's enabled set in random order, an expiry time, and per-step time windows. Use `secrets`, not `random`.
2. Server checks **identity** on the first frames (cosine similarity ≥ threshold) and keeps checking **every ~5th frame** that it is the same person and that **exactly one face** is visible.
3. For each step the server tells the client which instruction to show (with a small random delay before each prompt). The user must:
   - start from neutral,
   - reach the action's threshold inside the window (default ~1.5 s, configurable),
   - not react impossibly fast (reaction < ~150 ms is suspicious),
   - keep conflicting actions low (**specificity check**, so "doing every face at once" fails),
   - return to neutral before the next step.
4. The **behavior layer** compares each performed action curve with the user's enrolled curves using DTW → signature score.
5. **Decision:** the challenge is a hard gate (fail → deny). If it passes, fused score = `w_id · identity_score + w_sig · signature_score` (defaults 0.6 / 0.4, configurable) must be ≥ threshold.
6. Log the attempt (scores, timings, result; **no images**). Lock out after N failed attempts; offer the PIN fallback.

Build the verification logic as a **pure-Python state machine that consumes timestamped frame features** (no FastAPI, no camera inside it). This makes it unit-testable with synthetic data and lets the evaluation harness feed recorded videos through exactly the same code.

---

## 5. Suggested repository structure

```
FaceKey/
  CLAUDE.md                 # rules + context for every Claude Code session
  README.md                 # setup + run instructions
  TODO.md                   # phases with checkboxes (source of truth for progress)
  docs/
    SPEC.md                 # this brief, cleaned up
    ARCHITECTURE.md         # components + data flow diagram (mermaid)
  backend/
    pyproject.toml
    .env.example
    facekey/
      config.py
      core/
        frame_features.py   # dataclass: timestamp, n_faces, blendshapes, embedding (optional)
        face_analyzer.py    # MediaPipe wrapper -> FrameFeatures
        identity.py         # InsightFace embeddings + cosine similarity
        actions.py          # action definitions & scoring
        challenge.py        # random challenge generation
        verifier.py         # challenge state machine (pure logic)
        signature.py        # curves, DTW, per-user thresholds
        fusion.py           # final decision
        enrollment.py
      storage/
        models.py           # SQLModel tables
        crypto.py           # Fernet encrypt/decrypt of templates
        repository.py
      api/
        main.py             # FastAPI app
        routes_users.py
        ws_enroll.py
        ws_auth.py
    models/                 # downloaded model files (gitignored)
    scripts/
      download_models.py
      live_debug.py         # OpenCV webcam window with live blendshape bars
      evaluate.py           # offline evaluation harness (later phase)
    tests/
  frontend/
    (Vite React TS app)
```

---

## 6. How to work

1. First create: `CLAUDE.md`, `docs/SPEC.md`, `TODO.md` (with **all** phases below as checkboxes), `.gitignore`, `README.md`.
2. Use your **todo list** for the current phase. Mark items in progress/done as you go and keep `TODO.md` in sync.
3. Work **one phase at a time**. At the end of each phase: run tests and lint, summarize what was done and how to run it, **commit** with a clear message, and **stop and wait for my approval** before starting the next phase.
4. Ask me before adding big dependencies that are not listed above or before changing the architecture.
5. Write tests for all core logic. Prefer small, readable modules with type hints and docstrings.
6. Put every threshold and timing in `config.py` (overridable from `.env`), never hard-coded inside the logic.
7. Never commit model files, `.env`, databases or recorded videos.

`CLAUDE.md` must contain: the one-paragraph project description, the "actions not emotions" rule, the privacy rules, the "server never trusts the client" rule, the stack, how to run/test/lint, and the "one phase at a time, stop for approval" workflow.

---

## 7. INITIAL TODOS (do these now, phase by phase)

### Phase 0 — Project setup
- [ ] Create `CLAUDE.md`, `docs/SPEC.md`, `TODO.md`, `README.md`, `.gitignore`
- [ ] Backend skeleton with uv (Python 3.11), FastAPI app with `GET /health`
- [ ] `config.py` with pydantic-settings and `.env.example`
- [ ] `scripts/download_models.py` (MediaPipe `face_landmarker.task`; InsightFace `buffalo_l` downloads itself on first use into `backend/models/`)
- [ ] pytest + ruff configured; one passing test
- [ ] Frontend skeleton: Vite + React + TS + Tailwind, a page that shows the webcam feed and calls `/health`
- [ ] README: how to install and run backend and frontend
- [ ] Commit, stop for review

### Phase 1 — Facial action detection
- [ ] `FrameFeatures` dataclass
- [ ] `face_analyzer.py`: MediaPipe Face Landmarker in VIDEO mode → face count + 52 blendshapes per frame
- [ ] `actions.py`: the 6 actions with scoring and conflict lists
- [ ] `scripts/live_debug.py`: webcam window showing the score of each action live (to tune by hand)
- [ ] Unit tests for action scoring with synthetic blendshape dictionaries
- [ ] Commit, stop for review

### Phase 2 — Identity layer
- [ ] `identity.py`: InsightFace face detection + ArcFace embedding, cosine similarity
- [ ] Build an identity template from N frames (mean of normalized embeddings)
- [ ] Add identity similarity to `live_debug.py` (compare with a quickly captured template)
- [ ] Tests (embedding normalization, similarity, template averaging; mock the model where needed)
- [ ] Commit, stop for review

### Phase 3 — Challenge engine (pure logic)
- [ ] `challenge.py`: secure random generation (3 of the enabled actions, nonce, expiry, windows)
- [ ] `verifier.py`: state machine over timestamped `FrameFeatures` (neutral → prompt → action → neutral), with checks for order, time window, too-fast reaction, specificity, single face, identity continuity
- [ ] Tests with synthetic sequences: correct sequence passes; wrong order fails; no movement (photo) fails; all actions at once fails; timeout fails; too-fast fails; second face appears fails; identity changes mid-challenge fails
- [ ] Commit, stop for review

---

## 8. UPCOMING TODOS (put them in TODO.md, do NOT start them yet)

### Phase 4 — Enrollment & behavior signature
- [ ] Enrollment logic: neutral baseline, 5 reps per action, curve extraction (onset/apex/offset)
- [ ] `signature.py`: normalized curves, DTW distance, per-user thresholds via leave-one-out
- [ ] `fusion.py`: hard challenge gate + weighted identity/signature score
- [ ] Tests

### Phase 5 — Storage & API
- [ ] SQLModel tables: User, IdentityTemplate, ActionProfile, AuthAttempt (no images)
- [ ] Fernet encryption of all templates; key from `.env`
- [ ] REST: create user, list enabled actions, delete account (removes all data)
- [ ] WebSocket `/ws/enroll` and `/ws/auth` (frames in, instructions/status out)
- [ ] Lockout after N failed attempts; PIN fallback endpoint
- [ ] API tests

### Phase 6 — Frontend flows
- [ ] Enrollment wizard (account, choose actions you can perform, identity capture, guided action reps)
- [ ] Authentication screen: big instruction text, countdown per step, progress for 3 steps, result screen
- [ ] Demo "protected action" page for a fictional bank (e.g. "Confirm transfer" triggers FaceKey)
- [ ] Dev debug overlay (live action scores, verifier state)
- [ ] Clear privacy notice at enrollment (what is stored, what is not)

### Phase 7 — Evaluation harness (research)
- [ ] Separate **research mode** that, only with explicit consent, records sessions to a local `data/` folder (never in the product flow)
- [ ] `scripts/evaluate.py`: feeds recorded videos through the same verifier, outputs FAR, FRR, EER, APCER, BPCER (ISO/IEC 30107-3), per-action F1, authentication time
- [ ] Attack scenarios: printed photo, photo on screen, video replay (including actions in a different order), mask (if possible), deepfake reenactment (consented, deleted afterwards)
- [ ] Experiments E1–E6: face recognition only vs + challenge vs full system; robustness (light, head angle, distance); fairness (error rates per demographic group); usability (SUS questionnaire page, average time)
- [ ] Results report (tables + charts) for the paper

### Later / optional extensions
- [ ] Passive liveness check (screen/print artefacts) as an extra signal
- [ ] Compare MediaPipe blendshapes with a trained AU detector (e.g. LibreFace or OpenGraphAU)
- [ ] Few-shot personalization experiment (MAML, Lee et al. 2019) if BP4D/DISFA access is granted
- [ ] Depth camera support (e.g. iPhone TrueDepth / ARKit) against flat attacks
- [ ] Injection-attack mitigations (virtual camera detection, signed capture) — document as a known limitation if not done
- [ ] Mobile version (on-device MediaPipe)
- [ ] Docker Compose for one-command start; GitHub Actions CI running tests and lint

---

## 9. Definition of done for the MVP
A user can enroll on the web page, then confirm a protected action by passing identity + a random 3-action challenge + signature check in about 5–8 seconds; a printed photo and a replayed video of the user are rejected; no images are stored; all core logic is covered by tests; README explains how to run everything.

Start now with **Phase 0**.
