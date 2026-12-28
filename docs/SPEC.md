# FaceKey — Specification

## 1. Overview
FaceKey is a **multi-layer face authentication system** that uses **voluntary facial actions as an extra security layer** on top of face recognition.

Face recognition alone can be fooled by a printed photo, a video replay, a mask or a deepfake. FaceKey adds a **random facial-action challenge**: after identity is verified, the user performs a short, unpredictable sequence of facial actions (e.g. *smile → raise eyebrows → open mouth*). A photo or pre-recorded video cannot answer a challenge it could not predict.

### 1.1 The three layers

| Layer | Question | Mechanism |
|---|---|---|
| 1. Identity | Who are you? | ArcFace face embedding compared with the enrolled template (cosine similarity). |
| 2. Liveness | Are you live? | Random challenge: 3 distinct actions out of 6, random order (6·5·4 = 120 sequences). Each action must be detected in the right order and time window. |
| 3. Behavior | Is it really you? | The intensity/timing curve of each performed action is compared with the user's enrolled "expression signature" using Dynamic Time Warping (DTW). |

### 1.2 Core design principle
**FaceKey verifies voluntary facial ACTIONS, never EMOTIONS.** A smile is a muscle movement performed on request, not evidence that the user is happy. There is no emotion classification anywhere in the product. (Barrett et al., 2019: emotions cannot be reliably inferred from facial movements.)

### 1.3 Non-functional requirements
- **Privacy by design:** raw frames are processed in memory and discarded; no frames or video are written to disk in the product flow. Only encrypted numerical templates are stored.
- **Local execution:** the backend runs on the user's machine (localhost); face data does not leave the device.
- **Risk-based use:** the challenge protects high-risk actions (e.g. confirming a money transfer on a demo page), not every login.
- **Accessibility:** users can disable actions they cannot perform (e.g. facial palsy) at enrollment; a PIN fallback exists.
- **Server never trusts the client:** the browser only sends frames. All detection, timing and decisions are on the backend. The client never chooses the challenge and never reports "passed".
- **Configurability:** every threshold, weight and timing is defined in `config.py` and overridable via `.env`.

## 2. Technology stack

**Backend (Python 3.11, managed with uv / `pyproject.toml`)**
- FastAPI + Uvicorn; WebSockets for frame streaming
- MediaPipe Face Landmarker (Tasks API, `face_landmarker.task`, `output_face_blendshapes=True`) → 52 ARKit-style blendshape scores (0–1) per frame, approximating FACS action units
- InsightFace `buffalo_l` (ArcFace) on onnxruntime CPU for identity embeddings. Only its *detection* and *recognition* models are loaded; the age/gender model in the pack is never used.
- numpy, OpenCV (frame decoding). MediaPipe already depends on `opencv-contrib-python`, so that build is used. Installing `opencv-python-headless` as well would conflict, because both provide the `cv2` module.
- DTW in numpy (or `dtaidistance`)
- SQLite via SQLModel
- cryptography (Fernet) for template encryption; key from environment
- pydantic-settings (`.env`)
- pytest, ruff

**Frontend**
- React + TypeScript + Vite, Tailwind CSS
- Camera via `getUserMedia`; frames drawn to a canvas, encoded as JPEG (~640×480, ~15 fps), sent over WebSocket
- Dev-only debug overlay with live blendshape/action bars and detector state

**Notes**
- MediaPipe requires Python ≤ 3.12 → Python 3.11 is used.
- InsightFace `buffalo_l` models are licensed for non-commercial research use only (fine for this project). InsightFace ≥ 2.1 ships a pure-Python wheel, so no C++ build tools are needed. It also installs `opencv-python` next to MediaPipe's `opencv-contrib-python`; both are the same version and `cv2` works.
- The research paper describes an AU model trained on BP4D/DISFA with meta-learning (MAML). Those datasets need license agreements, so the **MVP uses MediaPipe blendshapes as the AU detector**, personalized with per-user calibration thresholds. A trained AU model and MAML are research extensions.

## 3. The six facial actions

| Action id | Instruction | Blendshapes | ≈ AU |
|---|---|---|---|
| `SMILE` | "Smile" | mouthSmileLeft, mouthSmileRight (+ cheekSquintLeft/Right) | AU6 + AU12 |
| `RAISE_EYEBROWS` | "Raise your eyebrows" | browInnerUp, browOuterUpLeft, browOuterUpRight | AU1 + AU2 |
| `FROWN` | "Frown" | browDownLeft, browDownRight | AU4 |
| `OPEN_MOUTH` | "Open your mouth" | jawOpen | AU25 + AU26 |
| `CLOSE_EYES` | "Close your eyes" | eyeBlinkLeft, eyeBlinkRight | AU43 |
| `HALF_SMILE` | "Smile with one side" | mouthSmileLeft vs mouthSmileRight (asymmetry) | AU12 unilateral |

All definitions live in one module, `facekey/core/actions.py`. Each action has:
- an **activation score function**: blendshapes → 0..1;
- a list of **conflicting actions** used for the specificity check.

Beware of camera mirroring when interpreting left/right blendshapes.

## 4. Backend logic

### 4.1 Enrollment
1. User creates an account (username + PIN for fallback).
2. **Identity:** capture ~20 neutral-face frames; average the L2-normalized ArcFace embeddings into an identity template.
3. **Neutral baseline:** record resting blendshape levels.
4. **Actions:** for each enabled action, the user performs it **5 times** (guided). Each repetition's activation curve (onset → apex → offset) is stored.
5. **Per-user calibration:**
   - activation threshold per action (e.g. 50% of the user's mean peak, with an absolute minimum),
   - typical reaction time,
   - signature acceptance threshold (from leave-one-out DTW distances between the user's own repetitions).
6. Encrypt and store everything. No images are stored.

**Implementation** (`enrollment.py`, pure state machine `IDENTITY → ACTIONS → DONE` / `FAILED`):
- Only neutral frames with exactly one face count towards the template and the baseline. If a different face appears during the capture, the capture starts again.
- Each repetition is a **one-step challenge run through the real verifier**, with the new identity template. Enrolled and authentication curves are recorded under the same rules, and nobody else can contribute repetitions. There is no per-step window, only `enrollment_rep_timeout_s`.
- A failed repetition is repeated. After `enrollment_max_failed_reps` failures in a row the enrollment fails and names the action, so the user can disable it.
- At least `challenge_length` enabled actions are required (`NotEnoughActionsError`, PIN fallback only).
- The neutral baseline is recorded but **not used in any decision yet**.

### 4.2 Authentication (challenge–response)
1. Client opens a WebSocket session. Server creates a **challenge** using `secrets`: random nonce, 3 distinct actions from the user's enabled set in random order, expiry time, per-step time windows.
2. Server checks **identity** on the first frames (cosine similarity ≥ threshold), then re-checks **every ~5th frame** that it is the same person and that **exactly one face** is visible.
3. For each step the server tells the client which instruction to show (after a small random delay). The user must:
   - start from neutral;
   - reach the action's threshold inside the window (brief: ~1.5 s, configurable; **currently disabled**, see the note in §4.3);
   - not react impossibly fast (reaction < ~150 ms is suspicious → fail);
   - keep conflicting actions low (**specificity check**: "doing every face at once" fails);
   - return to neutral before the next step.
4. **Behavior layer:** each performed action curve is compared with the user's enrolled curves via DTW → signature score.
5. **Decision:** the challenge is a hard gate (fail → deny). If passed, `fused = w_id · identity_score + w_sig · signature_score` (defaults 0.6 / 0.4) must be ≥ threshold.
6. Log the attempt (scores, timings, result; **no images**). Lock out after N failed attempts; offer PIN fallback.

**Signature score** (`signature.py`):
1. *Curve:* the uninterrupted stretch above the neutral level around the apex, from onset to offset, resampled to `signature_curve_points` points. Intensity is not rescaled, because it is part of the signature.
2. *Distance:* normalized DTW distance (Sakoe-Chiba band `signature_dtw_band`) + `signature_duration_weight` · |ln(duration ratio)|. The distance to the user is the median over the enrolled repetitions.
3. *Per-user threshold:* mean + `signature_threshold_std` · std of the leave-one-out distances, limited to [`signature_threshold_min`, `signature_threshold_max`].
4. *Score per step:* `1 − distance / (2 · threshold)`, clipped to 0..1, so the threshold itself scores 0.5. The signature score is the mean over the steps. Reaction time is stored but not scored.

**Identity score** (`fusion.py`): the mean similarity of the attempt, mapped linearly so `identity_threshold` → 0.5 and `identity_full_similarity` → 1.0 (clipped). A raw cosine cannot be fused directly, since the same person rarely gets close to 1.

**Known limitations:**
- Action scores are clipped at 1.0 (`SCORE_RANGES` ceilings). Two people who both exceed the ceiling look equally strong, which weakens the signature. Tune the ceilings so that normal peaks stay below 1.
- With a perfect identity score and the default weights, a signature score of 0.25 is enough to be accepted. Weights, thresholds and limits are initial defaults, checked on simulated people only; tune them on real data (Phase 7).

### 4.3 Verifier architecture
The verification logic is a **pure-Python state machine that consumes timestamped `FrameFeatures`** (timestamp, face count, blendshapes, optional embedding). It contains no FastAPI and no camera access. This makes it unit-testable with synthetic data and lets the evaluation harness feed recorded videos through exactly the same code.

Timestamps are the **server's** monotonic receive time, never a time sent by the client.

**States per step:** `WAIT_NEUTRAL` → (neutral for `neutral_min_duration_s`) → `DELAY` (random prompt delay, must stay neutral; moving restarts the wait) → `ACTION` (prompt shown) → (target ≥ threshold within the window, held for `action_min_hold_s`) → `RETURN_NEUTRAL` → next step's `DELAY`, or `PASSED`. With an identity template the verifier starts in `IDENTIFYING` until a matching embedding arrives.

**Failure reasons** (any one ends the challenge):

| Reason | When |
|---|---|
| `EXPIRED` | overall challenge time limit passed |
| `FRAME_GAP` | no frame for more than `max_frame_gap_s` |
| `MULTIPLE_FACES` | face count > 1 (max of MediaPipe and InsightFace counts) |
| `FACE_LOST` | no face for more than `face_lost_max_s` (no-face frames never count as neutral) |
| `IDENTITY_MISMATCH` | an embedding's similarity to the template < `identity_threshold` |
| `IDENTITY_NOT_CHECKED` | no embedding for more than `identity_max_gap_s` |
| `NO_NEUTRAL` | face not neutral (before a prompt / after an action) within `neutral_timeout_s` |
| `WRONG_ACTION` | a conflicting action reached its threshold while the target was still neutral |
| `TOO_FAST` | movement started < `challenge_min_reaction_s` after the prompt |
| `NOT_SPECIFIC` | a conflicting action ≥ `specificity_max_conflict` while the target was active |
| `TIMEOUT` | target not reached within the step window (or only as a one-frame spike). *Not raised while the window is disabled.* |

Each completed step records prompt/onset/reach/completion times, peak score, max conflict and the activation **curve** (seconds since prompt, score), used by the behavior layer (§4.2).

> ⚠️ **Temporarily disabled: per-step time limit.** `challenge_step_window_s` defaults to `None`, so after a prompt there is no limit on how long the user may take to perform the action. The brief's 1.5 s felt too short during live testing while the action scores are still untuned. Every challenge still ends at the overall expiry (`challenge_expiry_s`, 30 s), so a photo fails with `EXPIRED` instead of `TIMEOUT`. Re-enable it before the evaluation (Phase 7) by setting e.g. `FACEKEY_CHALLENGE_STEP_WINDOW_S=2.5`. The window limits how long an attacker has to respond to a prompt, for example with a real-time deepfake.

### 4.4 Storage
SQLite tables (`storage/models.py`): `User`, `IdentityTemplate`, `ActionProfile`, `AuthAttempt`. There is no column for images.
- Identity template, neutral baseline, action profiles and the PIN hash are **Fernet-encrypted** with `FACEKEY_ENCRYPTION_KEY`. Each value is bound to its user and purpose, so copying an encrypted template into another user's row does not work. Without a valid key the API answers `NO_ENCRYPTION_KEY` (503); there is no unencrypted fallback.
- PINs (at least `pin_min_length` digits) are hashed with salted scrypt.
- Deleting an account removes its rows from all tables, including the attempt log. SQLite overwrites the deleted data (`secure_delete`).
- `AuthAttempt` is not encrypted. It holds time, method, result, reason, scores and reaction times.

**Lockout:** after `max_failed_attempts` failures in a row the method is locked for `lockout_duration_s`. Face and PIN are counted separately, so the PIN stays available as a fallback and cannot be guessed without limit either. A correct PIN also lifts a face lock. Locks survive a restart.

### 4.5 API
REST (errors are `{"code", "message", "retry_after_s"?, "field"?}`; invalid input is `INVALID_INPUT` with the `field`, and never repeats the value):

| Request | Purpose |
|---|---|
| `GET /api/config` | what the web page needs: PIN length, challenge length, debug mode (no thresholds) |
| `GET /api/actions` | the six actions with their instructions |
| `POST /api/users` | create an account: `username`, `pin`, `enabled_actions` |
| `GET /api/users/{username}` | enabled actions, `enrolled`, `can_use_face` |
| `DELETE /api/users/{username}` | delete all data; PIN in the `X-FaceKey-PIN` header |
| `POST /api/auth/pin` | PIN fallback; with `transfer_id` it returns an `approval` |
| `POST /api/bank/transfers` | demo bank: prepare a transfer (`username`, `recipient`, `amount_cents`) |
| `POST /api/bank/transfers/{id}/confirm` | demo bank: execute it, needs the `approval` |

WebSockets `/ws/enroll` and `/ws/auth`:
1. Client: `{"type": "start", "username", "pin"?, "actions"?, "transfer_id"?}`. Enrollment requires the PIN; `actions` optionally replaces the enabled actions. `transfer_id` (authentication only) names the demo transfer to approve.
2. Server: `{"type": "ready", ...}` once the models are loaded.
3. Client: JPEG frames as binary messages, nothing else. Server: a `status` message with the current instruction after every analyzed frame.
4. Server: `result`, or `error` with a `code`, then it closes the connection.

Rules:
- Frames are timestamped on arrival with the server's clock. If they arrive faster than they can be analyzed, only the newest is kept.
- The client learns only the current instruction. Scores are sent only with `FACEKEY_DEBUG=true`.
- Once the first instruction has been shown, the attempt counts. Disconnecting is logged as `ABORTED` and counts as a failure, otherwise an attacker could retry until a convenient challenge comes up.
- One session per user at a time, for the same reason.
- Connections from web pages whose origin is not in `cors_origins` are refused (CORS does not cover WebSockets).
- Frame size is limited, and image dimensions are checked before decoding.

**Approvals** (`approvals.py`): the server never relies on the browser saying "accepted". A successful face or PIN check for a `transfer_id` issues a random token that
- is bound to that user and that transfer (the stored transfer cannot be changed afterwards);
- works once, for at most `approval_ttl_s`; a wrong use also consumes it;
- exists only in memory, so a restart cancels all approvals and pending transfers.

**Known limitation:** the demo bank has no login of its own, so anybody who can reach the local backend can *prepare* a transfer for a username. Executing it still needs that user's face or PIN.

### 4.6 Web page (`frontend/`)
- **Set up** (`#/enroll`): privacy notice with consent → account → choice of actions → guided capture. A failed action leads back to the choice of actions. With fewer than `challenge_length` actions the account is PIN-only. An existing account can capture the face again.
- **Demo bank** (`#/bank`): "Confirm transfer" prepares the transfer, runs the authentication screen (instruction, step progress, countdown, PIN fallback) and confirms with the approval.
- **Account** (`#/account`): what is stored, and deletion of all data.
- The countdown shows the overall expiry, plus the per-step limit when `challenge_step_window_s` is set. It is display only; the server decides.
- With `FACEKEY_DEBUG=true` an overlay shows the live action scores, the verifier state and the final scores.
- The page runs on port 5173 only (`strictPort`), because the backend refuses WebSockets from other origins.

## 5. Repository structure

```
FaceKey/
  CLAUDE.md                 # rules + context for every Claude Code session
  README.md                 # setup + run instructions
  TODO.md                   # phases with checkboxes (source of truth for progress)
  Makefile
  docs/
    SPEC.md                 # this document
    ARCHITECTURE.md         # components + data flow (mermaid)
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
        runtime.py          # shared state: settings, database, models
        errors.py           # internal errors -> client errors
        frames.py           # JPEG -> FrameFeatures
        streaming.py        # WebSocket protocol shared by both sockets
        routes_users.py
        approvals.py        # single-use proof of authentication
        transfers.py        # pending demo bank transfers
        routes_bank.py
        ws_enroll.py
        ws_auth.py
    models/                 # downloaded model files (gitignored)
    research/               # evaluation only, never imported by facekey
      consent.py, dataset.py  # consent text, recordings and their deletion
      recorder.py, replay.py  # record a session, verify it again
      analysis.py, metrics.py, report.py
      tuning.py, plan.py, quality.py  # Phase 7b
    scripts/
      download_models.py
      record_session.py     # research recordings (with consent)
      tune.py               # suggests score ranges
      live_debug.py         # OpenCV webcam window with live blendshape bars
      evaluate.py           # offline evaluation harness
    tests/
  frontend/                 # Vite React TS app
    src/
      lib/                  # API client, WebSocket stream, texts
      hooks/                # camera, face stream, routing
      components/           # camera session, verification, countdown, debug overlay
      pages/                # home, enrollment, demo bank, account
```

## 6. Evaluation (research, Phase 7)
Split into 7a (tools), 7b (tuning and recordings) and 7c (experiments and results); see TODO.md.

### 6.1 Research mode
`backend/research/` and `scripts/record_session.py` are separate from the product: `facekey` never imports them. It is the only code that writes images, and only to `data/` (gitignored).
- Participants have a code (`P01`), never a name. Without consent on file nothing can be recorded. Attacks and deepfakes of a person need their separate consent.
- A recording stays in memory until somebody confirms that it may be kept.
- Recordings and cached face embeddings in `data/` are **not encrypted** (the consent text says so). Use an encrypted disk.
- Withdrawing consent deletes the person and every session they performed or were claimed in.
- Frames are encoded and analyzed as in the product. During a recorded authentication the identity is not checked live, so that impostor recordings do not stop at the first frame.

### 6.2 Replay
`scripts/evaluate.py` feeds the recorded frames through the product's analysis, verifier and decision with the **current** settings. A person reacts to the prompts they saw, so a replay is only valid if the same prompts appear at the same time (± `research_prompt_tolerance_s`). Otherwise the attempt is `MISALIGNED`; if the recording ends before a verdict it is `INCONCLUSIVE`. Both are reported and left out of the rates.
- Can be changed after recording: identity, signature and fusion thresholds, a shorter step window or expiry.
- Usually needs new recordings: neutral level, neutral duration, activation thresholds, `SCORE_RANGES`.

### 6.3 Tuning and study plan (7b)
- **Calibration** (`CalibrationDriver`): the instructions follow a fixed clock instead of the detection. An enrollment cannot be used for tuning, because it only continues if the present ranges already understand the face.
- **`scripts/tune.py`** compares the raw action values while relaxed and while performing, and suggests `SCORE_RANGES` (fitted to the configured neutral level and minimum threshold) and conflicts to remove. The preview judges each person with ranges made from the others. Nothing is changed automatically.
- **Groups:** a participant is in the tuning or the test group, never both. The evaluation leaves out the tuning group.
- **Plan** (`plan.py`): number of attempts per condition. Only one condition is changed and noted at a time. Denied attempts count like accepted ones.
- **Quality check** (`quality.py`): technical only, it never mentions whether the person was accepted. Discarded recordings are counted and reported.
- The procedure for the team is in [STUDY_PROTOCOL.md](STUDY_PROTOCOL.md).

### 6.4 Measures
| Measure | Definition here |
|---|---|
| FRR / FAR | genuine attempts denied / impostor attempts accepted, for each system |
| Impostor attempts | recorded ones, plus every genuine session evaluated against each other enrolled person ("cross comparison") |
| EER | of the face similarity, the signature score and the fused score (0 if the challenge failed) |
| APCER / BPCER | the challenge alone, ignoring the identity: attacks passed (worst type) / genuine attempts failed |
| IAPAR | attacks accepted by a whole system |
| F1 per action | strongest action after each prompt vs the requested one, genuine sessions |

All rates have 95 % Wilson intervals. They treat attempts as independent, which attempts of the same person are not, so the real uncertainty is larger.

### 6.5 Experiments
- **E1–E3:** face recognition only, + challenge, full system, on the same attempts.
- **E4 robustness:** by recording condition (light, head angle, distance).
- **E5 fairness:** by self-reported group.
- **E6 usability:** authentication time and System Usability Scale.
- **Attack scenarios:** printed photo, photo on screen, video replay (incl. actions in a different order), mask (if possible), deepfake reenactment (consented, deleted afterwards).

## 7. Definition of done (MVP)
A user can enroll on the web page, then confirm a protected action by passing identity + a random 3-action challenge + signature check in about 5–8 seconds; a printed photo and a replayed video of the user are rejected; no images are stored; all core logic is covered by tests; the README explains how to run everything.
