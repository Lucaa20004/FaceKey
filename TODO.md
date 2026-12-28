# FaceKey — TODO

Source of truth for progress. Work one phase at a time; stop for approval after each phase.
Legend: `[x]` done · `[~]` in progress · `[ ]` not started

## Phase 0 — Project setup
- [x] Create `CLAUDE.md`, `docs/SPEC.md`, `TODO.md`, `README.md`, `.gitignore`
- [x] Backend skeleton with uv (Python 3.11), FastAPI app with `GET /health`
- [x] `config.py` with pydantic-settings and `.env.example`
- [x] `scripts/download_models.py` (MediaPipe `face_landmarker.task`; InsightFace `buffalo_l` downloads itself on first use into `backend/models/`)
- [x] pytest + ruff configured; one passing test
- [x] Frontend skeleton: Vite + React + TS + Tailwind, a page that shows the webcam feed and calls `/health`
- [x] README: how to install and run backend and frontend
- [x] Stop for review (user commits)

## Phase 1 — Facial action detection  (branch `phase-1-action-detection`)
- [x] `FrameFeatures` dataclass
- [x] `face_analyzer.py`: MediaPipe Face Landmarker in VIDEO mode → face count + 52 blendshapes per frame
- [x] `actions.py`: the 6 actions with scoring and conflict lists
- [x] `scripts/live_debug.py`: webcam window showing the score of each action live (to tune by hand)
- [x] Unit tests for action scoring with synthetic blendshape dictionaries
- [x] Merge rules: CI workflow (tests + lint on every PR), PR template, CONTRIBUTING.md, `make check`
- [x] Short docstring on every function (enforced by ruff `D1`)
- [ ] Hand-tune `SCORE_RANGES` and conflict lists with `live_debug.py` on real faces (team)
- [x] Stop for review (user commits)

## Phase 2 — Identity layer  (branch `phase-2-identity`)
- [x] `identity.py`: InsightFace face detection + ArcFace embedding, cosine similarity (only detection + recognition models loaded; no age/gender)
- [x] Build an identity template from N frames (mean of normalized embeddings) — `build_template`, `TemplateBuilder`, `template_consistency`
- [x] Add identity similarity to `live_debug.py` (compare with a quickly captured template)
- [x] Tests (embedding normalization, similarity, template averaging; mock the model where needed) + real-model tests on InsightFace's sample photos
- [x] CI downloads and caches `buffalo_l` so real-model tests run there too
- [ ] Try `live_debug.py` with real people: check same-person vs other-person similarity and tune `identity_threshold` (team)
- [x] Stop for review (user commits)

## Phase 3 — Challenge engine (pure logic)  (branch `phase-3-challenge`)
- [x] `challenge.py`: secure random generation (3 of the enabled actions, nonce, expiry, windows)
- [x] `verifier.py`: state machine over timestamped `FrameFeatures` (neutral → prompt → action → neutral), with checks for order, time window, too-fast reaction, specificity, single face, identity continuity
  - [x] Single-face check uses the **max** of MediaPipe's face count (every frame) and InsightFace's (every Nth frame) — `FrameFeatures.face_count`. Phase 2 found MediaPipe misses small/distant faces that InsightFace detects.
  - [x] Extra checks: one-frame spikes ignored (min hold), face lost too long, identity not checked often enough, stalled stream, challenge expiry, must relax after each action
- [x] Tests with synthetic sequences: correct sequence passes; wrong order fails; no movement (photo) fails; all actions at once fails; timeout fails; too-fast fails; second face appears fails; identity changes mid-challenge fails — plus video replay, frozen-expression photo, random challenges (honest users pass, attackers fail)
- [x] `live_debug.py`: press `c` to run a real random challenge on the webcam
- [ ] Try challenges live (`live_debug.py`, key `c`) and tune timings/thresholds (team)
- [x] Per-step time limit **temporarily disabled** (`challenge_step_window_s = None`): 1.5 s felt too short in live tests. Only the 30 s challenge expiry applies.
- [ ] **Re-enable the per-step time limit** (e.g. 2.5 s) once the action scores are tuned, and before Phase 7 evaluation
- [x] Stop for review (user commits)

## Phase 4 — Enrollment & behavior signature  (branch `phase4`)
- [x] Enrollment logic: neutral baseline, 5 reps per action, curve extraction (onset/apex/offset)
  - Enrollment must require at least `challenge_length` enabled actions (else only the PIN fallback is possible — `NotEnoughActionsError`)
  - The verifier already records each step's curve (`StepResult.curve`) and reaction time for the signature layer
- [x] `signature.py`: normalized curves, DTW distance, per-user thresholds via leave-one-out
- [x] `fusion.py`: hard challenge gate + weighted identity/signature score
- [x] Tests (incl. enroll → random challenge → decision with simulated people)
- [x] `live_debug.py`: press `s` to enroll, then `c` also shows the final decision
- [ ] Try enrollment live (`s`, then `c`) with several people; tune signature and fusion settings (team)
- [ ] Action scores clip at 1.0, which hides intensity differences between people: raise the `SCORE_RANGES` ceilings where normal peaks saturate (team, with the Phase 1 tuning)
- [ ] Decide whether to use the neutral baseline (recorded, not used in any decision yet)
- [x] Stop for review (user commits)

## Phase 5 — Storage & API  (branch `phase-5-storage-api`)
- [x] SQLModel tables: User, IdentityTemplate, ActionProfile, AuthAttempt (no images)
- [x] Fernet encryption of all templates; key from `.env`
- [x] REST: create user, list enabled actions, delete account (removes all data)
- [x] WebSocket `/ws/enroll` and `/ws/auth` (frames in, instructions/status out)
- [x] Lockout after N failed attempts; PIN fallback endpoint
- [x] API tests
- [x] Extra tests: crash/account deletion mid-challenge, frame dropping, looping video, real photo against the real models, no files written, CORS preflight
- [x] Stop for review (user commits)

## Phase 6 — Frontend flows  (branch `phase-6-frontend`)
- [x] Enrollment wizard (account, choose actions you can perform, identity capture, guided action reps)
- [x] Authentication screen: big instruction text, countdown per step, progress for 3 steps, result screen
- [x] Demo "protected action" page for a fictional bank (e.g. "Confirm transfer" triggers FaceKey)
  - The server must check the login itself (e.g. a short-lived single-use approval issued by `/ws/auth` and `/api/auth/pin`); never trust the browser saying "accepted"
- [x] Dev debug overlay (live action scores, verifier state)
- [x] Clear privacy notice at enrollment (what is stored, what is not)
- [x] Every REST error has the same form (`code`, `message`, `field`); `GET /api/config`
- [x] Account page: delete all data
- [ ] Try the whole flow with real people on a webcam (team)
- [~] Stop for review (user commits)

## Phase 7 — Evaluation (research)
Split into three parts, because the recordings need real people and a tuned system:
**7a** builds the tools, **7b** tunes the system and records people, **7c** runs the experiments and writes the results.

### Phase 7a — Evaluation tools  (branch `phase-7a-evaluation-harness`)
- [x] Separate **research mode** (`backend/research/`, `scripts/record_session.py`) that, only with explicit consent, records sessions to a local `data/` folder. The product never imports it (tested)
- [x] Consent on file per participant, with separate consent for attacks and deepfakes; withdrawing deletes every recording involving the person
- [x] `scripts/evaluate.py`: feeds recorded videos through the same verifier, outputs FAR, FRR, EER, APCER, BPCER (ISO/IEC 30107-3), per-action F1, authentication time
- [x] Recordings whose prompts would move under changed settings are detected and left out
- [x] Attack types: printed photo, photo on screen, video replay, mask, deepfake
- [x] Experiments E1–E6 in the report: face only vs + challenge vs full system (E1–E3), robustness by condition (E4), fairness by self-reported group (E5), time and SUS questionnaire (E6)
- [x] Report generator (Markdown tables, PNG/PDF charts, CSV), tested with simulated people
- [~] Stop for review (user commits)

### Phase 7b — Tuning and recordings
Tools (branch `phase-7b-tuning-tools`):
- [x] Calibration recordings on a fixed clock, and `scripts/tune.py`: suggests `SCORE_RANGES` and conflict lists, with a preview for people who were not used
- [x] Guided session (`record_session.py session P01`): consent, enrollment, all attempts, questionnaire; can be interrupted and continued
- [x] Technical quality check after each recording (frame rate, light, face size, usable for the evaluation); discarded recordings are counted
- [x] `record_session.py status`: what is still missing; fixed names for the conditions
- [x] Tuning group is left out of the results automatically; changed `SCORE_RANGES` are mentioned in the report
- [x] Draft of the study protocol: `docs/STUDY_PROTOCOL.md`
- [~] Stop for review (user commits)

Study (team, see the protocol):
- [ ] Supervisor checks the protocol and the consent text (`backend/research/consent.py`); ethics approval if required
- [ ] Pilot with one team member
- [ ] Tuning group: calibrations, then tune `SCORE_RANGES`, conflict lists and timings
- [ ] Re-enable the per-step time limit (see Phase 3), then freeze all settings
- [ ] Test group: full sessions, also with dim light, larger distance and turned head
- [ ] Record attacks: printed photo, photo on screen, video replay (including actions in a different order), mask (if possible), deepfake reenactment (consented, deleted afterwards)
- [ ] Record impostors
- [ ] Stop for review

### Phase 7c — Experiments and results
- [ ] Run E1–E6 on the recordings of the test group
- [ ] Results report (tables + charts) for the paper, including limitations
- [ ] Delete deepfakes (`record_session.py delete-attacks deepfake`), and all recordings at the end of the study
- [ ] Stop for review

## Later / optional extensions
- [ ] Passive liveness check (screen/print artefacts) as an extra signal
- [ ] Compare MediaPipe blendshapes with a trained AU detector (e.g. LibreFace or OpenGraphAU)
- [ ] Few-shot personalization experiment (MAML, Lee et al. 2019) if BP4D/DISFA access is granted
- [ ] Depth camera support (e.g. iPhone TrueDepth / ARKit) against flat attacks
- [ ] Injection-attack mitigations (virtual camera detection, signed capture) — document as a known limitation if not done
- [ ] Mobile version (on-device MediaPipe)
- [ ] Docker Compose for one-command start
- [x] GitHub Actions CI running tests and lint (added in Phase 1)
- [ ] `docs/ARCHITECTURE.md`: components + data flow diagram (mermaid)
