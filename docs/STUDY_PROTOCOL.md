# Study protocol (Phase 7b), DRAFT

> For the team. Have the supervisor check this protocol and the consent text (`backend/research/consent.py`) **before** the first recording, and ask whether the faculty requires an ethics approval. Numbers marked with * are proposals to discuss.

## 1. Order of work
1. **Pilot:** one team member does everything once. Note how long it takes and what is unclear.
2. **Tuning group** (about 5* people, codes `T01`, `T02`, ...): calibration only.
3. Run `scripts/tune.py`, change `SCORE_RANGES` and, if needed, the conflict lists. Run the tests. Try the web page with the tuning group.
4. Re-enable the per-step time limit (`FACEKEY_CHALLENGE_STEP_WINDOW_S`, e.g. 2.5).
5. **Freeze the settings.** From here on nothing is changed until all recordings are done.
6. **Test group** (15–20* other people, codes `P01`, `P02`, ...): full session.
7. Attacks and impostors, then the evaluation (Phase 7c).

Nobody may be in both groups. The evaluation leaves out the tuning group automatically.

## 2. Setup
- The same computer, camera and place for everybody; light from the front, no window behind the person.
- `backend/data/` on an encrypted disk. The recordings themselves are not encrypted.
- Close other programs. Only one person in the picture.
- Keep the list "code ↔ name" on paper or in another place, never in `data/`.

## 3. Session with a participant
```bash
cd backend
uv run python scripts/record_session.py session T01 --tuning                 # tuning group
uv run python scripts/record_session.py session P01 --group age=18-29        # test group
```
1. Explain the study in your own words; let the person read the consent text and type the answer themselves. Groups (`--group`) are voluntary and self-reported.
2. The program guides through enrollment, 10 normal attempts, 3 with dim light, 3 far away, 3 with the head turned, and the questionnaire. `s` stops; the same command continues later.
3. Say only what the program says. Do not coach ("smile more!") and do not comment on the results.
4. The questionnaire comes last; look away while the person answers.

Continuing on another day is welcome: faces and movements vary from day to day.

## 4. Keep or discard?
After each recording the program checks its technical quality and asks.
- **Keep** every recording that is technically fine, **especially when the person was denied**. Repeating only failures would make the system look better than it is.
- **Discard** only if the participant wants it, or for a technical reason (warning shown, somebody walked into the picture, the person was interrupted). The report shows how many were discarded.

## 5. Attacks and impostors
Only against people who agreed to it (the program checks). 3* attempts of each type per person:
```bash
uv run python scripts/record_session.py attack P02 --claims P01 --type printed_photo
uv run python scripts/record_session.py impostor P02 --claims P01
```
The first code is the person holding the attack, the second one the person attacked.

| Type | How |
|---|---|
| `printed_photo` | Colour print, face about life-size, matt paper, relaxed expression |
| `screen_photo` | Photo on a bright, high-resolution screen, no reflections |
| `video_replay` | Video of the person performing all six actions with pauses in between, on the same screen. Also try to select the matching clip when an instruction appears |
| `mask` | Optional. Printed mask with cut-out eyes and mouth |
| `deepfake` | Optional, needs its own consent. Delete it afterwards |

Try to succeed: a weak attack only proves that the attack was weak. Describe material and devices in the paper.

## 6. Afterwards
- `record_session.py status` shows what is missing.
- Withdrawal at any time: `record_session.py delete P01`. Also delete old reports, copies and the photos used for attacks.
- After the evaluation: `record_session.py delete-attacks deepfake`. At the end of the study delete all of `backend/data/`.
