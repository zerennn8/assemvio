# Assemvio: project report

Written Nov 4, 2026 (submission day) from the repo at `main` = `d35a008` plus this file. Every number below
carries its source. **UNVERIFIED** means the number is written in the repo but no log, cache file or command
output behind it could be found today. No paid API call was made to write this report.

## Summary

Assemvio is an assembly copilot for a terminal block with coloured wires. An expert wires the block once while
narrating. Assemvio turns that into a validated step plan. A new hire then builds with a voice in their ear
while an overhead camera checks each wire's terminal and colour, says FAIL with a one-line fix, and says
"not sure" when the evidence isn't good enough. **Core principle: the verifier decides, Spark explains.**
Deterministic code makes every PASS / FAIL / UNSURE: set differences against the plan's expected state, wire
ends mapped to terminals through an ArUco homography, a SAM-vs-colour cross-check, and a 3-look vote when the
two witnesses disagree. Muse Spark compiles narration into a plan that code validates (`Plan.from_dict`) and
answers questions. It never sets a verdict (`README.md`, "The verifier decides, Spark explains").

**Authorship (from `git log --format='%an'` per path).** The git history contains **no commits authored by
robinwcms** (0 of 217 on `main`; 0 across all refs). Authors on `main`: Zeren Dang 145, Claude 69 (Claude
Code as the coding agent), zeren 3 (GitHub web: PR #1 merge and similar). On `assemvio/voice/` specifically:
Claude 9, Zeren Dang 4. `README.md` "Credits" assigns the Muse Voice Transcribe listener and the Piper TTS
integration to robinwcms. That split is **UNVERIFIED by git**: if robinwcms wrote that code, it landed under
another author name. Zeren Dang is the author or merger of every merge commit and made the design calls
(`CLAUDE.md` §3: "The builder owns design calls").

## Timeline

Source: `git log main --format='%ad' --date=short | sort | uniq -c` (author dates).

- First commit: 2026-10-27 23:50 (-04:00). Last commit before this report: 2026-11-04 00:42 (-05:00).
- Commits on `main`: 217 (198 non-merge, 19 merge commits).

| Day | Commits |
|---|---:|
| Oct 27 | 7 |
| Oct 28 | 52 |
| Oct 29 | 67 |
| Oct 30 | 61 |
| Oct 31 | 0 |
| Nov 1 | 3 |
| Nov 2 | 20 |
| Nov 3 | 2 |
| Nov 4 | 5 |

Branches merged into `main` (source: `git branch -a --merged main`; purpose from each branch's tip commit):

| Branch | Tip date | Purpose |
|---|---|---|
| `blind-eval` | Oct 29 | Per-placement CSV log for the novice trial, r_J / a_J summary |
| `shift-report` | Oct 29 | End-of-shift numbers from code, one guarded Spark call for prose |
| `tts-piper` | Oct 29 | Piper behind `speak(text)`, pyttsx3 fallback |
| `glimmer` | Oct 29 | Muse Glimmer via local Ollama as a plan-compile backend |
| `overnight` | Oct 29 | Spark client, colour witness, cross-check, Oct 29 regression frames |
| `voice-drop` | Oct 29 | 60 ms tick during each SAM call instead of spoken "Checking." |
| `voice` / `pr-voice` (PR #1) | Oct 29 | Voice Transcribe client, Piper voice licences |
| `fixups`, `learn-fixups` | Oct 29 | `config_env.load()` once; ledger write retries on PermissionError |
| `flaky-json` | Oct 30 | Budget ledger under a per-file lock, atomic temp-file replace |
| `voice-2` | Oct 30 | Open-socket minutes/day cap; public-domain default Piper voice |
| `async-loop` | Oct 30 | Two worker lanes (perception, speech) so the camera loop never waits |
| `event-log` | Oct 30 | Redacted JSONL event log and its readers |
| `learn-mode`, `learn-fix` | Oct 30 | Key L: look + narration becomes the running plan |
| `fix-correctness` | Oct 30 | Pin the colour-witness red-smear bug as an expected failure |
| `rename-assemvio` | Oct 30 | Package rename knowforge to assemvio |
| `wire-up` | Oct 30 | Voice intents into the mentor loop |
| `integrate` | Nov 1 | Merge of wire-up and polish (done-teaching, "Checking…") |
| `zoom-gate` | Nov 1 | Gate on apparent marker px/mm (3.425), auto re-apply zoom |
| `yellow-witness` | Nov 2 | Colour witness sees yellow (hue 10 to 35) |
| `voice-strict` | Nov 2 | Strict 3-command voice grammar |
| `vote-recheck` | Nov 2 | SAM/colour disagreement settled by a 3-look vote; refuses a changed scene |
| `eval-prep` | Nov 2 | Blind-eval template joined to event logs by order |
| `sam-timeout` | Nov 2 | SAM request timeout (5, 20) s instead of hanging 120 s |
| `voice-privacy` | Nov 2 | Unmatched utterances stored only as "(N words)"; `scripts/scrub_logs.py` |
| `glimmer-run` | Nov 2 | `scripts/compile_once.py`; case-insensitive merge; Glimmer think level |
| `docs-refresh` | Nov 2 | README/HARDWARE refresh, credits |
| `eval-n40` | Nov 3 | N=40 blind-eval schedule, cards, plans A to P |
| `test-env-isolation` | Nov 4 | ConfigTests no longer read the real `.env` or shell caps |

Also merged: four `claude/*` session branches. Not merged: `blur-gate`, `fix-spend`, `claude/jolly-turing-fox9u5`.

## Architecture

Source: `README.md` "Pipeline" and "Models", `docs/ARCHITECTURE.md`, model IDs from the code.

1. **Camera:** overhead USB webcam (Logi MeetUp), DirectShow, YUY2 1920×1080 (`docs/HARDWARE.md`).
2. **View gate** (`ViewGate`, `assemvio/mentor.py`): still frame, all 4 ArUco markers, no hand, apparent
   marker px/mm ≥ 3.425.
3. **Board geometry:** ArUco (DICT_4X4_50) homography from the printed paper board to board millimetres;
   terminal-block pose and hole positions in mm (`assemvio/board.py`, `assemvio/block.py`).
4. **Two witnesses:** **SAM 3.1** (`sam-3.1`, `https://api.meta.ai/v1/responses`, `assemvio/perceive.py`)
   gives wire masks, and wire ends are mapped to terminals. An **HSV colour witness** (`assemvio/colour.py`)
   independently finds red, blue and yellow wires on the same frame.
5. **Cross-check and vote** (`assemvio/crosscheck.py`): agreement gives the verdict from one look. On
   disagreement, 3 fresh looks vote per terminal, and PASS needs 2 wholly-PASS looks. A changed scene or no
   clear view gives UNSURE.
6. **Verdict to words:** code templates (`say_instruction`), spoken by **Piper TTS** on its own speech lane
   (not Meta; GPL-3.0; default voice `en_US-ljspeech-medium`).
7. **Voice in:** **Muse Voice Transcribe** (`muse-voice-transcribe-1.0`, realtime endpointing,
   `assemvio/voice/`) feeds a fixed keyword grammar (no LLM). Strict mode accepts LEARN, DONE_TEACHING and CHECK.
8. **Learn mode:** the expert's narration is compiled into a plan by **Muse Spark** (`muse-spark-1.3`,
   `https://api.meta.ai/v1/chat/completions`), or offline by **Muse Glimmer** (`muse-glimmer:30b-q4_K_M`
   via local Ollama), then validated by `Plan.from_dict` and merged with the camera's look.
9. **Threads:** main camera loop, perception lane (SAM, Spark, learn), speech lane. `submit()` never blocks
   (`docs/ARCHITECTURE.md`).
10. **Budget:** every paid call goes through a shared daily ledger (`assemvio/budget.py`). No budget means 0 calls.

## Engineering metrics (measured Nov 4)

| Metric | Value | Source |
|---|---|---|
| Commits on `main` | 217 (198 non-merge, 19 merge) | `git rev-list --count [--merges\|--no-merges] main` |
| Branches merged into `main` | 36 distinct names (16 local, 22 remote refs; includes 4 `claude/*` sessions) | `git branch -a --merged main` |
| Python, source (`assemvio/`) | 7,375 lines in 55 files | `git ls-files 'assemvio/*.py' \| xargs cat \| wc -l` |
| Python, scripts (`scripts/`, `eval/make_n40.py`) | 1,628 lines in 18 files + 182 lines | same, per folder |
| Python, tests (`tests/`) | 11,417 lines in 63 files | same |
| Test files (`tests/test_*.py`) | 60 | `git ls-files 'tests/test_*.py'` |
| Final pytest | `930 passed, 1 xfailed, 161 subtests passed in 78.00s` | `python -m pytest -q`, env cleared |

Line counts are physical lines (comments and blank lines included), tracked files only, so `.venv` is excluded.

Tests per module (source: `python -m pytest --collect-only -q`, grouped by file; 931 collected = 930 + 1 xfail):

| Module | Tests | Module | Tests | Module | Tests |
|---|---:|---|---:|---|---:|
| test_mentor | 63 | test_camera_settings | 20 | test_wire_up | 10 |
| test_voice | 55 | test_perceive | 20 | test_judge | 10 |
| test_check_rig_live | 44 | test_plan | 19 | test_hardware | 9 |
| test_jobs | 43 | test_glimmer | 18 | test_voice_bench | 9 |
| test_learn | 39 | test_edge_width | 18 | test_verifier | 9 |
| test_listener | 35 | test_spark | 17 | test_compile_text | 8 |
| test_colour | 32 | test_make_paper_board | 17 | test_events | 8 |
| test_block | 27 | test_eval_n40 | 17 | test_loop | 7 |
| test_vote | 26 | test_hcache | 16 | test_intents | 7 |
| test_perceive_photo | 26 | test_blind_eval_template | 16 | test_make_markers | 6 |
| test_voice_strict | 25 | test_zoom_gate | 14 | test_check_rig | 6 |
| test_answer | 24 | test_config_env | 13 | test_spark_check | 6 |
| test_mentor_demo | 23 | test_compile | 12 | test_compile_once | 5 |
| test_normalize | 21 | test_polarity | 12 | test_done_teaching | 5 |
| test_crosscheck | 20 | test_tts_piper | 12 | test_cue | 5 |
| test_shift_report | 11 | test_blind_eval | 11 | test_budget | 11 |
| test_observe_wires | 10 | test_geometry | 4 | test_observe | 4 |
| test_tts_bench | 4 | test_event_readers | 4 | test_checking | 4 |
| test_gate | 3 | test_packaging | 3 | test_perf | 3 |
| test_score_frames | 2 | test_board | 2 | test_logger_names | 1 |

## Validation results

### (a) In-sample / offline

These were measured on frames the thresholds were tuned on, or on fakes. They are not independent accuracy numbers.

| Result | Value | Source |
|---|---|---|
| Re-score of 16 truth-labelled frames, cache replay, 0 calls | SAM 0 missed / 0 wrong / 0 extra; colour 2 / 0 / 2; cross-check 0 / 0 / 0 | `docs/archive/RESCORE_oct29.md` |
| Colour misread on 2 blurred frames (144845, 145611): red read in T2, truth T3 | cross-check flags both (VERIFYING), never passes colour's wrong slot | `docs/archive/RESCORE_oct29.md` |
| Wire-end margin to hole boundary, 60 wires (repeated stills of ~a dozen placements) | median SAM 2.00 mm, colour 1.55 mm; min SAM 1.01 mm (in-sample by construction) | `docs/archive/RESCORE_oct29.md` |
| Block pose drift, static scene, 19 frames over 180 s | ≤ 0.93 mm between any two frames; T2 hole centre within 0.51 mm | `docs/archive/OVERNIGHT.md` |
| Vote regression: saved mentor frames replayed from cache, 0 calls (run Nov 4) | 147 frames, 129 usable; 69 never disagreed (PASS 28, INCOMPLETE 4, FAIL 37), 0 verdicts changed; 60 disagreements: UNSURE → UNSURE 59, UNSURE → FAIL 1 (both fresh-look sources) | `python scripts/vote_regression.py`, `MAX_API_CALLS=0` |
| Zoom gate threshold | zoomed-out frames 1.94 to 1.95 px/mm (8), correct 4.90 (3); bar = midpoint 3.425 | `docs/PERF.md` (`scripts/zoom_report.py`) |
| Frame loop, synchronous, fake 0.5 s SAM | 557 frames in 60 s; frame max 3130.4 ms | `docs/PERF.md` (headless Linux, fakes) |
| Frame loop, two lanes, fake 3 s SAM | 1800 frames in 60 s (30 fps); frame p95 34.3 ms, max 58.0 ms; speech start p95 1373.2 ms | `docs/PERF.md` (headless Linux, fakes) |
| Voice intent grammar | 55 table cases incl. near-misses | commit `bd227a9` message |

### (b) Live hardware tests

Real camera, real SAM/Spark/Voice calls, the builder at the rig. **These are development runs, not a blind
evaluation:** there are no truth labels, so a FAIL below is a FAIL verdict, not a confirmed catch.

| Result | Value | Source |
|---|---|---|
| Event-log sessions | 31 files, 16 with verdicts; t_wall Nov 1 23:14 to Nov 2 21:43 | `logs/*.jsonl`, read with `assemvio.events.read_events` |
| Verdict events | 63: PASS 18, FAIL 21, UNSURE 12, VERIFYING 12 | same |
| Other events | 70 checks, 296 speak, 103 key/voice, 17 learn, 2 vote | same |
| Paid calls, SAM + voice shared ledger | 260 total: Oct 28: 15, Oct 29: 44, Oct 30: 37, Nov 1: 53, Nov 2: 111 | `cache/sam/calls.json` |
| Spark calls | 21 total: Oct 29: 13, Oct 30: 2, Nov 1: 2, Nov 2: 4 | `cache/spark/calls.json` |
| Voice Transcribe open-socket seconds | 718.4 s (Nov 1), 837.6 s (Nov 2) | `cache/sam/voice_seconds.json` |
| First 4 live Spark calls (Oct 29) | all 4 empty (`finish_reason: length`, 398 of 400 tokens reasoning); 2.20 to 3.45 s; ≈ $0.009 total | `docs/archive/OVERNIGHT.md` |
| Colour witness on 19 overnight frames | 19/19 read T2 red, T3 blue (was 14/19 before close + area floor) | `docs/archive/OVERNIGHT.md` |
| Yellow insulation hue on real frames | H 11 to 20, median 16 | commit `4bcf88a` message |
| Camera zoom sweep, zoom 250 | rho 4.955 px/mm, rho_eff 3.550 (re-measured 3.392) | `docs/HARDWARE.md` |
| Camera rate, 1080p YUY2 | ~5 fps (1268 frames in ~255 s) | `README.md`. **UNVERIFIED** (no log found) |
| Glimmer offline compile, first run | 102 s, 6.2 tok/s, plan validated | `README.md`. **UNVERIFIED** (no log found; `docs/GLIMMER.md` still says "Not yet run") |

### (c) Blind evaluation

**Not run.** `eval/blind_eval_template_n40.csv` (40 scheduled placements, 16 planted) has no verdicts filled
in, and `eval/nov2.csv` does not exist. `python scripts/blind_eval.py summary eval/blind_eval_template_n40.csv`
prints `placements 0 ... N = 0: preliminary, not a measured rate.` So there are no recall, precision or
false-positive-rate numbers, and no Wilson intervals. The README "Results" rows stay TODO.

## Bugs found and root causes

| Bug | Root cause | Fix | Source |
|---|---|---|---|
| Step stuck in VERIFYING | Change gate only fires on change; verifier needs several looks | Forced rechecks every 1.0 s, max 5 per step | `10921d1`, `CLAUDE.md` §8 |
| Spark returned empty answers (4/4 live) | `max_completion_tokens=400` with reasoning used 398 of 400 | Cut-off reply raises, never cached; 2048 tokens, minimal reasoning | `7cf09fa`, `docs/archive/OVERNIGHT.md` |
| Wire ends near hole boundary (0.77 mm margin) | `hole1_mm` = 8.2 offset | Minimax refit to 8.8 over 17 SAM ends (1.37 mm worst case) | `0d69bbf` |
| Camera window froze up to ~3 s | `speak()` and SAM ran on the camera thread | Perception and speech worker lanes | `async-loop`, `docs/PERF.md` |
| Zoom gate tripped on a correctly zoomed camera | Edge-width-corrected value read 2.77 to 3.41 vs a 3.3 bar | Gate on apparent px/mm, bar 3.425 | `a14f100`, `docs/PERF.md` |
| Logi RightSight reset zoom mid-session | Background LogiSync services | Disable services; `ZoomRecovery` re-applies zoom | `docs/HARDWARE.md` |
| Yellow wires missed | Hue range 20 to 35; real yellow reads H 11 to 20 | Range 10 to 35 | `4bcf88a` |
| Corrupt or locked budget ledger | Concurrent writers; Windows PermissionError on replace | Per-file lock, temp file + `os.replace`, 5 retries | `daa5bec`, `c54c263` |
| Vote could PASS a scene that moved between looks (frame 144601) | Looks compared per terminal only | Same terminals and ends within 1.5 mm across looks, else UNSURE | `1a4f7ad` |
| SAM request hung 120 s | Default timeout | `TIMEOUT_S = (5, 20)` | `272eb56` |
| Bystander speech stored in event log | Strict mode logged unmatched utterance text | Store only "(N words)"; `scrub_logs.py` rewrote 11 old entries on Nov 4 | `df0ca0b`; scrub run Nov 4 |
| 3 ConfigTests failed in a full run | Real `.env` loaded into `os.environ` earlier in the run overrode the test's file | Tests clear the vars and point every `.env` lookup at a temp file | `1df3f6c` |
| Perf driver: 44 repeated speaks, missed L key | `done` never reset; key collision at 30 s | Fixed in the driver (not the demo) | `44ca892`, `docs/PERF.md` |
| **Open:** colour witness reads a red smear 4 to 6 mm left of the wire as T2 | Not root-caused (blur suspected) | Pinned as `expectedFailure` (the 1 xfail) | `tests/test_colour.py`, `README.md` |

## Known limitations

From `README.md` "Limitations" and `CLAUDE.md` §6, still true on `main`:

- No blind evaluation yet: no measured recall, precision or false-positive rate.
- The colour witness's red-smear misread (above) is open. Colour thresholds were tuned on the frames they
  were scored on (`docs/archive/OVERNIGHT.md`).
- Green and black wires rest on SAM alone: the block is green and the shroud is black.
- One block type, one paper board; the camera runs at about 5 fps on the rig (UNVERIFIED, see above).
- Can't see seating, crimp, torque, parts under parts or internal defects; the worker confirms those.
- Placeholder judge rates (`r_judge`, `a_judge`) and `polarity_tol` are guesses.
- Glimmer's documented speeds in `docs/GLIMMER.md` are estimates, not measurements.
- Tracks steps, never people.

## Next steps

1. Run the N = 40 blind eval (`eval/schedule_n40.csv`), score it with `scripts/blind_eval.py summary
   --round-logs`, and report counts with Wilson intervals.
2. Save logs for the camera-fps and Glimmer-compile numbers, or remove them from the README.
3. Root-cause the colour red-smear misread on blurred frames.
4. Measure judge rates instead of using placeholders.
5. Resolve the authorship credit in `README.md` against the git history.

## Resume facts

Each one uses only numbers verified today:

- Built a camera-checked assembly copilot on Meta models (SAM 3.1, Muse Spark and Muse Voice Transcribe used
  live; Muse Glimmer integrated, fake-tested) in 9 days, 217 commits on `main` (source: `git log`, Oct 27 to Nov 4).
- Wrote 7,375 lines of Python source with an 11,417-line offline test suite: 931 tests across 60 test
  modules, 930 passing, 1 known failure pinned (source: `git ls-files | wc -l`, `pytest -q` Nov 4).
- Made every verdict deterministic: SAM 3.1 masks are cross-checked against an independent HSV colour witness,
  and disagreements go to a 3-look vote that answers "not sure" rather than guess. On 129 cached real frames
  the vote changed no settled verdict (source: `scripts/vote_regression.py`, 0 API calls).
- Cut the worst camera-loop stall from 3.1 s to 58 ms (557 to 1800 frames in 60 s, full 30 fps) by moving
  model calls and speech onto worker lanes, even with the fake SAM call raised from 0.5 s to 3 s (source: `docs/PERF.md`, fake-model benchmark).
- Ran live rig sessions with real API calls: 63 verdicts across 16 logged sessions, 260 metered SAM/voice
  calls and 21 Spark calls under a hard daily budget ledger (source: `logs/`, `cache/*/calls.json`).
- Diagnosed a zoom-gate false trip from frame data: correct frames read 4.90 px/mm vs 1.95 zoomed out, and
  set the bar at the midpoint, 3.425 (source: `docs/PERF.md`, 85 frames).
- Built privacy into the voice path: speech that isn't a command is stored only as a word count. Found and
  scrubbed 11 legacy log entries (source: `scripts/scrub_logs.py` output, Nov 4).
