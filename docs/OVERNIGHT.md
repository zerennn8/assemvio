# Overnight run, Oct 29 2026 (02:37 to about 03:20)

Branch `overnight`, pushed. `main` is untouched. 440 tests pass (`python -m unittest discover`).
Real API calls: **SAM 0, Muse Spark 4** (your cap). Hardware was used only for task 0.

## What's done

| # | Task | State |
|---|---|---|
| 0 | 19 frames, every 10 s for 180 s, camera 1 with `config/camera.json` -> `frames/overnight/` | **done**, camera released, "CAPTURE DONE" |
| 1 | hole1_mm refit; 1 SAM look + HSV colour cross-check replaces pass_frames=3; audio prewarm; MAX_API_CALLS=50 | **done**. The margin target (≥1.6 mm) **can't be met**, see below |
| 2 | Muse Spark 1.3 (Standard) client, `knowforge/spark.py` | **done**, built from the docs (URLs below) |
| 3 | ANSWER mode in `mentor_demo` | **done**, tested with fakes |
| 4 | `compile_plan(narration)` | **done**, tested with fakes. Equality is checked against `plan_demo.json`, not `plan_example.json` (decision 9) |
| 5 | Spend the 4 Spark calls | **failed**: all 4 replies were empty. Cause found and fixed in code, **not verified live** |
| 6 | Review `voice-drop` against docs/VOICE_SPEC.md | **reported**: the spec doesn't exist. 375/375 tests pass |

Commits on `overnight` (on top of `voice-drop`):
```
62e6255 spark_check: the overnight Spark run as a script (needs --max-calls, SAM forced to 0)
7cf09fa spark: a reply cut off by reasoning is an error, not an empty answer; roomier defaults
dec4e1b compile_text: narration -> plan JSON via a swappable ask(), schema- and board-checked
32781af mentor_demo: ANSWER mode - '?' types a question, Muse Spark explains the last look
7b9caf8 spark: Muse Spark 1.3 (Standard) client over Chat Completions, from dev.meta.ai docs
67a3bda cue: prewarm() plays 50 ms of silence at mentor_demo startup
c14858d mentor: one SAM look + colour cross-check replaces pass_frames = 3
e8c74c6 colour: wires found by HSV alone on the same frame, assigned to block holes
6b76029 tests: hole boundary test reads hole1_mm from the config
0d69bbf block: hole1_mm 8.2 -> 8.8, minimax fit over 17 SAM wire ends in 10 frames
```
`0d69bbf` went in with one test red: a hardcoded boundary in a test, shown with `tail -1` so the failure didn't stop the commit. `6b76029` fixed it. Every commit after that waited for `OK` from the full suite.

## Decisions I made (yours to overrule)

1. **Branched `overnight` from `voice-drop`, not `main`.** Tasks 1 and 3 build on mentor, block, cue and mentor_demo, which exist only on `voice-drop`. `main` is untouched.
2. **hole1_mm = 8.80 (minimax), not 8.96 (least squares).** The 17 SAM wire ends in the 10 cached frames spread 2.33 mm along the axis. So the best worst-case margin any single offset can give is 2.54 − 2.33/2 = **1.37 mm**. Least squares (8.96, your ≈9.0) gives 1.22 mm. The old 8.2 gave 0.77 mm. The new frames have no SAM masks (SAM was 0), so they're not in the fit.
3. **The colour witness (`knowforge/colour.py`)** sees red, blue and yellow only.
   - Black is out because every plug shroud is black, and green because the block is green. On those, on SAM's uncoloured "wire", and on non-wire parts, colour abstains.
   - **Its thresholds are stricter than `classify_color`.** Under the cyan lamp the paper gains boost red about 1.6×, so black shrouds read as red or blue. Median shroud pixel: S ~80, V ~85. Red insulation: S 140, V 156.
   - Floors: red S≥90 V≥100, blue S≥100, yellow (no data) same as red.
   - Then a 1 mm close and blobs of at least 2 mm². That pair came from a sweep over the same 29 frames I score it on, so it isn't an independent test.
4. **What the cross-check does (`knowforge/crosscheck.py`).** If SAM and colour agree, the verdict comes straight from that one frame: a mismatch is FAIL in **one look**, an empty slot is INCOMPLETE, otherwise PASS. If they disagree, it's VERIFYING, which triggers the one recheck per press. `StepVerifier` (the belief tracker) is unchanged and still used by `loop.py`.
5. **Added `test_photos/03_overnight_static.png`** (copy of overnight frame 09) as a permanent colour regression test.
6. **`.env`: MAX_API_CALLS=50.** That raises SAM's *and* the voice module's daily cap, since they share one ledger. Every overnight replay ran with `MAX_API_CALLS=0` in its environment, so SAM stayed at 0 calls.
7. **The Spark client uses Chat Completions** (`POST https://api.meta.ai/v1/chat/completions`), because `ask(messages, …)` maps onto it directly.
   - Model **`muse-spark-1.3`**, which is Standard (not `-contributor`).
   - Its own ledger is `cache/spark/calls.json`, capped at 30 a day. The cache key is the sha256 of the request body.
   - No automatic retries, since every request sent is counted. A 429/5xx raises `SparkError`.
8. **ANSWER mode.** `?` starts a typed question; Enter asks it, Esc cancels it, and while typing q and n are just letters. The repeat key moved to `r`.
   - Spark gets the normalized board around the block **with the T1–T8 lanes and labels drawn on**, plus JSON: plan step, expected map, camera observation, colour observation and verdict.
   - `guard()` replaces any terminal or part not in that JSON with "not sure" and cuts the reply to 2 sentences. Any failure, including an exhausted budget, answers "not sure". Asking never changes the verdict or the step.
9. **COMPILE.** The function is `compile_text.compile_plan` because `compile.compile_plan` (plan from geometry) already exists.
   - The narration ("red → T2, blue → T3") **can't equal `plan_example.json`**, which has red in T1, `orientation_deg: 90` and a "Tighten both screws" step. So the test compares against `config/plan_demo.json`, which is in the same format and holds exactly this narration.
   - I didn't edit `plan_example.json`; CLAUDE.md documents it.
   - Code checks the reply's shape (no new dependency), canonicalizes it, and runs `Plan.from_dict`. Any `ask(messages, image, json_schema)` can drive it, which leaves room for a local Muse Glimmer later.
10. **`scripts/spark_check.py`**: the task 5 run as a rerunnable script. It requires `--max-calls` and forces SAM to 0.
11. **Task 6 used a git worktree** in my scratchpad, left in place (no deleting). While it exists, git won't check out `voice-drop` in the main folder. The cleanup command is in the morning steps.

## HSV cross-check and drift results

All of these cost no API calls.

- **Colour witness on `frames/overnight/`: 19/19 frames read T2 red, T3 blue.** Before the close and the 2 mm² floor it was 14/19. The red wire shows edge-on, about 5 mm² in its lane, in fragments.
- **SAM vs colour on the 10 SAM-cached frames** (01_baseline + 9 Oct 28 run frames): **10/10 agree.**
- **Sweep over 29 real frames:** 0 missed, 0 wrong, 0 extra with the chosen settings.
- **Block pose drift** over 19 frames / 180 s, static scene:
  - p0 within **0.61 mm** of its mean, **0.93 mm** max between any two frames,
  - far end 0.54 mm,
  - angle −0.67…0.00° (range **0.67°**),
  - length 52.7–53.3 mm,
  - **T2 hole center within 0.51 mm**.
  That's about 20% of the half-pitch (2.54 mm), so detection noise alone won't move a wire to the neighboring hole.
- **Replay of 01_baseline through the whole Mentor path** (cached SAM + colour): step 1 says "Take blue wire out of terminal 3." in **1 look**; step 2 says "Step 2 done. All steps done." in **1 look** (was 3).

## Spark answers, latency, cost

**No real answer came back.** All 4 calls returned empty `content` with `finish_reason: "length"`. Each used **400 completion tokens, 398 of them reasoning.** My settings (`max_completion_tokens=400`, `reasoning_effort="low"`) let reasoning use the whole budget. The guard turned every empty reply into "not sure", and the compile raised instead of accepting an empty plan, so nothing wrong reached the worker.

| call | what | latency | prompt / completion (reasoning) tokens | cost |
|---|---|---|---|---|
| 1 | compile | not logged (raised before the log line) | about the same | about $0.002 |
| 2 | "what's in terminal 2?" | 2.47 s | 426 / 400 (398) | $0.00223 |
| 3 | "why isn't this step done?" (blue expected in T4) | 3.45 s | 426 / 400 (398) | $0.00223 |
| 4 | "what is this?" | 2.20 s | 424 / 400 (398) | $0.00223 |

**Total about $0.009.** The verdict for questions 3 and 4 was FAIL, with the mentor saying "Move blue wire from terminal 3 to 4." (code, not Spark).

**The fix (`7cf09fa`)**, verified with fakes only:
- a reply with no text and `finish_reason: "length"` now raises `SparkError("… cut off …")` before parsing and is never cached,
- the defaults are now `reasoning_effort="minimal"` and `max_completion_tokens=2048` (worst case about $0.009 per call).

The 3 empty question replies were cached under the old settings. The new settings change the request hash, so they won't be served again. I didn't delete them.

Oddity: about 425 prompt tokens per call *with* a 441×322 image attached seems low. The docs don't say how images are counted. Check it on the dashboard.

Docs used (Oct 29):
- https://dev.meta.ai/docs/models
- https://dev.meta.ai/docs/api-reference/chat-completions/create-chat-completion
- https://dev.meta.ai/docs/api-reference/chat-completions/schemas
- https://dev.meta.ai/docs/structured-output
- https://dev.meta.ai/docs/pricing-rate-limits: $1.25/1M input, $0.15/1M cached input, $4.25/1M output, 3,000 RPM
- https://dev.meta.ai/docs/error-handling

## What failed or got skipped

- **No Spark answers or live compile.** The fix is in, but unverified (test step 2 below).
- **hole1 margin ≥1.6 mm is not reachable** with one offset on this data (best 1.37 mm). A second fitted number (an angle or per-hole term) or a better wire-end estimate would be needed. Your call.
- **The colour thresholds and close/area were tuned on the frames they're scored on.** New light needs a recheck.
- **Prewarm wasn't played on real audio** (no hardware after task 0). With fakes it returns in about 1 ms.
- **`docs/VOICE_SPEC.md` doesn't exist**, so task 6 checked against the Oct 28 contract instead: env names, shared ledger, no keys.
- **Ledgers now:** SAM `{"2026-10-28": 15}` (nothing on the 29th). Spark `{"2026-10-29": 4}`.

## Morning hardware tests (PowerShell, in order)

```powershell
cd C:\Users\dang\knowforge
git switch overnight

# 0. Only if you want to check out voice-drop in this folder: drop my review worktree first.
git worktree remove "C:\Users\dang\AppData\Local\Temp\claude\C--Users-dang-knowforge\dff35858-f46f-4309-a09f-e168cf3b54d0\scratchpad\voice-drop-review"

# 1. Sanity: 440 tests, no camera, no API.
.venv\Scripts\python.exe -m unittest discover

# 2. Spark fix, live. Up to 4 Spark calls, no SAM. The cap counts per day: today (Oct 29) the
#    ledger already has 4, so 8 allows 4 more. On Oct 30 use --max-calls 4.
#    Expect: "equals config/plan_demo.json: True", 3 non-empty answers that name terminals,
#    reasoning tokens well under 2048.
.venv\Scripts\python.exe scripts\spark_check.py --max-calls 8

# 3. Free replays (SAM cache only): both should print T2 = red wire PASS, T3 = blue wire PASS.
$env:MAX_API_CALLS = "0"
.venv\Scripts\python.exe scripts\perceive_photo.py test_photos\01_baseline.png --prompts wire
.venv\Scripts\python.exe scripts\perceive_photo.py test_photos\02_block_moved.png --prompts wire
Remove-Item Env:MAX_API_CALLS

# 4. Live mentor run. Start with T2 and T3 empty, earbuds as the default output.
#    Expected spend: about 4 SAM calls (one per check) + 1 Spark call (the question).
.venv\Scripts\python.exe scripts\mentor_demo.py
```

In the mentor window:
- a. The first tick should sound **as the first check starts**, not about 1.4 s late (prewarm).
- b. Red into T2, hands off, **n**. Expect one tick, then "Step 1 done. Blue wire into terminal 3." The log should show `SAM {'T2': 'red wire'} colour {'T2': 'red wire'}`.
- c. **Hand check:** rest a hand on the paper, press **n**. The top line should say "hand in view", with no tick and no SAM line in the log. Lift the hand and the check runs.
- d. **Planted mistake:** blue into **T4**, hands off, **n**. Expect "Move blue wire from terminal 4 to 3." in one look.
- e. Press **?**, type `why isn't this step done?`, Enter. Expect at most 2 sentences naming terminals 4 and 3 (or "not sure").
- f. Move blue to **T3**, slide or turn the block a few mm, **n**. Expect "Step 2 done. All steps done."
- g. **q**.

Afterwards:
```powershell
Get-Content cache\sam\calls.json; Get-Content cache\spark\calls.json
# frames\mentor_*_ends.png shows each look's holes and wire ends
```
