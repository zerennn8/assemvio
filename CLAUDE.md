# Knowforge: project context for the coding agent

## Rules

1. **No paid API calls without a stated budget.** The builder names the budget (calls or dollars) in that session; no budget means zero calls.
2. **Never print keys**, in output, code, logs, or commit messages.
3. **Test-first.** Write the failing test, show it fail, then fix.
4. **Commit per fix.** One fix, one commit.
5. **Push at the end** of the session, after confirming `.env` is not tracked.

Read this whole file before doing anything. Everything here is decided unless it is under "Open items." This repo will be **public**, so this file holds no keys, emails, or account details. The longer handoff brief (`KNOWFORGE.md`) stays local and gitignored.

---

## 1. What we're building

**Knowforge: show it once, and your new hire builds it right.** An expert assembles a job once while talking. Knowforge turns the recording into an approved, executable step plan. A new hire then builds with a voice in their ear while the camera checks every part, slot, and orientation, catches mistakes before they're buried, and says "not sure" instead of guessing.

- **Event:** Meta Global AI Developer Hackathon, Oct 26 to Nov 4, 2026. Submissions close **Wed Nov 4, 9:00 PM ET**.
- **Track:** Indie. **Builder:** Zeren Dang.
- **Workpiece:** terminal blocks + colored wires (red, black, blue, green, yellow), control-panel style.
- **Name rule:** never use Meta marks (Muse, SAM, Llama, Meta) in the product name.

## 2. Scope (decided)

- **One engine.** Record, compile, guide, and check all run on the same loop and the same plan format. No second product.
- **Mentor, with the Inspector built in.** The Mentor guides the new hire step by step; the Inspector is not a separate mode, it is the Mentor's check on every step (the verifier). Every demo minute shows both.
- **Manager is a 15-second epilogue.** Per-step error rate $\hat{p}_k = m_k / n_k$, one Spark-proposed revision the expert approves, the next build hears it. Shown once at the end of the demo, not built out.
- **Code decides; models judge and explain.**
  - Code: set differences, slot membership, the belief tracker, verdicts, when to speak.
  - SAM 3.1: masks.
  - Muse Spark: the second-witness judge on a flagged slot, the words of each instruction and fix, translation, plan read-back.
  - No model sits in the fast loop, and no model output drives anything until code has validated it.

## 3. How we work (rules for the coding agent)

- **Windows native**, PowerShell in VS Code, Python 3.12 in `.venv`, branch `main`.
- **Keys** only from `.env` via `python-dotenv`. Never print a key, write one into code, or put one in a commit message.
- **Before every push:** `git status`; confirm `.env`, `KNOWFORGE.md`, `frames/`, and `eval/recordings/` are not tracked.
- **Check the official docs before writing any Meta API client.** Don't guess endpoints or model IDs.
- **No paid API calls without a stated budget** (see Rules).
- **Test-first.** Write the failing test, show it fail, then fix. `python -m unittest discover -v`.
- **Small commits, every day.** The public history is the proof it was built during the event.
- **Explain non-obvious choices** in short comments; the builder must be able to defend every line.
- **The builder owns design calls:** thresholds, zones, what counts as an error. Propose, don't decide.
- **No Streamlit.** UI is an OpenCV window or a plain local page.
- **Disclose AI tools honestly** in the README.

## 4. Core design

**Loop:** camera → change gate → SAM 3.1 masks → homography to board mm → observed set $O$ → per-slot belief (+ judge) → verdict → chime, then spoken words.

**Step check.** $E_k$ = everything that should be on the board after step $k$ (cumulative). Missing $= E_k \setminus O$; wrong or extra $= O \setminus E_k$. Parts are compared with slot and, when the plan gives them, orientation (mod 180°) and polarity (mod 360°).

**Observation** (`observe.py`). Each slot has a rect (for occlusion) and a small **insertion zone**. A wire occupies a slot only when one of its **ends** (extremes of the mask's principal axis) is inside that zone, so a wire routed across T2 to T1 counts only for T1. Wire color is the median HSV inside the mask and overrides SAM's text label. A part with a polarity mark (`POLARITY_MARKS`: diode → "diode band") also gets a directed angle $\operatorname{atan2}(\bar{m} - \bar{b}) \bmod 360°$, mark centroid minus body centroid. The mark mask never occupies or occludes a slot.

**Belief tracker** (`verifier.py`). Per slot: on a flag, $\text{odds} \mathrel{*}= r/a$; on a clean check, $\text{odds} = \max(\text{prior}, \text{odds}\cdot\frac{1-r}{1-a})$. $P = \frac{\text{odds}}{1+\text{odds}}$. Occluded slots get no update.

**Second witness** (`judge.py`). The first flag on a slot comes from the segmenter. A later flag counts only if the Judge looks at the slot's board crop and says `mismatch`, and then it counts at the Judge's own rates, $\text{odds} \mathrel{*}= r_J/a_J$; `match` is a clean check at the same rates, $\text{odds} = \max(\text{prior}, \text{odds}\cdot\frac{1-r_J}{1-a_J})$ (`r_judge`, `a_judge`); `unsure` makes the slot UNKNOWN. Two looks at one still frame by the same model are not independent; a different witness is.

**States:** FAIL > UNKNOWN > VERIFYING > INCOMPLETE > PASS. An empty expected slot is INCOMPLETE, not an error. Voice "next" can't advance a FAIL or UNKNOWN step.

**Recheck loop** (`loop.py`). The gate only fires on change, but the verifier needs several looks. While VERIFYING or INCOMPLETE, the loop forces a recheck every `recheck_s` (1.0 s), at most `max_rechecks` (5) per step.

**Plan from geometry** (`compile.py`). At each "next" mark, $\text{place}_k = O_k \setminus O_{k-1}$. No visible change → `verification: "human"`. Rigid (non-wire) parts keep the expert's measured `orientation_deg`, plus `polarity_deg` when their mark was seen; wires get none, since routing bends them. If a part's polarity mark wasn't seen, the step becomes `human` and the output's `warnings` names the slot. Instructions are left empty for Spark. Output must pass `Plan.from_dict`.

**Plan JSON:**
```json
{"steps": [
  {"id": 1, "instruction": "Red wire into terminal 1.",
   "place": [{"slot": "T1", "part": "red wire", "orientation_deg": 90}], "verification": "visual"},
  {"id": 2, "instruction": "Diode into terminal 2, band to the right.",
   "place": [{"slot": "T2", "part": "diode", "orientation_deg": 0, "polarity_deg": 0}], "verification": "visual"},
  {"id": 3, "instruction": "Tighten both screws.", "place": [], "verification": "human"}
]}
```

**Evaluation (blind):** planted mistakes, verifier not told. Report counts, recall, precision, false-positive rate. Small $N$ = preliminary; say so.

## 5. Layout

```
knowforge/
  board.py     ArUco homography, slots + insertion zones
  observe.py   masks -> slots (wire ends in zones), occlusion, orientation, mask color
  plan.py      plan validation, expected state E_k
  verifier.py  belief tracker + 5-state verdict, optional judge
  judge.py     Judge protocol (second witness)
  gate.py      change gate
  loop.py      CheckLoop: gate + forced rechecks
  compile.py   plan from observations at "next" marks
scripts/       make_markers.py (printable marker sheet with a mm ruler)
               make_paper_board.py (letter page = whole board: markers, T1-T6, ruler; writes board_paper.json)
config/        board.json (placeholder numbers), board_paper.json (generated), plan_example.json
tests/         unittest, synthetic scenes (no camera, no API)
test_photos/   real photos of the paper board + truth.json (photo -> {zone: part})
```

## 6. Honest scope

- Catches missing, wrong-part, wrong-place, wrong-orientation, and reversed-polarity errors. Orientation is the undirected long axis (mod 180°). Polarity is caught only for parts with a visible mark in `POLARITY_MARKS` (the diode band so far); a polarized part with no listed mark is **not** checked. If the mark didn't show in the expert's recording, the step falls back to the worker confirming it.
- Can't catch seating, crimp, or torque (route to `human`), parts hidden under parts, internal defects. Gloves untested.
- Tracks steps, never people.

## 7. Open items

- Real board measurements, zones, and color thresholds from real frames.
- SAM 3.1 segmenter client (`Detection(label, mask, score)`) and Muse Spark judge, from the official docs.
- TTS choice; Voice Transcribe language support; team eligibility for Indie.

## 8. Status (updated Oct 28, 2026)

### Done (no paid API calls made)
- Core transcribed from the handoff brief: board, observe, plan, verifier, gate. The original tests weren't in the brief, so they were re-created from the behaviors it lists.
- **Gate/verifier deadlock fixed** (`loop.py`): forced rechecks every 1.0 s while VERIFYING/INCOMPLETE, max 5 per step.
- **Second witness interface** (`judge.py` + `StepVerifier(judge=...)`): tested with a FakeJudge only.
- **Judge "match" is clean evidence** at the Judge's own rates, floored at the prior. A still scene the segmenter misreads used to sit in VERIFYING at P ≈ 9% until the recheck budget ran out; now one flag + three "match" answers reach PASS (3 judge calls, 3 of 5 rechecks).
- **Reversed polarity is caught:** parts with a mark get a directed angle (mark centroid − body centroid, mod 360°); the plan stores `polarity_deg`; a direction more than `polarity_tol` (90°) off is a `polarity` mismatch, and a mark that is expected but not seen makes the slot UNKNOWN. `test_backwards_diode_fails` replaces the old known-gap test. If the expert's recording doesn't show the mark, the compiler makes that step `human` and adds a `polarity_mark_not_seen` warning instead of dropping polarity.
- **Judge "mismatch" uses the Judge's own ratio** $r_J/a_J$ (9× at the placeholders), not the segmenter's 99×. Still-scene trace with a judge that always says mismatch: P = 0.090 (segmenter) → 0.471 → 0.889 → **0.986 FAIL**, so 3 judge calls and 3 of 5 rechecks (pinned by `test_judge_mismatch_trace_to_fail_on_a_still_scene`).
- **Wire-safe observation:** insertion zones, wire ends along the principal axis, median-HSV color overriding the label.
- **Plan from geometry** (`compile.py`): $O_k \setminus O_{k-1}$; no-change steps become `human`. Rigid parts now carry the expert's measured orientation into the plan, and the verifier checks it on later builds.
- **`scripts/make_markers.py`**: DICT_4X4_50 ids 0–3, 300 dpi Letter/A4 PDF, size from `board.json`, 150 mm printed ruler for checking print scale.
- **Paper board** (`scripts/make_paper_board.py`): one letter page (215.9 × 279.4 mm) is the whole board, with 30 mm ArUco ids 0–3 at the corners, six labeled slots T1–T6 with dashed 8 × 8 mm insertion zones, and a 150 mm ruler. It writes `config/board_paper.json` from the same constants. Tests find all four markers in the rendered page, map zone centres back within 0.5 mm through the homography, find the slot outlines at the config's mm, observe a wire drawn into T4 as T4 only, and count 151 ruler ticks over 150 mm.
- **`test_photos/truth.json`** template: photo name → `{zone: part}`, unlisted zones empty. A test keeps it to zones T1–T6.
- **88 tests pass** (`python -m unittest discover -v`). Every test is synthetic: no camera, no API.

### Faked or untested
- No SAM 3.1 segmenter client and no Muse Spark judge in this repo yet; the loop has only run against fakes.
- `r_judge = 0.9`, `a_judge = 0.1` are made-up placeholders, not measured, and both judge answers now depend on them. One "match" clears `settle_p` only if $\frac{1-r_J}{1-a_J} < 0.53$. FAIL takes 3 judge mismatches at $r_J/a_J = 9$ (P = 0.889 after two, just under `fail_p` = 0.9); two would do at $r_J/a_J \ge 9.54$, and below about 2.5 FAIL can't fire within the 5-recheck budget on a still scene.
- `config/board.json` slots, zones, and markers are placeholders. Color thresholds are guesses, not tuned on real frames.
- The paper board has only been checked as a rendered image, never printed or photographed. On paper, wires lie flat on boxes instead of going into terminals, so insertion is only simulated.
- The marker PDF is hand-written. Tests decode it back pixel for pixel and check the xref, but it hasn't been opened in a real PDF viewer or printed yet. Print it and measure the ruler before trusting it.
- Orientation of rigid parts is only tested on hand-made `Seen` angles, not on real masks of a real part. Polarity is tested on synthetic rectangles only: whether SAM 3.1 returns a usable mask for the prompt "diode band" is untested.
- No camera loop, voice, TTS, or UI. `live_overlay.py` from the brief was not carried over (no source).

### Known edge cases (your call)
- The recheck cap is per step. A worker who makes several mistakes in one step can exhaust it, and the step then waits for the next gated change.
- UNKNOWN is not rechecked. After a judge "unsure" on a still scene, the loop waits for movement or a worker confirm.
- After a "match", the slot's flag count is kept, so every recheck on a still misread scene is another (paid) judge call, bounded by `max_rechecks`.
- A band unseen in the expert's recording makes the whole step `human`, including any other parts it places. Nothing yet shows `warnings` to the expert.
- A band hidden during the live build (finger, glare, band face-down) makes the slot UNKNOWN, and UNKNOWN isn't rechecked, so the step waits for movement.
- `polarity_tol = 90°` and the 2 mm reach for matching a band to its body are guesses.

### Tomorrow (Oct 29)
**You (no code):**
1. `python scripts/make_paper_board.py`, print `markers/paper_board.pdf` at 100% / Actual size. Check that the ruler reads 150 mm and a marker edge reads 30 mm on a real ruler. If either is off, fix the print settings before going on.
2. Tape the page flat under the overhead camera, with the lamp diffused.
3. Take 5 to 10 photos: empty board; wires in a few zones; a wire crossing one zone on its way to another; the diode both ways round; a hand over a slot. Put them in `test_photos/` and replace the `example_*` entries in `truth.json` with what is really in each zone.
4. Set a budget for SAM 3.1 calls on those photos (Rules: no budget means no calls).
5. Decide whether the generated `markers/` folder should be gitignored.

**Then the agent:**
1. SAM 3.1 segmenter returning `Detection(label, mask, score)`, built from the official docs, run on `test_photos/` within the budget. Cache every response and replay it in tests.
2. Score `observe()` against `truth.json` on the paper board; tune zones and color thresholds from the real frames.
3. Muse Spark judge behind the `Judge` protocol.
4. Day 3 vertical slice: narration → compile → validate → verify → spoken response.
