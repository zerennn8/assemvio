# Assemvio

**Show it once, and your new hire builds it right.**

An expert wires a terminal block once, then types a short narration. Assemvio turns that into a step plan. A new hire then
builds it with a voice in their ear while an overhead camera checks every wire: which terminal, which colour,
whether the step is done. When the evidence isn't good enough, it says "not sure" instead of guessing.

## The verifier decides, Spark explains

Every PASS / FAIL / UNSURE comes from deterministic code: set differences against the plan's expected state,
terminal membership from wire ends, a per-terminal belief tracker, and a cross-check between two witnesses
(SAM 3.1 masks and a colour threshold). Same frame in, same verdict out.

Muse Spark never sets a verdict. It compiles the expert's narration into a plan (which code then validates
with `Plan.from_dict`) and answers the worker's questions about the last look. Nothing it says changes a
verdict. Step instructions are code templates today (`say_instruction` in `assemvio/mentor.py`). A FAIL or UNSURE step can't be skipped with "next".

## Models

| Model | Provider | Used for | Where |
|---|---|---|---|
| SAM 3.1 | Meta (API) | Wire masks on a checked frame | `assemvio/perceive.py` |
| Muse Spark | Meta (API) | Plan compile from narration, spoken answers | `assemvio/spark.py`, `assemvio/compile_text.py`, `assemvio/answer.py` |
| Muse Glimmer | Meta, open weights (Apache-2.0) | Optional local plan compiler via Ollama | `assemvio/glimmer.py`, [docs/GLIMMER.md](docs/GLIMMER.md) |
| Piper TTS | Not Meta (open source, GPL-3.0) | Offline speech; default voice `en_US-ljspeech-medium` (public domain) | `assemvio/tts_piper.py` |

Paid calls go through a budget ledger (`assemvio/budget.py`). No budget in `.env` means zero calls.

## Pipeline

```mermaid
flowchart LR
    CAM[Overhead camera] --> GATE[View gate<br/>still, 4 markers, no hand, px/mm]
    GATE -->|changed or recheck| SAM[SAM 3.1 masks<br/>perception lane]
    GATE --> COL[Colour witness<br/>red / blue / yellow]
    SAM --> OBS[Observe<br/>wire ends to terminals]
    COL --> XC[Cross-check<br/>SAM vs colour]
    OBS --> XC
    PLAN[Approved plan<br/>expected state E_k] --> XC
    XC --> V{Verdict<br/>PASS / FAIL / UNSURE}
    V --> SAY[Words<br/>code template]
    SAY --> TTS[Piper TTS<br/>speech lane]
    KEYS[Keys n / c / r / ? / L] -->|check / confirm / repeat| V
    KEYS -->|? question| SPK[Muse Spark answer]
    KEYS -->|L learn| NAR
    SPK --> TTS
    NAR[Expert narration] --> CMP[Spark or Glimmer compile] --> VAL[Plan.from_dict] --> PLAN
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What I built vs what Meta provides

**Meta provides:** SAM 3.1 (segmentation), Muse Spark (language and vision answers), Muse Glimmer weights, and the `meta-sam-parser` package for SAM's response format.

**I built:** everything that decides. The paper board and its ArUco homography, the terminal-block geometry,
wire-end-to-terminal observation, the colour witness, the SAM/colour cross-check, the belief tracker and
verdict states, plan schema and validation, learn mode (look + narration to plan),
the two-lane worker so the camera window never waits on a model, the budget ledger and response caches, the
event log and shift report, the blind-eval scorer, and the offline test suite.

The event log is wired into the demo: each run of `scripts/mentor_demo.py` writes `logs/<session_id>.jsonl`
(format and hook points in [docs/EVENTS.md](docs/EVENTS.md)).

## Setup (Windows, PowerShell)

Python 3.12+ (tested on 3.12; fresh clone also passes on 3.13).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

Put `META_API_KEY` and `MAX_API_CALLS` in `.env` (gitignored). `MAX_API_CALLS=0` or no value means no paid calls.

Hardware: overhead USB webcam (1920×1080), diffused lamp, the paper board printed at 100 %, a green pluggable
terminal block (0.2 in pitch), coloured hook-up wire, a headset. Rig numbers: [docs/HARDWARE.md](docs/HARDWARE.md).

## Run

```powershell
python scripts/make_paper_board.py          # print markers/paper_board.pdf at 100 %; check the 150 mm ruler
python scripts/check_rig.py --live --cam 1  # live overlay; s saves a frame, q quits
python scripts/camera_settings.py save      # store the camera's UVC settings in config/camera.json
assemvio-mentor                             # n = check step, c = confirm a human step, r = repeat, ? = ask, L = learn, q = quit
```

## Environment variables

| Name | What it does | Default |
|---|---|---|
| `ASSEMVIO_COMPILER` | Which model compiles narration into a plan: `spark` (paid, budgeted) or `glimmer` (local) | `spark` |
| `ASSEMVIO_OLLAMA_URL` | Ollama server for the Glimmer compiler | `http://localhost:11434` |
| `ASSEMVIO_GLIMMER_MODEL` | Ollama tag for Glimmer | `muse-glimmer:30b-q4_K_M` |
| `ASSEMVIO_GLIMMER_GPU_LAYERS` | Layers Ollama puts on the GPU (`num_gpu`) | Ollama's choice |
| `ASSEMVIO_PIPER_MODEL` | Piper `.onnx` voice for offline TTS | `voices/en_US-ljspeech-medium.onnx` |

Pre-rename names still work with a deprecation warning (`assemvio/config_env.py`).

## Tests (offline)

```powershell
python -m pytest -q
```

No camera, network or paid calls: tests are synthetic or replay cached responses.

## Results

Live development tests on the real rig, with mistakes planted by the builder. They are small, unblinded
and preliminary: they show the loop works, not how often it is right. The blind evaluation has not been run.

| Measure | Value |
|---|---|
| Planted wrong-terminal wires | 4 of 4 flagged FAIL; 0 wrong placements passed (live development tests, mistakes planted by the builder) |
| Correct placements | 6 of 7 PASS; the 7th was UNSURE after a network timeout (live development tests) |
| Learn mode | 3 of 3 (live development tests) |
| Wrong FAIL on a correct placement | 0 of 7 (live development tests) |
| UNSURE on a mistake / on a correct step | 0 of 4 / 1 of 7 (live development tests) |
| Time per check | 2 to 3 s (live development tests) |
| Speech start latency, p95 (real rig) | Not measured on the rig |
| Blind eval (N = 40) | Not yet run (N = 40 schedule in eval/) |
| Camera frame rate, 1080p YUY2 (real rig) | ~5 fps (1268 frames in ~255 s) |
| Glimmer offline compile | Offline plan compile with Muse Glimmer 30B (Ollama, 4-bit, RTX 5070 Ti laptop): plan validated; 102 s and 92.9 s at ~6 tok/s (measured Nov 2 on branch glimmer-run, before merge) |

Small N is preliminary and will be labelled so. Synthetic frame-loop timings are in [docs/PERF.md](docs/PERF.md).

## Limitations

- **Colour witness has a known bug:** on two blurred frames it reads a red smear about 4 to 6 mm left of the
  wire as a wire in T2. Pinned as an expected failure in `tests/test_colour.py`, not fixed.
- **Camera runs at about 5 fps** on the real rig: 1268 frames in about 255 s at 1920×1080 YUY2. A check lags the hand.
- **One block type:** a single green pluggable terminal block. Other blocks need a new geometry file.
- Colour witness sees red, blue and yellow (yellow hue range 10-35, from Nov 1 frames).
- **Green and black wires are unsupported by the colour witness:** the block body is green and the shroud is
  black, so those hues can't be told apart from the block. Those wires rest on SAM alone.
- **LED polarity demo is optional:** it may not appear in the demo video.
- Can't see seating, crimp or torque (the worker confirms those), parts under parts, or internal defects.
- Tracks steps, never people.

## Credits

- **Zeren Dang:** vision pipeline, verifier, learn mode, async loop, mentor.

An early voice prototype by robinwcms was removed before submission; none of his code is included.

## AI tools

Built with Claude Code as the coding agent; the builder made the design calls and reviewed every change.

---

Built during the Meta Global AI Developer Hackathon, Oct 26 to Nov 4, 2026.
