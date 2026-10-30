# Assemvio

**Show it once, and your new hire builds it right.** An expert wires a job once while talking; Assemvio turns
the narration into an approved, executable step plan. A new hire then builds with a voice in their ear while
an overhead camera checks every wire: which terminal, which colour, whether the step is done. Code decides
(slot membership, the per-slot belief tracker, PASS / FAIL / UNKNOWN / VERIFYING / INCOMPLETE); models only
judge and explain (SAM 3.1 masks, Muse Spark wording and second opinions). When the evidence isn't good
enough it says "not sure" instead of guessing, and a FAIL or UNKNOWN step can't be skipped with "next".

## Hardware

- Overhead USB webcam, 1920×1080 (measured rig: camera index 1, DirectShow, ~32 cm up, zoom 250; see
  [docs/HARDWARE.md](docs/HARDWARE.md))
- Diffused desk lamp
- The paper board: one Letter page printed at 100 % (`markers/paper_board.pdf`), taped flat
- Green pluggable terminal block, 0.2 in pitch (`config/terminal_block.json`)
- Coloured hook-up wire: red, black, blue, green, yellow
- Earbuds or a headset with a mic (voice), set as the default devices
- Optional: a 16 GB GPU to compile plans locally with Muse Glimmer ([docs/GLIMMER.md](docs/GLIMMER.md))

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

Put `META_API_KEY` and `MAX_API_CALLS` in `.env` (gitignored). No budget means `MAX_API_CALLS=0`: no paid calls.

## Run

```powershell
python scripts/make_paper_board.py          # print markers/paper_board.pdf at 100 %; check the 150 mm ruler
python scripts/check_rig.py --live --cam 1  # live overlay; s saves a frame, q quits; PASS needs rho_eff >= 3.3
python scripts/camera_settings.py save      # store the camera's UVC settings in config/camera.json
python scripts/perceive_photo.py test_photos/01_baseline.png   # one photo vs test_photos/truth.json
assemvio-mentor                             # the mentor: n = step done, r = repeat, ? = ask, q = quit
python scripts/voice_demo.py                # hold SPACE, ask, hear the reply
```

Frames go to `frames/`, debug images to `debug/`, API responses to `cache/` (all gitignored).
Kept evaluation data lives in `test_photos/` and `eval/data/` (tracked).

## Tests (offline)

```powershell
python -m unittest discover -v
```

Every test is synthetic or replays cached responses: no camera, no microphone, no network, no paid calls.
`pytest` works too.

## Environment variables

| Name | What it does | Default |
|---|---|---|
| `ASSEMVIO_COMPILER` | Which model compiles narration into a plan: `spark` (paid, budgeted) or `glimmer` (local) | `spark` |
| `ASSEMVIO_OLLAMA_URL` | Ollama server for the Glimmer compiler | `http://localhost:11434` |
| `ASSEMVIO_GLIMMER_MODEL` | Ollama tag for Glimmer | `muse-glimmer:30b-q4_K_M` |
| `ASSEMVIO_GLIMMER_GPU_LAYERS` | Layers Ollama puts on the GPU (`num_gpu`) | Ollama's choice |
| `ASSEMVIO_PIPER_MODEL` | Piper `.onnx` voice for offline TTS | `voices/en_US-lessac-medium.onnx` |
| `ASSEMVIO_API_MAX_CALLS` | Global kill switch and ceiling on every provider's daily calls. `0`: SAM, Spark, Glimmer and voice make no request (`ApiDisabled`) | `50` |
| `ASSEMVIO_SAM_MAX` | Daily SAM 3.1 calls; effective cap = min(this, global, `MAX_API_CALLS`) | global cap |
| `ASSEMVIO_SPARK_MAX` | Daily Muse Spark calls; effective cap = min(this, global, 50) | global cap |
| `ASSEMVIO_VOICE_MAX` | Daily Voice Transcribe calls; effective cap = min(this, global, `MAX_API_CALLS`) | global cap |

The pre-rename names (old prefix, same suffix) still work for now and log a one-line deprecation warning
(`assemvio/config_env.py`). Keys and budgets (`META_API_KEY`, `MAX_API_CALLS`, `VOICE_*`) are read from `.env`.

## Honest scope

Catches missing, wrong-part, wrong-place, wrong-orientation and reversed-polarity errors. It can't see
seating, crimp or torque (those steps go to the worker to confirm), parts hidden under parts, or internal
defects. It tracks steps, never people.

## AI tools

Built with Claude Code as the coding agent; the builder made the design calls and reviewed every change.

---

Built during the Meta hackathon, Oct 26–Nov 4, 2026.
