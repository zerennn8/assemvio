# Assemvio

**Show it once, and your new hire builds it right.**

An expert wires a terminal block once, then types a short narration. Assemvio turns that into a step plan. A new hire then
builds it with a voice in their ear while an overhead camera checks every wire: which terminal, which colour,
whether the step is done. When the evidence isn't good enough, it says "not sure" instead of guessing.

## The verifier decides, the model explains

Every PASS / FAIL / UNSURE comes from deterministic code: set differences against the plan's expected state,
terminal membership from wire ends, and a cross-check between two witnesses (a shape check that follows sharp
edges, and a colour threshold). Same frame in, same verdict out.

The language model never sets a verdict. It compiles the expert's narration into a plan (which code then validates
with `Plan.from_dict`) and answers the worker's questions about the last look. Nothing it says changes a
verdict. Step instructions are code templates today (`say_instruction` in `assemvio/mentor.py`). A FAIL or UNSURE step can't be skipped with "next".

Everything runs on the station's own computer: no camera image leaves it, and there is no API key.

## Models

| Part | What it is | Used for | Where |
|---|---|---|---|
| Shape check | Code in this repo, no model | Finds each plugged lead and its terminal on a checked frame | `assemvio/shape.py` |
| Colour check | Code in this repo, no model | Second witness on the same frame | `assemvio/colour.py` |
| Qwen3.5 9B | Open weights (Apache-2.0), through a local Ollama | Plan compile from narration, spoken answers, shift report | `assemvio/local_llm.py`, [docs/LOCAL_MODEL.md](docs/LOCAL_MODEL.md) |
| Parakeet 110M | NVIDIA, open weights (CC-BY-4.0, credit required) | Spoken commands and questions, with `--voice` | `assemvio/voice/`, [docs/VOICE.md](docs/VOICE.md) |
| Piper TTS | Open source (GPL-3.0) | Offline speech; default voice `en_US-ljspeech-medium` (public domain) | `assemvio/tts_piper.py` |

## Pipeline

```mermaid
flowchart LR
    CAM[Overhead camera] --> GATE[View gate<br/>still, 4 markers, no hand, px/mm]
    GATE -->|changed or recheck| SHP[Shape check<br/>perception lane]
    GATE --> COL[Colour witness<br/>red / blue / yellow]
    SHP --> OBS[Observe<br/>wire ends to terminals]
    COL --> XC[Cross-check<br/>shape vs colour]
    OBS --> XC
    PLAN[Approved plan<br/>expected state E_k] --> XC
    XC --> V{Verdict<br/>PASS / FAIL / UNSURE}
    V --> SAY[Words<br/>code template]
    SAY --> TTS[Piper TTS<br/>speech lane]
    KEYS[Keys n / c / r / ? / L<br/>or voice, except c and L] -->|check / confirm / repeat| V
    KEYS -->|? question| LLM[Local model answer]
    KEYS -->|L learn| NAR
    LLM --> TTS
    NAR[Expert narration] --> CMP[Local model compile] --> VAL[Plan.from_dict] --> PLAN
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What is built here

The language model and the voice are third-party (table above). Built here: everything that decides. The paper board and its ArUco homography, the terminal-block geometry,
wire-end-to-terminal observation, the shape check, the colour witness, their cross-check, the belief tracker and
verdict states, plan schema and validation, learn mode (look + narration to plan),
the two-lane worker so the camera window never waits on a model, the event log and shift report, the blind-eval scorer, and the offline test suite.

The event log is wired into the demo: each run of `scripts/mentor_demo.py` writes `logs/<session_id>.jsonl`
(format and hook points in [docs/EVENTS.md](docs/EVENTS.md)).

## Setup (Windows, PowerShell)

Python 3.12+ (tested on 3.12; fresh clone also passes on 3.13).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

Install [Ollama](https://ollama.com), then `ollama pull qwen3.5:9b` ([docs/LOCAL_MODEL.md](docs/LOCAL_MODEL.md)). No key is needed.
Settings go in `.env` (gitignored); all are optional.

Hardware: overhead USB webcam (1920×1080), diffused lamp, the paper board printed at 100 %, a green pluggable
terminal block (0.2 in pitch), coloured hook-up wire, a headset. Rig numbers: [docs/HARDWARE.md](docs/HARDWARE.md).

## Run

```powershell
python scripts/make_paper_board.py          # print markers/paper_board.pdf at 100 %; check the 150 mm ruler
python scripts/check_rig.py --live --cam 1  # live overlay; s saves a frame, q quits
python scripts/camera_settings.py save      # store the camera's UVC settings in config/camera.json
assemvio-mentor                             # n = check step, c = confirm a human step, r = repeat, ? = ask, L = learn, q = quit
```

## Build a job from a wire list

Put one wire per row in a `.csv` or `.xlsx` file with a Colour column and a Terminal column (Step and Note are
optional; `config/wire_list_example.csv` shows the shape). The file's name is the job's name.

```powershell
pip install -e .[dev]                                          # once: adds the Excel and PDF packages
assemvio-mentor --plan "Pump panel A.xlsx" --preview           # its steps, or every row that can't be used
assemvio-mentor --plan "Pump panel A.xlsx" --unit SN-1001      # build it; --unit is optional
```

The window shows the worker one step, a picture of the connector and one answer: right, wrong, wire missing or not
sure. **v** switches to the setup view for aligning the camera. **u** starts the next unit once one is finished.

Each unit gets a folder, `records/<job>/<unit>/`, with a photo per camera-checked step, `record.json`, and `record.pdf` once it
is finished. A unit left early stays UNFINISHED. If every wire was already in place at the first check, the
screen and the record say so, since that is also what the previous unit left on the bench looks like.

When the camera keeps saying "not sure", a lead can settle it: `python scripts/leads.py add "Maria"` once, then `o` at the
bench and their PIN. The record shows it as Maria's approval, never as a camera pass ([rules](docs/PILOT_PACK.md)).

Only connectors with a file in `config/` work. A new connector still needs its geometry file, and its wire
colours checked on real photos.

## Hands-free

```powershell
python scripts/get_voice_models.py   # once, about 105 MB
assemvio-mentor --voice              # "check", "repeat", "next unit", "cancel", "question, why is it wrong?"
```

A spoken command can ask for a camera check but can never pass a step. Audio stays on the computer. [docs/VOICE.md](docs/VOICE.md).

## Environment variables

| Name | What it does | Default |
|---|---|---|
| `ASSEMVIO_LLM_MODEL` | Ollama tag of the language model | `qwen3.5:9b` |
| `ASSEMVIO_OLLAMA_URL` | Ollama server | `http://localhost:11434` |
| `ASSEMVIO_LLM_GPU_LAYERS` | Layers Ollama puts on the GPU (`num_gpu`) | Ollama's choice |
| `ASSEMVIO_LLM_THINK` | Let the model think before answering | `off` |
| `ASSEMVIO_PIPER_MODEL` | Piper `.onnx` voice for offline TTS | `voices/en_US-ljspeech-medium.onnx` |

Pre-rename names still work with a deprecation warning (`assemvio/config_env.py`).

## Tests (offline)

```powershell
python -m pytest -q
```

No camera, network or language model: tests are synthetic or use the committed photos.

## Results

**These numbers predate the shape check.** They were measured with the hosted segmenter used until Dec 22, 2026;
the live tests have to be repeated with the shape check. On the committed photos the shape check reads every
terminal of all 16 labelled ones correctly (`python scripts/score_frames.py`), but it was tuned on them.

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
| Blind eval (N = 40) | Not yet run (N = 40 schedule in eval/) |

Small N is preliminary and will be labelled so. Synthetic frame-loop timings are in [docs/PERF.md](docs/PERF.md).

## Limitations

- **Colour witness has a known bug:** on two blurred frames it reads a red smear about 4 to 6 mm left of the
  wire as a wire in T2. Pinned as an expected failure in `tests/test_colour.py`, not fixed.
- **Camera runs at about 5 fps** on the real rig: 1268 frames in about 255 s at 1920×1080 YUY2. A check lags the hand.
- **The shape check needs a plug with a sharp outline on white paper**, running unbroken from the block. Bundled or
  crossing wires need a trained model.
- **Both checks trust the same block position.** If heavy camera noise shifts it, both can be wrong together.
- **One block type:** a single green pluggable terminal block. Other blocks need a new geometry file.
- Colour witness sees red, blue and yellow (yellow hue range 10-35, from Nov 1 frames).
- **Green and black wires are unsupported by the colour witness:** the block body is green and the shroud is
  black, so those hues can't be told apart from the block. Those wires rest on the shape check alone.
- **LED polarity demo is optional:** it may not appear in the demo video.
- Can't see seating, crimp or torque (the worker confirms those), parts under parts, or internal defects.
- Tracks steps, never people.

## Credits

- **Zeren Dang:** vision pipeline, verifier, learn mode, async loop, mentor.

Built during the Meta Global AI Developer Hackathon, Oct 26 to Nov 4, 2026.
