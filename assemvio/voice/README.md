# assemvio/voice

The ears and mouth of Assemvio: push-to-talk listening, spoken replies, and
transcription of the expert's narration. The contract lives in `docs/VOICE_SPEC.md`.

```python
from assemvio import voice

utt = voice.listen()                    # hold SPACE, speak, release -> Utterance | None
voice.speak("Next, slot three.")        # blocks; mic is muted while it talks
t = voice.transcribe_file("narr.wav")   # Transcript | None (timestamped segments)
```

## Setup

```
python -m pip install -r requirements.txt
```

The voice packages (`sounddevice`, `pynput`, `pyttsx3`) are pinned in the main `requirements.txt`.

`.env` (never commit it):

```
META_API_KEY=<from Zeren>
MAX_API_CALLS=30                          # per day, shared with SAM; unset or 0 means no calls
# optional
VOICE_KEYWORDS=JST connector,breadboard   # bias recognition toward part names
VOICE_SILENCE_DBFS=-42                    # raise toward -35 for noisy rooms, lower toward -50 for quiet mics
```

Set **earbuds as the default output device**: `speak()` plays through the default output.
On Linux, `pyttsx3` also needs `espeak-ng`, and `sounddevice` needs PortAudio (`libportaudio2`).
On macOS, allow the terminal under Accessibility, which `pynput` needs to read SPACE.

## Piper voice (assemvio/tts_piper.py)

`scripts/mentor_demo.py` speaks with Piper when a voice model is present, else with `pyttsx3`.

```
python -m piper.download_voices en_US-lessac-medium --download-dir voices
python scripts/tts_bench.py --old       # first audio for 28 and 80 chars; target < 0.5 s on 28 (pyttsx3: 3.3 s)
```

Or set `ASSEMVIO_PIPER_MODEL` to any `.onnx` voice (its `.onnx.json` beside it). `voices/` is gitignored.

| Field | Value |
|---|---|
| Engine | piper-tts 1.8.0, GPL-3.0-or-later |
| Voice | en_US-lessac-medium (not yet downloaded or tested) |
| Voice license | **TODO: copy from the voice's MODEL_CARD before any public demo** |

## Try it

```
python scripts/voice_demo.py           # hold SPACE, ask, hear the canned reply, Esc to quit
python -m unittest tests.test_voice -v  # offline: no API calls, no mic, no speakers
```

## How it follows the rules

| Rule | Where |
|---|---|
| Key only from `.env` (python-dotenv), never logged | `config.py` (`repr` hides it); `client.py` puts it only in the Authorization header |
| Count every API call sent, 429 and failures included | `client.py` + `assemvio/budget.py`: a budget slot is reserved under a file lock before sending and never given back |
| Stop at `MAX_API_CALLS` | `client.py` + `assemvio/budget.py`: counted per day in the ledger shared with SAM (`cache/sam/calls.json`), locked across processes and threads |
| 429: wait 1 s, 2 s, 4 s, at most 3 retries | `client.py` `RETRY_DELAYS_429` |
| Cache by audio hash | `cache/voice/<sha256(settings + wav)>.json`; cache hits cost no budget and survive restarts |
| Never crash | `listen`/`speak`/`transcribe_file` log and return `None` |
| Log latency | `listen: X s from key release to text`, `transcribe API call X s`, `speak X s` |
| No echo | earbuds, plus mic blocks dropped while `speak()` runs and for 0.3 s after (`mic_state.py`) |
| Silence costs nothing | silent clips are detected locally and never sent |

API details come from Meta's docs (dev.meta.ai/docs/speech-to-text, checked 2026-10-28):
`POST https://api.meta.ai/v1/asr/transcribe`, multipart with `request` (JSON) + `audio` (WAV),
model `muse-voice-transcribe-1.0`. `listen()` uses mode `PUSH_TO_TALK`; `transcribe_file()`
uses `ENDPOINTING`, which returns turns with `startMs`/`endMs`. Input that isn't mono 16-bit
at 16 or 24 kHz is converted locally first. Files over 9 minutes are split at a quiet point,
since the API caps audio at 10 minutes.

## Contract notes (to settle in VOICE_SPEC.md)

1. **`confidence` is always `None`.** Muse Voice Transcribe returns no confidence scores.
2. **`transcribe_file()` returns `None` on error**, following the "never crash, return None" rule.
3. **Time bases differ.** `listen()` sets `t_start`/`t_end` to wall-clock epoch seconds (SPACE
   press/release), so they line up with camera frames. `transcribe_file()` segments are in seconds
   from the start of the file.
4. **Two extra helpers.** `was_cancelled()` (did the last `listen()` end on Esc?) and `api_calls_used()`.
5. **Types are dataclasses** with `.to_dict()`: `Utterance` (frozen) and `Transcript`.
6. **The budget is per day and shared.** Voice and SAM draw from one `MAX_API_CALLS` pool in
   `cache/sam/calls.json`, and restarts don't reset it. `api_calls_used()` counts this process only.
   The cache is permanent.
7. **There's no Meta text-to-speech model** in the Model API, so `speak()` uses `pyttsx3`.

## Files

```
assemvio/voice/
  __init__.py     public API
  api.py          listen / transcribe_file (+ speak re-export)
  client.py       HTTP, budget, cache, 429 retries
  audio.py        WAV read/convert/encode, silence, hashing
  record.py       hold-SPACE recorder (sounddevice + pynput)
  tts.py          speak() via pyttsx3
  mic_state.py    mute-while-speaking flag
  config.py       .env settings
  schema.py       Utterance, Transcript
tests/test_voice.py, tests/fixtures/voice/   offline tests + fixtures (make_fixtures.py regenerates them)
scripts/voice_demo.py
```

Before every push: `git status`. No `.env` and no `cache/` should appear.
