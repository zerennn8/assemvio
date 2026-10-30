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
python -m piper.download_voices en_US-ljspeech-medium --download-dir voices
python scripts/tts_bench.py --old       # first audio for 28 and 80 chars; target < 0.5 s on 28 (pyttsx3: 3.3 s)
```

Or set `ASSEMVIO_PIPER_MODEL` to any `.onnx` voice (its `.onnx.json` beside it). `voices/` is gitignored.

Default voice: **en_US-ljspeech-medium**, license **public domain (LJ Speech dataset, trained from scratch)**.
No attribution is required. It was chosen as the clearest of the three on paper: one reader, 24 hours of
consistent recordings, versus home-recorded LibriVox for Kristin and Norman. That's a judgment, not a
listening test, so swap it with `ASSEMVIO_PIPER_MODEL` if another sounds clearer on the earbuds.

Engine: piper-tts 1.8.0, GPL-3.0-or-later (it phonemizes with espeak-ng, also GPL). Each voice has its own
license, from its `MODEL_CARD`.

### Voices checked (Oct 29, 2026)

Only voices **trained from scratch on public-domain or CC BY data** are listed as usable. A voice fine-tuned
from another inherits that voice's data, and most Piper English voices are fine-tuned from Lessac or Ryan:

| Voice | Dataset license (MODEL_CARD) | Trained | First chunk, 28 chars | 80 chars | Usable |
|---|---|---|---|---|---|
| **en_US-ljspeech-medium** (US female) | public domain (LJ Speech) | from scratch | **0.09 s** (total 0.19 s) | 0.18 s (0.43 s) | yes |
| **en_US-kristin-medium** (US female) | public domain (LibriVox) | from scratch | **0.09 s** (total 0.20 s) | 0.19 s (0.39 s) | yes |
| **en_US-norman-medium** (US male) | public domain (LibriVox) | from scratch | **0.08 s** (total 0.17 s) | 0.18 s (0.36 s) | yes |
| en_US-lessac-medium (used only if `ASSEMVIO_PIPER_MODEL` names it) | Blizzard 2013 license: "Research Purposes" only, excludes any commercial purpose, no redistribution | from scratch | not benched | | **no** |
| en_US-ryan-* | CC BY-NC-SA 4.0 (non-commercial) | from scratch | not benched | | **no** |
| amy/danny/kathleen-low, en_GB alan/southern_english_female-low | own data varies | fine-tuned from Ryan (NC) | not benched | | **no** |
| libritts_r, vctk, arctic, alba, jenny_dioco, northern_english_male | own data CC BY / other | fine-tuned from Lessac | not benched | | **no** |
| en_US-libritts-high, en_GB-cori-high, en_US-john-medium | CC BY 4.0 / public domain / public domain | scratch / scratch / from Kristin | not benched | | yes (spares) |

Timing: `python scripts/tts_bench.py --model voices/<voice>.onnx --no-play --repeat 5` (median of 5, model
loaded beforehand). `--no-play` means **synthesis until the first chunk exists, with no output device**: it
ran in a 2-vCPU cloud container (Xeon 2.8 GHz) with no PortAudio. On the real laptop, first audio adds opening
the output stream and filling its buffer, so rerun without `--no-play` there. Piper synthesizes per sentence,
so the 28-char line's first chunk is "Step 2 done."

Source of these files: the sherpa-onnx GitHub mirror of the Piper voices
(`github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-<voice>.tar.bz2`), because Hugging Face
was unreachable from the build container. sherpa-onnx adds ONNX metadata, so the hashes differ from Hugging
Face's; the weights and `.onnx.json` are Piper's. On your machine the canonical download is
`python -m piper.download_voices en_US-norman-medium --download-dir voices`. Keep each `MODEL_CARD` beside its
voice; `voices/` is gitignored and voice files are never committed.

To use another voice, set `ASSEMVIO_PIPER_MODEL=voices/en_US-norman-medium.onnx` in `.env`. The default is
ljspeech-medium (above); Lessac is never loaded unless that variable names it, since its license is research-only.
Public-domain voices need no attribution; libritts-high (CC BY 4.0) would need a credit line.

## Always-on listening (listener.py + intents.py)

```python
from assemvio.voice.listener import Listener

def on_intent(intent, transcript, t_monotonic):   # runs on the listener's thread
    print(intent.kind.value, intent.text, transcript)

with Listener(on_intent):                          # mic -> Muse Voice Transcribe realtime, ENDPOINTING
    ...
```

- **No push-to-talk.** The server finds where each turn starts and ends, and each `speechComplete` becomes one
  `intents.parse()` and one `on_intent` call. `t_monotonic` is the end of speech: the capture time of the last
  voiced mic frame in that turn.
- **Grammar** (`intents.py`, no LLM): CHECK (`check`, `done`, `check it`), REPEAT (`repeat`, `say that again`),
  CONFIRM (`confirm`, `confirmed`), LEARN(text) (first word `learn`), QUESTION(text) (first word
  what/why/how/where/which/is/does, or a final `?`), else NONE. It matches whole words, so `deck`,
  `checkers` and `con firm` are NONE. The order is commands first, so `Done?` is CHECK.
- **Mute.** While `speak()` talks (`mic_state`), the frames sent are zeros. The stream stays real-time and the
  reply never reaches the server.
- **Budget: calls.** One realtime session is one call in the shared daily ledger (`ASSEMVIO_VOICE_MAX`, else
  `MAX_API_CALLS`). At 0 no socket opens. Every reopen after an idle close is a new session, so allow for a few
  calls per working session (e.g. `ASSEMVIO_VOICE_MAX=30`).
- **Budget: minutes** (`ASSEMVIO_VOICE_MAX_MIN`, default 10). Open-socket time per day goes in
  `cache/sam/voice_seconds.json`, beside the call ledger, with the same lock and atomic replace. Price is
  $0.18 per hour of audio, so 10 min is about 3 cents a day. At the cap the session closes and the Listener
  stops (`status == "minutes"`).
- **Idle close.** After 60 s with no voiced frame, the socket closes and the Listener goes `dormant`. The mic
  keeps running locally with no network. Two voiced 80 ms frames in a row (at `VOICE_SILENCE_DBFS`) reopen it,
  and the last 1.5 s of audio is sent first, so the words that woke it are transcribed too. The first
  utterance after a reopen is slower by the connect time.
- **Bench:** `python scripts/voice_bench.py --count 20 --max-calls 1` (real mic). It reports p50/p95 of end
  of speech to intent; the target is p50 < 1.5 s.

## Try it

```
python scripts/voice_demo.py           # hold SPACE, ask, hear the canned reply, Esc to quit
python -m unittest tests.test_voice -v  # offline: no API calls, no mic, no speakers
```

## How it follows the rules

| Rule | Where |
|---|---|
| Key only from `.env` (python-dotenv), never logged | `config.py` (`repr` hides it); `client.py` puts it only in the Authorization header |
| Count every API call that gets a response, except 429 | `client.py`: a budget slot is reserved before sending and released on a 429 or when no response arrives |
| Stop at `MAX_API_CALLS` | `client.py` + `assemvio/budget.py`: counted per day in the ledger shared with SAM (`cache/sam/calls.json`), thread-safe |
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
  intents.py      parse(transcript) -> Intent, the fixed keyword grammar
  listener.py     Listener(on_intent): realtime ENDPOINTING sessions, mute, ledger
tests/test_voice.py, tests/fixtures/voice/   offline tests + fixtures (make_fixtures.py regenerates them)
tests/test_intents.py, tests/test_listener.py, tests/test_voice_bench.py, tests/test_tts_bench.py
scripts/voice_demo.py, scripts/voice_bench.py, scripts/tts_bench.py
```

Before every push: `git status`. No `.env` and no `cache/` should appear.
