# assemvio/voice

Assemvio's spoken output: each instruction, fix and answer is said aloud. Voice **input** (Muse Voice
Transcribe listener, keyword intents, push-to-talk) was removed from the submission on Nov 4; keys are the
only control path (`scripts/mentor_demo.py`: n, c, r, ?, L, q).

```python
from assemvio.tts_piper import speak    # Piper if voices/ has a model, else pyttsx3
speak("Next, slot three.")              # blocks; never raises
```

## Setup

```
python -m pip install -r requirements.txt
```

`sounddevice` (audio out for Piper and the check tick) and `pyttsx3` (fallback voice) are pinned in the main
`requirements.txt`. Set **earbuds as the default output device**: `speak()` plays through the default output.
On Linux, `pyttsx3` also needs `espeak-ng`, and `sounddevice` needs PortAudio (`libportaudio2`).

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

## Files

```
assemvio/tts_piper.py   speak() with Piper, falling back to voice/tts.py
assemvio/voice/
  __init__.py     speak re-export
  tts.py          speak() via pyttsx3 (a fresh engine per line; SAPI5 goes silent on reuse)
  mic_state.py    speaking flag (+0.3 s tail), read by the Piper and pyttsx3 paths
  cue.py          the 60 ms tick played during each SAM check
tests/test_tts.py, tests/test_tts_piper.py, tests/test_tts_bench.py, tests/test_cue.py
scripts/tts_bench.py
```

No paid calls: speech is local. `voices/` (model files) is gitignored.
