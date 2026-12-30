# assemvio/voice

Assemvio's voice, out and in. Out: every instruction, fix and answer is said aloud (this page). In: spoken commands and
questions with `--voice` ([docs/VOICE.md](../../docs/VOICE.md)).

```python
from assemvio.tts_piper import speak    # Piper if voices/ has the model, else pyttsx3
speak("Blue wire: move it to terminal 3.")   # blocks until said; never raises
```

Set **earbuds as the default output device**: `speak()` plays through the default output. `sounddevice`
(Piper audio and the check tick) and `pyttsx3` (fallback voice) are in the main `requirements.txt`.

## Piper voice

Download `en_US-ljspeech-medium.onnx` and `en_US-ljspeech-medium.onnx.json` from
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/ljspeech/medium) into
`voices/` (gitignored). Or set `ASSEMVIO_PIPER_MODEL` to any `.onnx` voice with its `.onnx.json` beside it.
With no model file, `speak()` uses `pyttsx3` (Windows SAPI5).

**Licences.**
- Voice `en_US-ljspeech-medium`: trained from scratch on the LJ Speech dataset, licence **public domain**
  (its `MODEL_CARD` in rhasspy/piper-voices). Another voice: read its `MODEL_CARD` before using it in a demo.
- `piper-tts` 1.8 is **GPL-3.0-or-later**. Assemvio installs it as a dependency and calls its public API
  (`PiperVoice.load`, `PiperVoice.synthesize`); no Piper code is copied into this repo.
- `pyttsx3` 2.99 is MPL-2.0; `sounddevice` is MIT.

## Files

```
assemvio/tts_piper.py   speak() with Piper; falls back to voice/tts.py
assemvio/voice/
  __init__.py     speak re-export (pyttsx3)
  tts.py          speak() via pyttsx3, a fresh engine per line (SAPI5 goes silent on a reused one)
  mic_state.py    "speaking" flag with a 0.3 s tail; set by both speak paths
  ears.py, models.py, match.py, commands.py, control.py   voice input
  cue.py          the short tick played during each shape check
tests/test_tts.py, tests/test_tts_piper.py, tests/test_speak_path.py, tests/test_cue.py
```

No paid calls: speech is local.

`tts.py`, `mic_state.py` and parts of `tts_piper.py` were rewritten on Nov 4 from their public interface
only, after an early voice prototype by another author was removed (see the top-level README, Credits).
