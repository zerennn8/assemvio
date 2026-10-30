"""speak(text) with Piper (local neural TTS, piper-tts 1.8), falling back to the pyttsx3 voice.

Why: pyttsx3 took 3.3 s to the first sound on a 28-char line; the target is < 0.5 s. Piper synthesizes one
chunk per sentence and we play each as soon as it's ready, so the first sound waits only for the first sentence.

No model file (ASSEMVIO_PIPER_MODEL, else voices/en_US-ljspeech-medium.onnx with its .onnx.json beside it), no
piper package, or a load error: every call goes to the old voice. A synthesis error says that line with the old
voice. Same contract as assemvio.voice.speak: blocks until done, mutes the mic meanwhile, never raises.
Download a voice with: python -m piper.download_voices en_US-ljspeech-medium --download-dir voices
Check its license (MODEL_CARD) and fill the voice license field in assemvio/voice/README.md before a demo.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from . import config_env
from .voice import mic_state

log = logging.getLogger("assemvio.voice")

ROOT = Path(__file__).resolve().parent.parent
MODEL_ENV = "ASSEMVIO_PIPER_MODEL"
# LJ Speech, public domain, trained from scratch (assemvio/voice/README.md). Lessac is research-only (Blizzard
# license), so it is used only when ASSEMVIO_PIPER_MODEL names it.
DEFAULT_MODEL = ROOT / "voices" / "en_US-ljspeech-medium.onnx"   # voices/ is gitignored: ~60 MB per voice


def model_path():
    value = config_env.get(MODEL_ENV)
    return Path(value) if value else DEFAULT_MODEL


def load_voice(path):
    from piper import PiperVoice   # lazy: tests and machines without piper never import it
    return PiperVoice.load(str(path))


def play_chunks(chunks, on_first):
    """Play int16 mono chunks through the default output as they arrive; on_first() right before the first."""
    import sounddevice as sd
    stream = None
    try:
        for c in chunks:
            if stream is None:
                stream = sd.RawOutputStream(samplerate=c.sample_rate, channels=1, dtype="int16")
                stream.start()
                on_first()
            stream.write(c.audio_int16_bytes)   # blocks only while the device buffer is full
    finally:
        if stream is not None:
            stream.stop()   # waits for the buffered audio to finish
            stream.close()


def _fallback(text):
    from .voice.tts import speak   # pyttsx3, loaded only if needed
    speak(text)


class PiperSpeak:
    """speak(text). first_audio_s / total_s: the last call's times, for scripts/tts_bench.py."""

    def __init__(self, path, load=load_voice, play=play_chunks, fallback=_fallback):
        self.path, self.load, self.play, self.fallback = Path(path), load, play, fallback
        self.voice, self.failed = None, not self.path.is_file()
        self.first_audio_s = self.total_s = None
        self._lock = threading.Lock()
        if self.failed:
            log.info("no Piper model at %s: using the old voice", self.path)

    def _voice(self):
        if self.voice is None and not self.failed:
            try:
                self.voice = self.load(self.path)
            except Exception as exc:
                self.failed = True
                log.error("Piper load failed (%s): %s; using the old voice", type(exc).__name__, exc)
        return self.voice

    def __call__(self, text):
        if not isinstance(text, str) or not text.strip():
            return
        with self._lock:
            voice = self._voice()
            if voice is None:
                return self.fallback(text)
            started = time.perf_counter()
            self.first_audio_s = None

            def first():
                self.first_audio_s = time.perf_counter() - started

            mic_state.start_speaking()
            try:
                self.play(voice.synthesize(text), first)
                error = None
            except Exception as exc:
                error = exc
            finally:
                mic_state.stop_speaking()
            if error is not None:
                log.error("Piper failed (%s): %s; saying it with the old voice", type(error).__name__, error)
                return self.fallback(text)
            self.total_s = time.perf_counter() - started
            log.info("speak (piper) first audio %.2f s, total %.2f s (%d chars)",
                     self.first_audio_s or 0.0, self.total_s, len(text))


def make_speak(path=None, **kw):
    return PiperSpeak(model_path() if path is None else path, **kw)


_default = None


def speak(text):
    """The drop-in for assemvio.voice.speak."""
    global _default
    if _default is None:
        _default = make_speak()
    _default(text)
