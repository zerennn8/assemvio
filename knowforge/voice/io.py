"""listen() and speak(): push-to-talk in, text-to-speech out, with the mic gated while the speaker talks.

The keyboard, recorder and speaker are small protocols so tests (and the rest of the code) can stub them:
    keys.is_down() -> bool          recorder.start() / read_chunk() -> bytes / stop(), recorder.sample_rate
    speaker.say(text)               blocks until the speech has finished
The real ones (bottom of the file) are Windows-only and not exercised by the offline tests.
"""
import subprocess
import threading
import time

from .budget import ApiBudget
from .types import Utterance
from .wav import pcm_to_wav

MIN_PRESS_S = 0.3     # a shorter press is a tap, not speech: no call (your call to tune)
POLL_S = 0.01
TAIL_S = 0.3          # mic stays muted this long after the speech ends, for earbud leakage and room echo


class MuteGate:
    def __init__(self):
        self._e = threading.Event()

    def mute(self):
        self._e.set()

    def unmute(self):
        self._e.clear()

    @property
    def muted(self):
        return self._e.is_set()


class Voice:
    def __init__(self, transcriber, recorder, keys, speaker, clock=time.monotonic, sleep=time.sleep, tail_s=TAIL_S):
        self.transcriber, self.recorder, self.keys, self.speaker = transcriber, recorder, keys, speaker
        self.clock, self.sleep, self.tail_s, self.gate = clock, sleep, tail_s, MuteGate()

    @property
    def muted(self):
        return self.gate.muted

    def listen(self):
        """Block until the key goes down, record until it comes up, transcribe. Audio read while the gate is
        muted (the speaker is talking) is thrown away, so TTS can't come back in as input."""
        while not self.keys.is_down():
            self.sleep(POLL_S)
        t_start, frames = self.clock(), []
        self.recorder.start()
        try:
            while True:
                chunk = self.recorder.read_chunk()
                if not self.gate.muted:
                    frames.append(chunk)
                if not self.keys.is_down():
                    break
        finally:
            self.recorder.stop()
        t_end = self.clock()
        pcm = b"".join(frames)
        if len(pcm) / 2 / self.recorder.sample_rate < MIN_PRESS_S:
            return Utterance("", t_start, t_end, None)
        tr = self.transcriber.transcribe_audio(pcm_to_wav(pcm, self.recorder.sample_rate), "PUSH_TO_TALK")
        return Utterance(tr.text.strip(), t_start, t_end, None)

    def speak(self, text):
        if not text.strip():
            return
        self.gate.mute()
        try:
            self.speaker.say(text)
        finally:
            self.sleep(self.tail_s)
            self.gate.unmute()


# ---- real devices (Windows) ------------------------------------------------------------------------------

class SpaceBar:
    """Held-down state of the space bar, read globally (works whichever window has focus)."""
    def is_down(self):
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x20) & 0x8000)


class MicRecorder:
    """24 kHz mono 16-bit from the default input via the `sounddevice` package (pip install sounddevice)."""
    sample_rate = 24000
    BLOCK = 2400    # 0.1 s

    def __init__(self):
        self._stream = None

    def start(self):
        import sounddevice
        self._stream = sounddevice.RawInputStream(samplerate=self.sample_rate, channels=1, dtype="int16",
                                                  blocksize=self.BLOCK)
        self._stream.start()

    def read_chunk(self):
        data, _overflow = self._stream.read(self.BLOCK)
        return bytes(data)

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class SapiSpeaker:
    """Windows' built-in System.Speech voice through PowerShell; blocks until finished. TTS choice is still
    an open item in CLAUDE.md; this is the no-extra-install default, behind the same say() interface."""
    SCRIPT = ("Add-Type -AssemblyName System.Speech; "
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak($env:KF_SPEAK_TEXT)")

    def __init__(self, run=subprocess.run):
        self._run = run

    def say(self, text):
        import os
        self._run(["powershell", "-NoProfile", "-Command", self.SCRIPT], check=True,
                  env={**os.environ, "KF_SPEAK_TEXT": text})


def default_voice(budget=None):
    from .muse import MuseTranscriber
    return Voice(MuseTranscriber(budget=budget or ApiBudget()), MicRecorder(), SpaceBar(), SapiSpeaker())
