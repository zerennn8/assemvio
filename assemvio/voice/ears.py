"""The microphone: sound in, finished utterances out as text. Everything stays on this computer and no audio is kept.

    ears = Ears(load=models.Recognizer, load_vad=models.SileroVad)
    ears.start()
    for text in ears.heard(): ...        # camera thread, once per frame; never waits

One thread owns the microphone, the voice detector and the recognizer. Sound that arrives while Assemvio is talking
(mic_state) is thrown away, along with any utterance it interrupts, so the station never obeys its own voice.
Turning the microphone off closes the device.
"""
import logging
import queue
import threading
from collections import deque

import numpy as np

from . import mic_state

log = logging.getLogger("assemvio.voice")

RATE = 16_000
BLOCK = 512              # 32 ms: the size the voice detector takes
SPEECH, QUIET = 0.5, 0.35   # the detector's probability to open an utterance, and to count as silence inside one
OPEN_BLOCKS = 2          # this many speech blocks in a row open one: a clank is one block
BEFORE_BLOCKS = 10       # sound kept from before it opened, so the first consonant isn't cut
END_BLOCKS = 16          # about half a second of quiet ends it
MAX_BLOCKS = 470         # about 15 s; a longer run of speech is handed over in pieces
FAR = 0.35               # quieter than this share of the loudest sound in the utterance (-9 dB) is not the worker: people
                         # talking further away neither keep an utterance open nor stay on the front of it
LOUD_BLOCKS = 4          # "the loudest sound" lasted this many blocks: a clank doesn't make the worker's voice count as far
RETRY_S = 5.0            # between tries to open a microphone that isn't there
STALL_S = 2.0            # no sound at all for this long: the microphone was unplugged

LOADING, LISTENING, HEARING, OFF, NO_MIC, FAILED = "loading", "listening", "hearing", "off", "no microphone", "failed"


def _level(block):
    return float(np.sqrt(np.mean(np.square(block))))


class Utterances:
    """feed(block) -> the finished utterance (float32), or None."""

    def __init__(self, vad):
        self.vad = vad
        self.reset()

    def reset(self):
        self.vad.reset()
        self._before, self._blocks = deque(maxlen=BEFORE_BLOCKS), []
        self._speech = self._quiet = 0

    @property
    def open(self):
        return bool(self._blocks)

    def feed(self, block):
        p = self.vad(block)
        if not self._blocks:
            self._before.append(block)
            self._speech = self._speech + 1 if p >= SPEECH else 0
            if self._speech >= OPEN_BLOCKS:
                self._blocks, self._quiet = list(self._before), 0
                self._levels = sorted(map(_level, self._blocks))[-LOUD_BLOCKS:]
            return None
        self._blocks.append(block)
        self._levels = sorted([*self._levels, _level(block)])[-LOUD_BLOCKS:]
        self._quiet = self._quiet + 1 if p < QUIET or _level(block) < FAR * self._levels[0] else 0
        if self._quiet < END_BLOCKS and len(self._blocks) < MAX_BLOCKS:
            return None
        near = next(i for i, b in enumerate(self._blocks) if _level(b) >= FAR * self._levels[0])
        audio = np.concatenate(self._blocks[max(0, near - BEFORE_BLOCKS):])
        self.reset()
        return audio


def open_mic(on_block):
    """Start the default microphone; on_block(float32 block) runs on PortAudio's thread. Returns the stream."""
    import sounddevice   # lazy: tests and machines without audio never load it
    stream = sounddevice.InputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype="float32",
                                     callback=lambda data, frames, when, status: on_block(data[:, 0].copy()))
    try:
        stream.start()
    except Exception:
        stream.close()
        raise
    return stream


class Ears:
    def __init__(self, load, load_vad, mic=open_mic, muted=mic_state.mic_muted, retry_s=RETRY_S, stall_s=STALL_S):
        self.load, self.load_vad, self.mic, self.muted = load, load_vad, mic, muted
        self.retry_s, self.stall_s = retry_s, stall_s
        self.state = LOADING
        self.on = True
        self._blocks, self._texts = queue.Queue(), queue.Queue()
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, name="assemvio-ears", daemon=True)

    # ------------------------------------------------------------ camera thread

    def start(self):
        self._thread.start()

    def heard(self):
        """The texts finished since the last call, oldest first."""
        out = []
        while True:
            try:
                out.append(self._texts.get_nowait())
            except queue.Empty:
                return out if self.on else []

    def switch(self, on):
        self.on = on
        self._wake.set()

    def stop(self, timeout=2.0):
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout)

    # ------------------------------------------------------------ its own thread

    def _run(self):
        try:
            recognize, utterances = self.load(), Utterances(self.load_vad())
            recognize(np.zeros(RATE, np.float32))   # the first call is the slow one
        except Exception as e:
            log.error("voice input can't start (%s): %s", type(e).__name__, e)
            self.state = FAILED
            return
        while not self._stop.is_set():
            self._wake.clear()
            if not self.on:
                self.state = OFF
                self._wake.wait()
                continue
            try:
                stream = self.mic(self._arrived)
            except Exception as e:
                if self.state != NO_MIC:
                    log.warning("no microphone (%s): %s", type(e).__name__, e)
                self.state = NO_MIC
                self._wake.wait(self.retry_s)
                continue
            try:
                self._listen(recognize, utterances)
            except Exception:
                log.exception("voice input: listening again after an error")
            finally:
                try:
                    stream.close()
                except Exception as e:
                    log.warning("closing the microphone failed (%s): %s", type(e).__name__, e)

    def _arrived(self, block):
        # Asked now, not when the block is processed: by then Assemvio may have stopped talking.
        self._blocks.put(None if self.muted() else block)

    def _listen(self, recognize, utterances):
        """Until switched off, stopped, or the microphone goes silent for good."""
        while not self._blocks.empty():   # from before it was switched off
            self._blocks.get_nowait()
        utterances.reset()
        self.state = LISTENING
        while self.on and not self._stop.is_set():
            try:
                block = self._blocks.get(timeout=self.stall_s)
            except queue.Empty:
                log.warning("the microphone stopped sending sound")
                self.state = NO_MIC
                return
            if block is None:
                if utterances.open or self.state == HEARING:
                    self.state = LISTENING
                utterances.reset()
                continue
            audio = utterances.feed(block)
            self.state = HEARING if utterances.open else LISTENING
            if audio is not None:
                text = recognize(audio).strip()
                if text:
                    self._texts.put(text)
