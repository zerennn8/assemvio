"""Listener(on_intent): always-on listening with Muse Voice Transcribe's own start/stop speech detection.

    lst = Listener(on_intent)      # on_intent(Intent, transcript, t_monotonic), called on the listener's thread
    lst.start()                    # returns at once; mic + realtime session run on a background thread
    ...
    lst.stop()                     # sends endStream, waits for the last turns, closes

No push-to-talk: the mic streams to the realtime endpoint in ENDPOINTING mode, and each speechComplete event
(the server's end-of-turn, with the final text) becomes one parse() -> on_intent call. t_monotonic is the
end of speech on time.monotonic()'s clock: the capture time of the last voiced mic frame in that turn, so
callers can measure "end of speech -> intent" latency and drop stale intents.

Protocol (dev.meta.ai/docs/speech-to-text, api-reference/voice/realtime and /schemas, checked 2026-10-29):
  wss://api.meta.ai/v1/asr/realtime?sessionId=...
  first text frame: {"authorization": {"accessToken": "Bearer <key>"}, "audioEncoding": "PCM_24KHZ"|"PCM_16KHZ",
                     "model", "mode": "ENDPOINTING", "partialMode", "emitAudioProgress", ["keywords"]}
  ack: {"sessionId"} (no "type"); then binary frames of s16le mono PCM, paced in real time
  events: {"type": "speechStart"|"transcript"|"speechEnd"|"speechComplete"|"speaker"|"audioProgress"|"error", ...}
  end: {"type": "endStream"}, then read until the server closes with 1000
  close codes: 1000 normal, 1008 policy/invalid (don't retry), 1011 internal (retry), 1013 rate limited (back off)
  sessions last at most 60 min; a silent source must still send PCM silence.

Budget: one realtime session = one paid call in the daily ledger every client shares (assemvio/budget.py),
capped by ASSEMVIO_VOICE_MAX (else MAX_API_CALLS) read through config_env by voice.config.load_config().
spend() runs before connecting; at 0 no socket is ever opened. A connection that never got an answer, and a
rate-limit rejection (1013 / HTTP 429), are refunded, like the file client's 429s. Sessions roll over before
the 60-minute cap, and each new session spends a call. Note that pricing is per hour of audio, not per call:
an always-on session costs $0.18/hour even when the room is quiet.

Open time (ASSEMVIO_VOICE_MAX_MIN, default 10): the socket's open time is added to a second ledger beside the
call ledger (budget.DailySeconds, {date: seconds}, same lock + atomic replace), flushed every 5 s and at close.
When today's total reaches the cap the session ends and the Listener stops with status "minutes". After
IDLE_CLOSE_S (60 s) with no voiced frame the session ends and the Listener goes "dormant": the mic keeps
running, nothing is sent, and a local level gate (WAKE_FRAMES voiced frames in a row) reopens a session.
The last PRE_ROLL_S of audio is sent first, so the words that woke it are transcribed too. Each reopen is a
new session, so it also spends a call from ASSEMVIO_VOICE_MAX.

Mute: while speak() talks (mic_state.mic_muted(), the same flag push-to-talk uses), each mic frame is replaced
by zeros before it is sent. The stream stays real-time, as the docs require, and the reply never reaches the
server, so it can't come back as a transcript.
"""
from __future__ import annotations

import collections
import json
import logging
import queue
import threading
import time
import uuid
from typing import Callable

import numpy as np

from ..budget import BudgetExceeded, DailyBudget, DailySeconds
from . import intents, mic_state
from .config import VoiceConfig, load_config

log = logging.getLogger("assemvio.voice")

REALTIME_URL = "wss://api.meta.ai/v1/asr/realtime"
RATE = 24_000                   # PCM_24KHZ is the model's native rate; 16 kHz is resampled server-side
FALLBACK_RATE = 16_000          # if the mic won't open at 24 kHz
FRAME_S = 0.08                  # 80 ms frames, as in Meta's Python example; frame boundaries carry no meaning
FRAME_SAMPLES = int(RATE * FRAME_S)
MAX_SESSION_S = 55 * 60         # the server caps a session at 60 min; roll over with margin
RETRY_DELAYS = (1.0, 2.0, 4.0)  # backoff between failed sessions: at most 3 retries in a row
SHORT_SESSION_S = 5.0           # a session the server ends sooner than this counts as a failure (no hot loop)
QUEUE_S = 5.0                   # the docs forbid sending more than 5 s ahead; drop older audio past that
ENCODINGS = {24_000: "PCM_24KHZ", 16_000: "PCM_16KHZ"}
IDLE_CLOSE_S = 60.0             # builder's call (Oct 29): close the socket after 60 s with no voiced frame
WAKE_FRAMES = 2                 # proposal: 2 voiced 80 ms frames in a row (160 ms) reopen; a single click doesn't
PRE_ROLL_S = 1.5                # audio kept while dormant, sent first on reopen (docs allow up to 5 s ahead)
MINUTES_FLUSH_S = 5.0           # open time reaches the ledger at least this often, so other processes see it

# websockets logs every frame at DEBUG, the handshake (with the key) included. Its own logger, held at
# WARNING, keeps those lines out even when the app logs at DEBUG.
_ws_log = logging.getLogger("assemvio.voice.ws")
_ws_log.setLevel(logging.WARNING)


class SessionError(Exception):
    """The realtime endpoint refused or ended a session. close_code / http_status say why, when known."""

    def __init__(self, message, close_code=None, http_status=None):
        super().__init__(message)
        self.close_code, self.http_status = close_code, http_status


class WsSession:
    """One realtime session over websockets' sync client. send_audio() and events() may run on different
    threads (websockets supports one sender and one receiver at a time)."""

    def __init__(self, ws, session_id):
        self._ws, self.session_id = ws, session_id

    @classmethod
    def open(cls, url, handshake, open_timeout=30.0, proxy=True):
        """Connect, send the handshake, wait for the ack. proxy=True honours HTTPS_PROXY (websockets >= 15)."""
        from websockets.exceptions import ConnectionClosed, InvalidStatus
        from websockets.sync.client import connect

        sid = f"assemvio-{uuid.uuid4()}"
        try:
            ws = connect(f"{url}?sessionId={sid}", open_timeout=open_timeout, proxy=proxy, logger=_ws_log)
        except InvalidStatus as exc:   # the HTTP upgrade was refused (401 bad key, 429 rate limit, ...)
            status = exc.response.status_code
            raise SessionError(f"realtime upgrade refused: HTTP {status}", http_status=status) from None
        try:
            ws.send(json.dumps(handshake))
            reply = ws.recv(timeout=15)
            ack = json.loads(reply) if isinstance(reply, str) else {}
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd else None
            raise SessionError(f"realtime handshake closed ({code})", close_code=code) from None
        except (TimeoutError, ValueError) as exc:
            ws.close()
            raise SessionError(f"realtime handshake: no valid ack ({type(exc).__name__})") from None
        # The ack is the only frame with no "type" (schemas page). An error event carries "sessionId" too
        # (empty before one is assigned), so "sessionId" alone doesn't mean the session was accepted.
        if not isinstance(ack, dict) or "type" in ack or not ack.get("sessionId"):
            message = ack.get("message", "no sessionId in ack") if isinstance(ack, dict) else "bad ack"
            ws.close()
            raise SessionError(f"realtime handshake rejected: {message}", close_code=ws.close_code)
        return cls(ws, ack["sessionId"])

    def send_audio(self, pcm: bytes):
        self._ws.send(pcm)                       # bytes -> one binary frame

    def end(self):
        self._ws.send(json.dumps({"type": "endStream"}))

    def events(self):
        """Server events (dicts) until the socket closes. Binary frames and non-JSON text are skipped."""
        from websockets.exceptions import ConnectionClosed
        while True:
            try:
                msg = self._ws.recv()
            except ConnectionClosed:
                return
            if isinstance(msg, bytes):
                continue
            try:
                event = json.loads(msg)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event

    @property
    def close_code(self):
        return self._ws.close_code

    def close(self):
        self._ws.close()


def sounddevice_mic(rate, frame_samples, on_frame):
    """The real mic: s16le mono frames of frame_samples, on_frame(pcm_bytes, t_monotonic) from PortAudio's
    thread. Opening the stream here (not in __enter__) makes a refused sample rate raise at once."""
    import sounddevice as sd   # lazy: tests and machines without PortAudio never load it

    def callback(indata, frames, time_info, status):
        on_frame(bytes(indata), time.monotonic())

    return sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=frame_samples,
                             callback=callback)


def frame_dbfs(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) == 0:
        return -200.0
    return float(20 * np.log10(max(np.sqrt(np.mean(x * x)), 1e-10)))


class Timeline:
    """Which mic frame sits where in the session's audio, so the server's audioProcessedMs marks map back to
    capture times. Kept to the last couple of minutes."""

    def __init__(self, rate, keep_s=120.0):
        self.rate = rate
        self._frames = collections.deque(maxlen=max(int(keep_s / FRAME_S), 1))   # (start_ms, end_ms, t, voiced)
        self._samples = 0
        self._lock = threading.Lock()

    def add(self, n_samples, t, voiced):
        with self._lock:
            start = self._samples * 1000.0 / self.rate
            self._samples += n_samples
            self._frames.append((start, self._samples * 1000.0 / self.rate, t, voiced))

    def end_of_speech(self, start_ms, end_ms):
        """Capture time of the last voiced frame between the turn's speechStart and speechEnd marks.
        The docs say audioProcessedMs "is not a precise acoustic boundary", so the frame levels decide;
        with no voiced frame (a speaker under the threshold), the frame at end_ms. None if nothing was sent."""
        with self._lock:
            frames = list(self._frames)
        fallback = None
        for f_start, f_end, t, voiced in reversed(frames):
            if f_start >= end_ms:
                continue
            if fallback is None:
                fallback = t
            if f_end <= start_ms:
                break
            if voiced:
                return t
        if fallback is None and frames:
            fallback = frames[0][2]
        return fallback


class Listener:
    """See the module docstring. status: idle (not started), running, dormant (socket closed, waiting for
    speech), stopped, budget, minutes, no_key, mic_error, failed.
    clock drives session timing only (idle close, minute cap, rollover); tests pass a fake one. Latency
    and end-of-speech times stay on time.monotonic(), the mic's clock."""

    def __init__(self, on_intent: Callable, *, config: VoiceConfig | None = None, connect=None, open_mic=None,
                 budget: DailyBudget | None = None, minutes: DailySeconds | None = None, parse=intents.parse,
                 retry_delays=RETRY_DELAYS, max_session_s=MAX_SESSION_S, idle_close_s=IDLE_CLOSE_S,
                 clock=time.monotonic, private_none=False):
        self.on_intent, self.parse = on_intent, parse
        self.private_none = private_none   # strict voice: a NONE transcript is never printed, only its word count
        self.config = config or load_config()
        self.budget = budget or DailyBudget(self.config.max_api_calls, self.config.ledger)
        # Beside the call ledger (cache/sam/ in production, a temp dir in tests).
        self.minutes = minutes or DailySeconds(self.config.max_open_minutes * 60,
                                               self.config.ledger.parent / "voice_seconds.json")
        self.clock, self.idle_close_s = clock, idle_close_s
        self.connect = connect or (lambda handshake: WsSession.open(REALTIME_URL, handshake))
        self.open_mic = open_mic or sounddevice_mic
        self.retry_delays, self.max_session_s = tuple(retry_delays), max_session_s
        self.status, self.sessions = "idle", 0
        self._stop = threading.Event()
        self._thread = None
        self._session = None
        self._frames = queue.Queue(maxsize=max(int(QUEUE_S / FRAME_S), 1))
        self.rate = RATE

    # ---- public ---------------------------------------------------------------

    def start(self):
        if self.running:
            return self
        self._stop.clear()
        self.status = "running"
        self._thread = threading.Thread(target=self._run, name="assemvio-listener", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=3.0):
        """End the session cleanly (endStream, read the last events), then the mic. Safe to call twice."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive() and self._session is not None:
                try:
                    self._session.close()   # the server never closed after endStream: cut it
                except Exception:
                    pass
                self._thread.join(timeout)
        if self.status in ("running", "dormant"):
            self.status = "stopped"

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---- mic --------------------------------------------------------------------

    def _on_frame(self, pcm, t):
        """PortAudio's thread: mute, measure, queue. Never blocks the audio callback."""
        if mic_state.mic_muted():
            pcm = bytes(len(pcm))   # speak() is talking: the server hears silence, not the reply
        voiced = frame_dbfs(pcm) > self.config.silence_dbfs
        try:
            self._frames.put_nowait((pcm, t, voiced))
        except queue.Full:            # the network fell 5 s behind: drop the oldest second
            for _ in range(int(1.0 / FRAME_S)):
                try:
                    self._frames.get_nowait()
                except queue.Empty:
                    break
            self._frames.put_nowait((pcm, t, voiced))

    def _open_mic(self):
        last = None
        for rate in (RATE, FALLBACK_RATE):
            try:
                mic = self.open_mic(rate, int(rate * FRAME_S), self._on_frame)
                mic.__enter__()
                self.rate = rate
                if rate != RATE:
                    log.warning("listener: mic refused %d Hz; using %d Hz", RATE, rate)
                return mic
            except Exception as exc:   # PortAudioError, OSError, missing package...
                last = exc
        raise last

    # ---- sessions ---------------------------------------------------------------

    def _handshake(self):
        hs = {
            "authorization": {"accessToken": f"Bearer {self.config.api_key}"},
            "audioEncoding": ENCODINGS[self.rate],
            "model": self.config.model,
            "mode": "ENDPOINTING",            # the server finds the start and end of each turn
            "partialMode": "CUMULATIVE",
            "emitAudioProgress": False,       # we don't use progress events; fewer frames to read
        }
        if self.config.keywords:
            hs["keywords"] = list(self.config.keywords)
        return hs

    def _run(self):
        try:
            mic = self._open_mic()
        except Exception as exc:
            log.error("listener: mic failed (%s): %s", type(exc).__name__, exc)
            self.status = "mic_error"
            return
        try:
            self._sessions_loop()
        finally:
            try:
                mic.__exit__(None, None, None)
            except Exception:
                pass

    def _sessions_loop(self):
        failures, preroll = 0, None
        while not self._stop.is_set():
            if not self.config.api_key:
                log.error("listener: META_API_KEY missing from .env; not connecting")
                self.status = "no_key"
                return
            if self.minutes.remaining <= 0:
                log.error("listener: ASSEMVIO_VOICE_MAX_MIN=%g reached today (%.0f s open); not connecting",
                          self.config.max_open_minutes, self.minutes.used)
                self.status = "minutes"
                return
            try:
                self.budget.spend("voice realtime session")
            except BudgetExceeded as exc:
                log.error("listener: %s; not connecting", exc)
                self.status = "budget"
                return
            self.sessions += 1
            outcome = self._one_session(preroll)
            preroll = None
            if outcome == "stopped":
                return
            if outcome == "minutes":
                log.error("listener: ASSEMVIO_VOICE_MAX_MIN=%g reached today; session closed",
                          self.config.max_open_minutes)
                self.status = "minutes"
                return
            if outcome == "idle":
                failures = 0
                preroll = self._wait_for_speech()
                if preroll is None:             # stopped while dormant
                    return
                continue
            if outcome == "rollover":
                failures = 0
                continue
            if outcome == "fatal":
                self.status = "failed"
                return
            if outcome == "ok":
                failures = 0
                continue
            failures += 1                       # "retry"
            if failures > len(self.retry_delays):
                log.error("listener: %d failed sessions in a row; giving up", failures)
                self.status = "failed"
                return
            delay = self.retry_delays[failures - 1]
            log.warning("listener: retry %d/%d in %.0f s", failures, len(self.retry_delays), delay)
            if self._stop.wait(delay):
                return

    def _wait_for_speech(self):
        """Dormant: no socket, no network. Keep the last PRE_ROLL_S of mic frames; return them once
        WAKE_FRAMES voiced frames arrive in a row (muted frames are zeros, so speak() never wakes it).
        None if stopped meanwhile."""
        self.status = "dormant"
        log.info("listener: %.0f s without speech; socket closed, waiting for speech", self.idle_close_s)
        ring = collections.deque(maxlen=max(int(PRE_ROLL_S / FRAME_S), 1))
        run = 0
        while not self._stop.is_set():
            try:
                item = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            ring.append(item)
            run = run + 1 if item[2] else 0
            if run >= WAKE_FRAMES:
                self.status = "running"
                log.info("listener: speech heard; reopening")
                return list(ring)
        return None

    def _drain(self):
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return

    def _one_session(self, preroll=None):
        """Run one session. Returns stopped / rollover / idle / minutes / ok / retry / fatal.
        Its open time, connect included, goes to the minutes ledger, whatever the outcome."""
        if preroll is None:
            self._drain()   # audio from before we started connecting is stale; audio during connect is kept
        acct = {"t": self.clock()}
        acct_lock = threading.Lock()

        def account():      # add open time since the last flush to today's ledger
            with acct_lock:
                now = self.clock()
                self.minutes.add(now - acct["t"])
                acct["t"] = now

        used_at_open = self.minutes.used
        try:
            return self._run_session(preroll or [], used_at_open, acct["t"], account)
        finally:
            account()

    def _run_session(self, preroll, used_at_open, t_open, account):
        try:
            session = self.connect(self._handshake())
        except SessionError as exc:
            log.error("listener: %s", exc)
            if exc.close_code == 1013 or exc.http_status == 429:
                self.budget.refund()            # rate-limited: rejected before any audio (cf. 429)
                return "retry"
            if exc.close_code == 1008 or exc.http_status in (400, 401, 403, 404):
                return "fatal"                  # bad key/config: the same request will fail again
            return "retry"
        except Exception as exc:                # no connection at all: nothing reached the server
            log.error("listener: connect failed (%s): %s", type(exc).__name__, exc)
            self.budget.refund()
            return "retry"

        self._session = session
        started = time.monotonic()
        timeline = Timeline(self.rate)
        flags = {"reason": None}
        done = threading.Event()            # set when the receiver is finished: the sender must stop too
        log.info("listener: session %d open (%s Hz, ledger %d/%d calls, %.0f/%.0f s open today)",
                 self.sessions, self.rate, self.budget.used, self.budget.max_calls, used_at_open,
                 self.minutes.max_seconds)
        sender = threading.Thread(target=self._send_loop,
                                  args=(session, timeline, t_open, used_at_open, flags, done, preroll, account),
                                  name="assemvio-listener-send", daemon=True)
        sender.start()
        try:
            self._receive(session, timeline)
        except Exception as exc:
            log.error("listener: receive failed (%s): %s", type(exc).__name__, exc)
        finally:
            done.set()
            sender.join(2)
            try:
                session.close()
            except Exception:
                pass
            self._session = None

        code = session.close_code
        if self._stop.is_set():
            return "stopped"
        if flags["reason"] == "rollover":
            log.info("listener: session reached %.0f min; reconnecting", self.max_session_s / 60)
            return "rollover"
        if flags["reason"] in ("idle", "minutes"):
            return flags["reason"]
        lasted = time.monotonic() - started
        log.warning("listener: server closed the session (code %s) after %.1f s", code, lasted)
        if code == 1013:
            return "retry"
        if code == 1008:
            return "fatal"
        if code == 1000 and lasted >= SHORT_SESSION_S:
            return "ok"
        return "retry"

    def _send_loop(self, session, timeline, t_open, used_at_open, flags, done, preroll, account):
        """Mic frames out at the mic's own (real-time) pace, the pre-roll first. Ends the stream (endStream,
        nothing after it) on stop, rollover, the daily minute cap, or IDLE_CLOSE_S without a voiced frame."""
        state = {"voiced": t_open, "flush": t_open}   # the idle timer starts when the socket opens

        def send(item):
            pcm, t, voiced = item
            session.send_audio(pcm)
            timeline.add(len(pcm) // 2, t, voiced)
            if voiced:
                state["voiced"] = self.clock()

        try:
            for item in preroll:
                send(item)
            while not done.is_set():
                now = self.clock()
                if self._stop.is_set():
                    reason = "stopped"
                elif now - t_open > self.max_session_s:
                    reason = "rollover"
                elif used_at_open + (now - t_open) >= self.minutes.max_seconds:
                    reason = "minutes"
                elif now - state["voiced"] > self.idle_close_s:
                    reason = "idle"
                else:
                    reason = None
                if reason is not None:
                    flags["reason"] = reason
                    if reason in ("stopped", "rollover"):
                        while True:             # drain what the mic already captured, then end
                            try:
                                send(self._frames.get_nowait())
                            except queue.Empty:
                                break
                    session.end()
                    return
                if now - state["flush"] >= MINUTES_FLUSH_S:
                    account()
                    state["flush"] = now
                try:
                    item = self._frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                send(item)
        except Exception as exc:                # the socket closed under us; the receiver sees why
            log.debug("listener: send stopped (%s)", type(exc).__name__)

    def _receive(self, session, timeline):
        turns = {}    # turnId -> {"start": ms, "end": ms}; turns can overlap, so key on turnId (docs)
        for event in session.events():
            kind = event.get("type")
            if kind == "speechStart":
                turns[event.get("turnId")] = {"start": event.get("audioProcessedMs", 0)}
            elif kind == "speechEnd":
                turns.setdefault(event.get("turnId"), {"start": 0})["end"] = event.get("audioProcessedMs")
            elif kind == "speechComplete":
                turn = turns.pop(event.get("turnId"), {"start": 0})
                self._deliver(event, turn, timeline)
            elif kind == "error":
                log.error("listener: server error: %s (%s)", event.get("message"), event.get("errorCode"))
            # transcript partials, speaker, audioProgress and unknown types are ignored (docs: ignore unknown)

    def _deliver(self, event, turn, timeline):
        text = (event.get("transcript") or "").strip()
        if not text:
            return
        end_ms = turn.get("end") if turn.get("end") is not None else event.get("audioProcessedMs", 0)
        t = timeline.end_of_speech(turn.get("start", 0), end_ms)
        if t is None:
            t = time.monotonic()
        intent = self.parse(text)
        shown = f"ignored ({len(text.split())} words)" if self.private_none and intent.kind is intents.Kind.NONE             else f"{intent.kind.value} {text!r}"
        log.info("listener: %s %.0f ms after end of speech", shown, (time.monotonic() - t) * 1000)
        try:
            self.on_intent(intent, text, t)
        except Exception:
            log.exception("listener: on_intent raised; still listening")
