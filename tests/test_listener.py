"""assemvio.voice.listener: always-on listening over Muse Voice Transcribe's realtime ENDPOINTING mode.

No API, no mic. FakeTranscribe stands in for the server: it treats any non-zero audio frame as speech and,
when speech stops, sends the documented turn events (speechStart, transcript, speechEnd, speechComplete).
FakeMic plays a script of speech/silence frames with known capture times. The real WebSocket session is
tested against a local websockets server on 127.0.0.1.

    python -m unittest tests.test_listener -v
"""
import json
import logging
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from assemvio.budget import DailyBudget
from assemvio.voice import listener as L
from assemvio.voice import mic_state
from assemvio.voice.config import VoiceConfig
from assemvio.voice.intents import Intent, Kind

FAKE_KEY = "test-key-not-real-0123456789"
RATE = L.RATE
FRAME = L.FRAME_SAMPLES
T0 = 100.0                       # FakeMic's capture clock starts here
SPEECH = np.full(FRAME, 3000, np.int16).tobytes()   # about -21 dBFS: voiced
SILENCE = bytes(FRAME * 2)


def frame_time(i):
    """Capture time FakeMic gives frame i (the end of the frame)."""
    return round(T0 + (i + 1) * FRAME / RATE, 6)


class FakeMic:
    """open_mic(rate, frame_samples, on_frame): plays `script` once go is set, then keeps sending silence.
    hooks[i]() runs just before frame i (e.g. to start or stop speaking)."""

    def __init__(self, script, go=None, hooks=None):
        self.script, self.go, self.hooks = list(script), go, hooks or {}
        self.rates = []

    def __call__(self, rate, frame_samples, on_frame):
        self.rates.append(rate)
        self.on_frame = on_frame
        return self

    def __enter__(self):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        if self.go is not None:
            self.go.wait(5)
        i = 0
        for i, kind in enumerate(self.script):
            if self._stop.is_set():
                return
            if i in self.hooks:
                self.hooks[i]()
            self.on_frame(SPEECH if kind == "s" else SILENCE, frame_time(i))
            time.sleep(0.002)
        while not self._stop.wait(0.005):   # a live mic never goes quiet: it sends silence
            i += 1
            self.on_frame(SILENCE, frame_time(i))

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(2)


class FakeSession:
    def __init__(self, owner, rate):
        self.owner, self.rate = owner, rate
        self.audio, self.events_q = [], queue.Queue()
        self.ms, self.turn, self.start_ms, self.in_speech = 0, 0, 0, False
        self.close_code, self.ended = None, False

    def send_audio(self, pcm):
        assert not self.ended, "audio sent after endStream"
        self.audio.append(pcm)
        self.ms += len(pcm) / 2 / self.rate * 1000
        speech = any(pcm)
        if speech and not self.in_speech:
            self.in_speech, self.turn, self.start_ms = True, self.turn + 1, self.ms
            self.events_q.put({"type": "speechStart", "turnId": self.turn, "audioProcessedMs": int(self.ms)})
        elif not speech and self.in_speech:
            self.in_speech = False
            text = self.owner.transcripts.pop(0) if self.owner.transcripts else ""
            for ev in ({"type": "transcript", "transcript": text[:3], "final": False, "audioProcessedMs": int(self.ms)},
                       {"type": "audioProgress", "audioProcessedMs": int(self.ms)},
                       {"type": "somethingNew", "x": 1},
                       {"type": "speechEnd", "turnId": self.turn, "audioProcessedMs": int(self.ms)},
                       {"type": "speechComplete", "turnId": self.turn, "transcript": text,
                        "audioProcessedMs": int(self.ms) + 40}):
                self.events_q.put(ev)

    def end(self):
        self.ended = True
        self.events_q.put(None)

    def events(self):
        while True:
            ev = self.events_q.get(timeout=10)
            if ev is None:
                self.close_code = self.owner.close_code
                return
            yield ev

    def close(self):
        self.events_q.put(None)


class FakeTranscribe:
    """connect(handshake) -> FakeSession. fail: an exception raised on every connect instead."""

    def __init__(self, transcripts=(), close_code=1000, fail=None):
        self.transcripts, self.close_code, self.fail = list(transcripts), close_code, fail
        self.handshakes, self.sessions = [], []
        self.connected = threading.Event()

    def __call__(self, handshake):
        self.handshakes.append(handshake)
        if self.fail is not None:
            raise self.fail
        s = FakeSession(self, RATE if handshake["audioEncoding"] == "PCM_24KHZ" else 16_000)
        self.sessions.append(s)
        self.connected.set()
        return s

    def audio(self):
        return b"".join(b"".join(s.audio) for s in self.sessions)


class ListenerTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.got, self.got_event = [], threading.Event()
        mic_state._speaking.clear()
        mic_state._last_speech_end = 0.0

    def on_intent(self, intent, transcript, t):
        self.got.append((intent, transcript, t))
        self.got_event.set()

    def make(self, transcribe, mic, max_calls=5, key=FAKE_KEY, **kw):
        config = VoiceConfig(api_key=key, max_api_calls=max_calls, ledger=self.tmp / "calls.json")
        self.budget = DailyBudget(max_calls, self.tmp / "calls.json")
        lst = L.Listener(self.on_intent, config=config, connect=transcribe, open_mic=mic,
                         budget=self.budget, retry_delays=(0, 0, 0), **kw)
        self.addCleanup(lst.stop)
        return lst

    def wait_for(self, n, timeout=5):
        deadline = time.monotonic() + timeout
        while len(self.got) < n and time.monotonic() < deadline:
            time.sleep(0.01)
        return len(self.got) >= n

    def wait_done(self, lst, timeout=5):
        lst.join(timeout)
        self.assertFalse(lst.running, "listener thread should have ended")


class TestUtteranceToIntent(ListenerTestCase):
    def _run_script(self, transcripts, script, **kw):
        fake = FakeTranscribe(transcripts)
        lst = self.make(fake, FakeMic(script, go=fake.connected), **kw)
        lst.start()
        return fake, lst

    def test_check(self):
        fake, lst = self._run_script(["Check it."], "...sssss...")
        self.assertTrue(self.wait_for(1))
        intent, transcript, t = self.got[0]
        self.assertEqual(intent, Intent(Kind.CHECK))
        self.assertEqual(transcript, "Check it.")
        self.assertEqual(t, frame_time(7))   # last voiced frame: the end of speech, on the mic's clock

    def test_several_utterances_in_one_session(self):
        fake, lst = self._run_script(["What's next?", "learn red wire into T1", "deck"],
                                     "..sss..ssss...ss...")
        self.assertTrue(self.wait_for(3))
        self.assertEqual([g[0] for g in self.got], [Intent(Kind.QUESTION, "What's next?"),
                                                    Intent(Kind.LEARN, "red wire into T1"),
                                                    Intent(Kind.NONE)])
        self.assertEqual([g[2] for g in self.got], [frame_time(4), frame_time(10), frame_time(15)])
        self.assertEqual(len(fake.handshakes), 1)

    def test_empty_transcript_calls_nothing(self):
        fake, lst = self._run_script(["", "repeat"], "..ss..ss..")
        self.assertTrue(self.wait_for(1))
        time.sleep(0.05)
        self.assertEqual([g[0].kind for g in self.got], [Kind.REPEAT])

    def test_handshake_is_endpointing_per_the_docs(self):
        fake, lst = self._run_script(["done"], "..ss..")
        self.assertTrue(self.wait_for(1))
        self.assertEqual(fake.handshakes[0], {
            "authorization": {"accessToken": f"Bearer {FAKE_KEY}"},
            "audioEncoding": "PCM_24KHZ",
            "model": "muse-voice-transcribe-1.0",
            "mode": "ENDPOINTING",
            "partialMode": "CUMULATIVE",
            "emitAudioProgress": False,
        })

    def test_a_crashing_callback_does_not_stop_listening(self):
        calls = []

        def bad(intent, transcript, t):
            calls.append(intent)
            raise RuntimeError("mentor bug")

        fake = FakeTranscribe(["check", "repeat"])
        config = VoiceConfig(api_key=FAKE_KEY, max_api_calls=5, ledger=self.tmp / "calls.json")
        lst = L.Listener(bad, config=config, connect=fake, open_mic=FakeMic("..ss..ss..", go=fake.connected),
                         budget=DailyBudget(5, self.tmp / "calls.json"), retry_delays=(0, 0, 0))
        self.addCleanup(lst.stop)
        lst.start()
        deadline = time.monotonic() + 5
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual([c.kind for c in calls], [Kind.CHECK, Kind.REPEAT])

    def test_stop_sends_end_stream_and_ends_the_thread(self):
        fake, lst = self._run_script([], "....")
        fake.connected.wait(5)
        lst.stop()
        self.assertFalse(lst.running)
        self.assertTrue(fake.sessions[0].ended)
        self.assertEqual(lst.status, "stopped")


class TestMute(ListenerTestCase):
    def test_muted_while_speaking_gives_no_intent(self):
        # speak() talks over frames 2-6, which carry the reply leaking into the mic: the server must get silence.
        fake = FakeTranscribe(["Next, the red wire."])
        hooks = {2: mic_state.start_speaking, 7: mic_state.stop_speaking}
        lst = self.make(fake, FakeMic("..sssss.....", go=fake.connected, hooks=hooks))
        lst.start()
        fake.connected.wait(5)
        time.sleep(0.3)
        self.assertEqual(self.got, [])
        self.assertFalse(any(fake.audio()), "muted audio must reach the server as zeros")
        self.assertGreater(len(fake.audio()), 0, "silence is still sent while muted (keeps the stream real-time)")

    def test_speech_after_the_mute_ends_is_heard(self):
        fake = FakeTranscribe(["check"])

        def unmute():
            mic_state.stop_speaking()
            time.sleep(mic_state.TAIL_GUARD_S + 0.05)   # past the tail guard

        hooks = {1: mic_state.start_speaking, 4: unmute}
        lst = self.make(fake, FakeMic(".sss.ss...", go=fake.connected, hooks=hooks))
        lst.start()
        self.assertTrue(self.wait_for(1))
        self.assertEqual(self.got[0][0], Intent(Kind.CHECK))
        self.assertEqual(self.got[0][2], frame_time(6))


class TestBudget(ListenerTestCase):
    def test_budget_zero_makes_zero_calls(self):
        fake = FakeTranscribe(["check"])
        lst = self.make(fake, FakeMic("..ss.."), max_calls=0)
        lst.start()
        self.wait_done(lst)
        self.assertEqual(fake.handshakes, [])
        self.assertEqual(lst.status, "budget")
        self.assertEqual(self.budget.used, 0)

    def test_budget_zero_never_opens_a_socket_on_the_real_transport(self):
        config = VoiceConfig(api_key=FAKE_KEY, max_api_calls=0, ledger=self.tmp / "calls.json")
        with mock.patch("websockets.sync.client.connect", side_effect=AssertionError("network!")) as ws:
            lst = L.Listener(self.on_intent, config=config, open_mic=FakeMic("..ss.."),
                             budget=DailyBudget(0, self.tmp / "calls.json"))
            lst.start()
            self.wait_done(lst)
        ws.assert_not_called()
        self.assertEqual(lst.status, "budget")

    def test_each_session_spends_one_call_from_the_shared_ledger(self):
        fake = FakeTranscribe(["check"])
        lst = self.make(fake, FakeMic("..ss..", go=fake.connected))
        lst.start()
        self.assertTrue(self.wait_for(1))
        self.assertEqual(self.budget.used, 1)
        self.assertEqual(lst.sessions, 1)
        data = json.loads((self.tmp / "calls.json").read_text())
        self.assertEqual(list(data.values()), [1])

    def test_session_rollover_spends_another_call_and_stops_at_the_cap(self):
        fake = FakeTranscribe([])
        lst = self.make(fake, FakeMic(""), max_calls=2, max_session_s=0.05)
        lst.start()
        self.wait_done(lst)
        self.assertEqual(len(fake.handshakes), 2)
        self.assertEqual(self.budget.used, 2)
        self.assertEqual(lst.status, "budget")

    def test_no_key_makes_no_calls(self):
        fake = FakeTranscribe(["check"])
        lst = self.make(fake, FakeMic(""), key=None)
        lst.start()
        self.wait_done(lst)
        self.assertEqual(fake.handshakes, [])
        self.assertEqual(lst.status, "no_key")
        self.assertEqual(self.budget.used, 0)


class TestFailures(ListenerTestCase):
    def test_rate_limited_retries_three_times_and_is_refunded(self):
        fake = FakeTranscribe(fail=L.SessionError("rate limited", close_code=1013))
        lst = self.make(fake, FakeMic(""))
        lst.start()
        self.wait_done(lst)
        self.assertEqual(len(fake.handshakes), 4)   # 1 + 3 retries, never unbounded
        self.assertEqual(lst.status, "failed")
        self.assertEqual(self.budget.used, 0)

    def test_http_429_counts_as_rate_limited(self):
        fake = FakeTranscribe(fail=L.SessionError("HTTP 429", http_status=429))
        lst = self.make(fake, FakeMic(""))
        lst.start()
        self.wait_done(lst)
        self.assertEqual(self.budget.used, 0)

    def test_no_connection_is_refunded(self):
        fake = FakeTranscribe(fail=OSError("network unreachable"))
        lst = self.make(fake, FakeMic(""))
        lst.start()
        self.wait_done(lst)
        self.assertEqual(len(fake.handshakes), 4)
        self.assertEqual(self.budget.used, 0)

    def test_policy_close_is_not_retried(self):
        fake = FakeTranscribe(fail=L.SessionError("bad config", close_code=1008))
        lst = self.make(fake, FakeMic(""))
        lst.start()
        self.wait_done(lst)
        self.assertEqual(len(fake.handshakes), 1)
        self.assertEqual(lst.status, "failed")
        self.assertEqual(self.budget.used, 1)   # it reached the server: may be billed

    def test_bad_key_is_not_retried(self):
        fake = FakeTranscribe(fail=L.SessionError("HTTP 401", http_status=401))
        lst = self.make(fake, FakeMic(""))
        lst.start()
        self.wait_done(lst)
        self.assertEqual(len(fake.handshakes), 1)

    def test_mic_failure_spends_nothing(self):
        def broken_mic(rate, frame_samples, on_frame):
            raise OSError("no input device")

        fake = FakeTranscribe([])
        lst = self.make(fake, broken_mic)
        lst.start()
        self.wait_done(lst)
        self.assertEqual(lst.status, "mic_error")
        self.assertEqual(fake.handshakes, [])
        self.assertEqual(self.budget.used, 0)

    def test_falls_back_to_16k_when_the_mic_refuses_24k(self):
        opened = []

        class Mic16(FakeMic):
            def __call__(self, rate, frame_samples, on_frame):
                if rate == 24_000:
                    raise OSError("Invalid sample rate")
                opened.append((rate, frame_samples))
                return super().__call__(rate, frame_samples, on_frame)

        fake = FakeTranscribe([])
        lst = self.make(fake, Mic16("", go=None))
        lst.start()
        fake.connected.wait(5)
        lst.stop()
        self.assertEqual(opened, [(16_000, 1280)])   # 80 ms frames at 16 kHz
        self.assertEqual(fake.handshakes[0]["audioEncoding"], "PCM_16KHZ")


class TestTimeline(unittest.TestCase):
    def test_end_of_speech_is_the_last_voiced_frame_in_the_turn(self):
        tl = L.Timeline(RATE)
        for i, voiced in enumerate([False, True, True, False, False, True, False]):
            tl.add(FRAME, frame_time(i), voiced)          # each frame is 80 ms
        # turn from 80 ms to 320 ms: frames 1-2 voiced -> frame 2's time
        self.assertEqual(tl.end_of_speech(80, 320), frame_time(2))
        # a later turn: frame 5
        self.assertEqual(tl.end_of_speech(400, 560), frame_time(5))

    def test_no_voiced_frame_falls_back_to_the_frame_at_the_end_mark(self):
        tl = L.Timeline(RATE)
        for i in range(4):
            tl.add(FRAME, frame_time(i), False)
        self.assertEqual(tl.end_of_speech(0, 240), frame_time(2))

    def test_empty_timeline_returns_none(self):
        self.assertIsNone(L.Timeline(RATE).end_of_speech(0, 100))


class TestWebSocketSession(unittest.TestCase):
    """The real transport against a local server speaking the documented protocol."""

    def serve(self, handler):
        from websockets.sync.server import serve
        quiet = logging.getLogger("tests.ws_server")   # the test server's own frame logs would echo the key
        quiet.setLevel(logging.WARNING)
        server = serve(handler, "127.0.0.1", 0, logger=quiet)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"ws://127.0.0.1:{server.socket.getsockname()[1]}/v1/asr/realtime"

    def test_handshake_audio_end_stream_events_and_close(self):
        seen = {}

        def handler(ws):
            seen["path"] = ws.request.path
            seen["handshake"] = json.loads(ws.recv())
            ws.send(json.dumps({"sessionId": "s-1"}))
            frames = []
            while True:
                msg = ws.recv()
                if isinstance(msg, str):
                    seen["end"] = json.loads(msg)
                    break
                frames.append(msg)
            seen["frames"] = frames
            ws.send(b"\x00binary frames are skipped")
            for ev in ({"type": "speechStart", "turnId": 1, "audioProcessedMs": 0},
                       {"type": "speechEnd", "turnId": 1, "audioProcessedMs": 160},
                       {"type": "speechComplete", "turnId": 1, "transcript": "check", "audioProcessedMs": 200}):
                ws.send(json.dumps(ev))
            ws.close(1000)

        url = self.serve(handler)
        hs = {"authorization": {"accessToken": "Bearer k"}, "mode": "ENDPOINTING"}
        session = L.WsSession.open(url, hs, proxy=None)
        self.assertEqual(session.session_id, "s-1")
        session.send_audio(SPEECH)
        session.send_audio(SILENCE)
        session.end()
        events = list(session.events())
        self.assertEqual([e["type"] for e in events], ["speechStart", "speechEnd", "speechComplete"])
        self.assertEqual(session.close_code, 1000)
        self.assertEqual(seen["handshake"], hs)
        self.assertEqual(seen["frames"], [SPEECH, SILENCE])
        self.assertEqual(seen["end"], {"type": "endStream"})
        self.assertTrue(seen["path"].startswith("/v1/asr/realtime?sessionId=assemvio-"))

    def test_rate_limit_close_during_handshake_is_a_session_error_1013(self):
        def handler(ws):
            ws.recv()
            ws.close(1013, "rate limited")

        url = self.serve(handler)
        with self.assertRaises(L.SessionError) as cm:
            L.WsSession.open(url, {"authorization": {"accessToken": "Bearer k"}}, proxy=None)
        self.assertEqual(cm.exception.close_code, 1013)

    def test_error_event_instead_of_ack_is_a_session_error(self):
        def handler(ws):
            ws.recv()
            ws.send(json.dumps({"type": "error", "message": "unknown model", "sessionId": ""}))
            ws.close(1008)

        url = self.serve(handler)
        with self.assertRaises(L.SessionError) as cm:
            L.WsSession.open(url, {"authorization": {"accessToken": "Bearer k"}}, proxy=None)
        self.assertIn("unknown model", str(cm.exception))

    def test_listener_end_to_end_on_the_real_transport_never_logs_the_key(self):
        def handler(ws):
            json.loads(ws.recv())
            ws.send(json.dumps({"sessionId": "s-2"}))
            speaking, turn, ms = False, 0, 0
            for msg in ws:
                if isinstance(msg, str):
                    break
                ms += len(msg) / 2 / RATE * 1000
                if any(msg) and not speaking:
                    speaking, turn = True, turn + 1
                    ws.send(json.dumps({"type": "speechStart", "turnId": turn, "audioProcessedMs": int(ms)}))
                elif not any(msg) and speaking:
                    speaking = False
                    ws.send(json.dumps({"type": "speechEnd", "turnId": turn, "audioProcessedMs": int(ms)}))
                    ws.send(json.dumps({"type": "speechComplete", "turnId": turn, "transcript": "Confirmed.",
                                        "audioProcessedMs": int(ms)}))
            ws.close(1000)

        url = self.serve(handler)
        tmp = Path(tempfile.mkdtemp())
        got = []
        config = VoiceConfig(api_key=FAKE_KEY, max_api_calls=1, ledger=tmp / "calls.json")
        connect = lambda hs: L.WsSession.open(url, hs, proxy=None)   # noqa: E731
        go = threading.Event()
        lst = L.Listener(lambda i, tr, t: got.append(i), config=config, connect=connect,
                         open_mic=FakeMic("..sss...", go=go), budget=DailyBudget(1, tmp / "calls.json"))
        with self.assertLogs(logging.getLogger(), logging.DEBUG) as logs:   # everything, at DEBUG
            lst.start()
            time.sleep(0.3)
            go.set()
            deadline = time.monotonic() + 5
            while not got and time.monotonic() < deadline:
                time.sleep(0.01)
            lst.stop()
        self.assertEqual(got, [Intent(Kind.CONFIRM)])
        self.assertNotIn(FAKE_KEY, "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
