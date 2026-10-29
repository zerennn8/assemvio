"""Voice module, offline: a fake HTTP post, fake keys/recorder/speaker, and WAV fixtures built on the fly."""
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

from knowforge.voice import Transcript, Utterance
from knowforge.voice.budget import MAX_API_CALLS, ApiBudget, BudgetExceeded
from knowforge.voice.io import MIN_PRESS_S, Voice
from knowforge.voice.muse import MuseTranscriber, VoiceError
from knowforge.voice.wav import check_wav, pcm_to_wav


def make_wav(seconds=1.0, rate=24000, channels=1, width=2, fill=b"\x10\x00"):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(width), w.setframerate(rate)
        w.writeframes((fill[:width].ljust(width, b"\x00")) * int(rate * seconds) * channels)
    return buf.getvalue()


NARRATION = {"sessionId": "s", "transcript": "Red wire into terminal one. Next.", "audioDurationMs": 8240,
             "turns": [{"turnId": 1, "startMs": 1520, "endMs": 4640, "transcript": "Red wire into terminal one.", "speaker": "A"},
                       {"turnId": 2, "startMs": 5900, "endMs": 8240, "transcript": "Next.", "speaker": "A"}]}


class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text = status, body if body is not None else {}, text

    def json(self):
        return self._body


class FakePost:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, headers=None, files=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "files": files, "timeout": timeout})
        return self.responses[min(len(self.calls), len(self.responses)) - 1]


def transcriber(post, max_calls=5, key="SECRET-KEY-123", cache_dir=None, budget=None):
    d = cache_dir or Path(tempfile.mkdtemp())
    return MuseTranscriber(api_key=key, post=post, cache_dir=d, budget=budget or ApiBudget(max_calls))


class WavTest(unittest.TestCase):
    def test_accepts_mono_16bit_at_16_and_24_khz(self):
        self.assertAlmostEqual(check_wav(make_wav(2.0, 24000)), 2.0)
        self.assertAlmostEqual(check_wav(make_wav(1.0, 16000)), 1.0)

    def test_rejects_what_the_docs_reject_before_any_call_is_spent(self):
        for bad, why in ((make_wav(1, 24000, channels=2), "mono"), (make_wav(1, 24000, width=1), "16-bit"),
                         (make_wav(1, 44100), "16 kHz"), (b"not a wav", "WAV")):
            with self.assertRaisesRegex(VoiceError, why):
                check_wav(bad)

    def test_over_ten_minutes_is_rejected(self):
        with self.assertRaisesRegex(VoiceError, "10 min"):
            check_wav(make_wav(601, 16000, fill=b"\x00\x00"))

    def test_pcm_to_wav_round_trips(self):
        pcm = b"\x01\x00" * 2400
        wav = pcm_to_wav(pcm, 24000)
        with wave.open(io.BytesIO(wav)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 24000))
            self.assertEqual(w.readframes(w.getnframes()), pcm)


class TranscribeFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "narration.wav"
        self.path.write_bytes(make_wav(3.0))

    def test_default_budget_is_zero_calls(self):
        self.assertEqual(MAX_API_CALLS, 0)
        post = FakePost(FakeResponse(200, NARRATION))
        t = MuseTranscriber(api_key="k", post=post, cache_dir=Path(self.tmp.name) / "c")   # no budget given
        with self.assertRaises(BudgetExceeded):
            t.transcribe_file(self.path)
        self.assertEqual(post.calls, [])

    def test_request_follows_the_documented_shape(self):
        post = FakePost(FakeResponse(200, NARRATION))
        transcriber(post).transcribe_file(self.path)
        c = post.calls[0]
        self.assertEqual(c["url"], "https://api.meta.ai/v1/asr/transcribe")
        self.assertEqual(c["headers"]["Authorization"], "Bearer SECRET-KEY-123")
        self.assertEqual(c["headers"]["Accept"], "application/json")
        req = json.loads(c["files"]["request"][1])
        self.assertEqual(req, {"mode": "DIARIZATION", "model": "muse-voice-transcribe-1.0", "audioEncoding": "WAV"})
        self.assertEqual(c["files"]["request"][2], "application/json")
        self.assertEqual(c["files"]["audio"][1], self.path.read_bytes())
        self.assertTrue(c["timeout"])

    def test_turns_become_timestamped_segments_in_seconds(self):
        tr = transcriber(FakePost(FakeResponse(200, NARRATION))).transcribe_file(self.path)
        self.assertIsInstance(tr, Transcript)
        self.assertEqual(tr.text, "Red wire into terminal one. Next.")
        self.assertAlmostEqual(tr.duration_s, 8.24)
        self.assertEqual([(s.text, s.t_start, s.t_end) for s in tr.segments],
                         [("Red wire into terminal one.", 1.52, 4.64), ("Next.", 5.9, 8.24)])

    def test_calls_are_counted_and_stop_at_the_budget(self):
        post, b = FakePost(FakeResponse(200, NARRATION)), ApiBudget(2)
        t = transcriber(post, budget=b)
        for i in range(2):
            p = Path(self.tmp.name) / f"n{i}.wav"
            p.write_bytes(make_wav(1.0 + i))
            t.transcribe_file(p)
        self.assertEqual(b.used, 2)
        p = Path(self.tmp.name) / "n3.wav"
        p.write_bytes(make_wav(4.0))
        with self.assertRaises(BudgetExceeded):
            t.transcribe_file(p)
        self.assertEqual(len(post.calls), 2)

    def test_same_audio_is_served_from_the_cache_without_a_call(self):
        post, b = FakePost(FakeResponse(200, NARRATION)), ApiBudget(5)
        t = transcriber(post, budget=b)
        first = t.transcribe_file(self.path)
        copy = Path(self.tmp.name) / "copy_of_narration.wav"      # different name, same bytes
        copy.write_bytes(self.path.read_bytes())
        again = t.transcribe_file(copy)
        self.assertEqual((len(post.calls), b.used), (1, 1))
        self.assertEqual(again, first)

    def test_cache_survives_a_new_process(self):
        cache = Path(self.tmp.name) / "cache"
        transcriber(FakePost(FakeResponse(200, NARRATION)), cache_dir=cache).transcribe_file(self.path)
        post2 = FakePost()
        got = transcriber(post2, max_calls=0, cache_dir=cache).transcribe_file(self.path)   # zero budget, still works
        self.assertEqual(got.text, NARRATION["transcript"])
        self.assertEqual(post2.calls, [])

    def test_different_audio_is_a_cache_miss(self):
        post = FakePost(FakeResponse(200, NARRATION))
        t = transcriber(post)
        t.transcribe_file(self.path)
        other = Path(self.tmp.name) / "other.wav"
        other.write_bytes(make_wav(3.0, fill=b"\x20\x00"))
        t.transcribe_file(other)
        self.assertEqual(len(post.calls), 2)

    def test_http_errors_raise_count_the_call_and_cache_nothing(self):
        post, b = FakePost(FakeResponse(429, text="slow down")), ApiBudget(5)
        t = transcriber(post, budget=b)
        with self.assertRaisesRegex(VoiceError, "429"):
            t.transcribe_file(self.path)
        self.assertEqual(b.used, 1)                  # a rejected request may still be billed: count it
        post.responses = [FakeResponse(200, NARRATION)]
        t.transcribe_file(self.path)                 # not cached, so this one goes out
        self.assertEqual(len(post.calls), 2)

    def test_the_key_is_never_in_an_error_or_repr(self):
        t = transcriber(FakePost(FakeResponse(401, text="bad token SECRET-KEY-123")))
        with self.assertRaises(VoiceError) as cm:
            t.transcribe_file(self.path)
        self.assertNotIn("SECRET-KEY-123", str(cm.exception))
        self.assertNotIn("SECRET-KEY-123", repr(t))

    def test_missing_key_names_the_env_var_and_makes_no_call(self):
        post = FakePost(FakeResponse(200, NARRATION))
        t = MuseTranscriber(api_key=None, post=post, cache_dir=Path(self.tmp.name) / "c", budget=ApiBudget(5),
                            env={})
        with self.assertRaisesRegex(VoiceError, "META_API_KEY"):
            t.transcribe_file(self.path)
        self.assertEqual(post.calls, [])

    def test_invalid_audio_costs_nothing(self):
        b = ApiBudget(5)
        bad = Path(self.tmp.name) / "stereo.wav"
        bad.write_bytes(make_wav(1, 24000, channels=2))
        with self.assertRaises(VoiceError):
            transcriber(FakePost(), budget=b).transcribe_file(bad)
        self.assertEqual(b.used, 0)


class FakeKeys:
    def __init__(self, downs):
        self.downs = list(downs)

    def is_down(self):
        return self.downs.pop(0) if self.downs else False


class FakeRecorder:
    sample_rate = 24000

    def __init__(self, chunks, hook=None):
        self.chunks, self.hook, self.started, self.stopped, self.n = list(chunks), hook, False, False, 0

    def start(self):
        self.started = True

    def read_chunk(self):
        self.n += 1
        if self.hook:
            self.hook(self.n)
        return self.chunks.pop(0) if self.chunks else b""

    def stop(self):
        self.stopped = True


class FakeSpeaker:
    def __init__(self, voice=None):
        self.said, self.voice, self.muted_while_saying = [], voice, None

    def say(self, text):
        self.said.append(text)
        self.muted_while_saying = self.voice.muted if self.voice else None


class StubTranscriber:
    def __init__(self, text="red wire"):
        self.text, self.calls = text, []

    def transcribe_audio(self, wav, mode):
        self.calls.append((wav, mode))
        return Transcript(text=self.text, segments=[], duration_s=0.0)


def chunk(n=2400, v=1):
    return v.to_bytes(2, "little", signed=True) * n      # 0.1 s at 24 kHz


class VoiceTest(unittest.TestCase):
    def make(self, downs, chunks, hook=None, speaker=None, tr=None):
        ticks = iter(range(100, 200))
        self.rec, self.tr = FakeRecorder(chunks, hook), tr or StubTranscriber()
        self.v = Voice(self.tr, self.rec, FakeKeys(downs), speaker or FakeSpeaker(), clock=lambda: float(next(ticks)),
                       sleep=lambda s: None)
        return self.v

    def test_listen_records_while_the_key_is_held_and_returns_an_utterance(self):
        v = self.make([False, True, True, True, False], [chunk(v=1), chunk(v=2), chunk(v=3)])
        u = v.listen()
        self.assertEqual(u, Utterance(text="red wire", t_start=u.t_start, t_end=u.t_end, confidence=None))
        self.assertGreater(u.t_end, u.t_start)
        wav, mode = self.tr.calls[0]
        self.assertEqual(mode, "PUSH_TO_TALK")
        self.assertAlmostEqual(check_wav(wav), 0.3)
        self.assertTrue(self.rec.started and self.rec.stopped)

    def test_audio_captured_while_the_speaker_talks_is_dropped(self):
        def hook(n):
            if n == 2:
                self.v.gate.mute()
            if n == 3:
                self.v.gate.unmute()
        v = self.make([True, True, True, True, False], [chunk(v=1), chunk(v=2), chunk(v=3), chunk(v=4)], hook=hook)
        v.listen()
        wav = self.tr.calls[0][0]
        with wave.open(io.BytesIO(wav)) as w:
            pcm = w.readframes(w.getnframes())
        firsts = {int.from_bytes(pcm[i * 4800:i * 4800 + 2], "little") for i in range(len(pcm) // 4800)}
        self.assertEqual(firsts, {1, 3, 4})        # chunk 2 (v=2) was captured during speech: gone

    def test_speak_mutes_the_mic_for_the_whole_utterance_then_unmutes(self):
        sp = FakeSpeaker()
        v = self.make([], [], speaker=sp)
        sp.voice = v
        v.speak("Red wire into terminal one.")
        self.assertEqual(sp.said, ["Red wire into terminal one."])
        self.assertTrue(sp.muted_while_saying)
        self.assertFalse(v.muted)

    def test_speak_unmutes_even_if_the_tts_fails(self):
        class Boom:
            def say(self, text):
                raise RuntimeError("no voice installed")
        v = self.make([], [], speaker=Boom())
        with self.assertRaises(RuntimeError):
            v.speak("hi")
        self.assertFalse(v.muted)

    def test_empty_text_is_not_spoken(self):
        v = self.make([], [])
        v.speak("   ")
        self.assertEqual(v.speaker.said, [])

    def test_a_tap_too_short_to_be_speech_costs_no_call(self):
        n = max(1, int(MIN_PRESS_S * 10) - 1)                  # 0.1 s chunks, one fewer than the minimum
        v = self.make([True] * n + [False], [chunk()] * n)
        u = v.listen()
        self.assertEqual(u.text, "")
        self.assertEqual(self.tr.calls, [])


class IsolationTest(unittest.TestCase):
    def test_voice_does_not_import_perceive_or_rig_code(self):
        banned = ("perceive", "check_rig", "knowforge.board", "knowforge.observe", "knowforge.loop", "cv2")
        for p in (Path(__file__).resolve().parent.parent / "knowforge" / "voice").glob("*.py"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith(("import ", "from ")):
                    self.assertFalse(any(b in line for b in banned), f"{p.name}: {line}")


if __name__ == "__main__":
    unittest.main()
