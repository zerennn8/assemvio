"""Offline tests for assemvio.voice. No API calls, no mic, no speakers.

    python -m unittest tests.test_voice -v

Every test runs with real network access blocked; the API is replaced by
FakeSession, which plays back response shapes from Meta's docs.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import tempfile
import threading
import time as _time
import types as _types
import unittest
import wave
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import requests

from assemvio.budget import DailyBudget
from assemvio.voice import api, audio, mic_state, record, tts
from assemvio.voice.client import (
    MODE_ENDPOINTING,
    MODE_PUSH_TO_TALK,
    RETRY_DELAYS_429,
    TranscribeClient,
)
from assemvio.voice.config import VoiceConfig, load_config, parse_env_file
from assemvio.voice.schema import Transcript, Utterance

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "voice"
FAKE_KEY = "sk-test-not-a-real-key-123"

# The module logs every refusal and retry; keep that out of the suite's output (assertLogs still sees it).
logging.getLogger("assemvio.voice").addHandler(logging.NullHandler())


# ---------------------------------------------------------------- helpers

def fixture_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


class FakeResponse:
    def __init__(self, status: int = 200, body=None, text: str | None = None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    """Plays back a list of responses (or exceptions) in order; records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def post(self, url, headers=None, files=None, timeout=None):
        self.requests.append({"url": url, "headers": headers, "files": files, "timeout": timeout})
        if not self.responses:
            raise AssertionError("unexpected extra API request")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(tmp_path, *responses, max_calls=30, key=FAKE_KEY, keywords=()):
    # The ledger is per test: the real one (cache/sam/calls.json) is never touched.
    config = VoiceConfig(api_key=key, max_api_calls=max_calls, cache_dir=tmp_path / "cache",
                         keywords=tuple(keywords), ledger=tmp_path / "calls.json")
    sleeps: list[float] = []
    session = FakeSession(*responses)
    client = TranscribeClient(config, session=session, sleep=sleeps.append)
    return client, session, sleeps


def wav_bytes(name: str) -> bytes:
    samples, rate = audio.read_wav(FIXTURES / name)
    samples, rate = audio.to_api_format(samples, rate)
    return audio.encode_wav(samples, rate)


def ok(body_name="response_push_to_talk.json"):
    return FakeResponse(200, fixture_json(body_name))


class VoiceTest(unittest.TestCase):
    """A fresh temp dir per test, the network blocked, and patch() undone after each test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

        def blocked(*args, **kwargs):
            raise AssertionError("tests must not touch the network")

        self.patch(requests.Session, "send", blocked)
        self.patch(requests.adapters.HTTPAdapter, "send", blocked)
        # Each test states its own budget (its .env file, or a DailyBudget it builds): os.environ wins over a
        # .env, so a MAX_API_CALLS in the shell (0 by rule 1) would otherwise override it.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MAX_API_CALLS", None)

    def patch(self, obj, attr, value):
        patcher = mock.patch.object(obj, attr, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_client(self, client):
        self.patch(api, "_client", client)
        return client


# ---------------------------------------------------------------- config

class ConfigTests(VoiceTest):
    def setUp(self):
        # These tests read only the .env they write. Without this, the shell's caps (MAX_API_CALLS,
        # ASSEMVIO_VOICE_MAX) or a META_API_KEY that config_env.load() copied from the real .env into
        # os.environ earlier in the run win over the test file, since os.environ beats a .env.
        super().setUp()
        for name in list(os.environ):
            if name in ("MAX_API_CALLS", "META_API_KEY") or name.startswith(("ASSEMVIO_", "KNOWFORGE_")):
                del os.environ[name]           # undone by VoiceTest's patch.dict when the test ends
        # Any default .env lookup lands on an empty temp file, never the real one; the load-once cache
        # starts empty so nothing loaded earlier in the run counts as already read.
        fake_env = self.tmp / "default.env"
        fake_env.write_text("")
        from assemvio import config_env
        from assemvio.voice import config as voice_config
        self.patch(config_env, "ENV_FILE", fake_env)
        self.patch(config_env, "_loaded", set())
        self.patch(voice_config, "find_env_file", lambda: fake_env)

    def test_env_parsing_handles_comments_quotes_and_export(self):
        env = self.tmp / ".env"
        env.write_text(
            "# comment\n\nexport META_API_KEY='abc 123'\nMAX_API_CALLS=12  # inline\n"
            'VOICE_KEYWORDS="JST connector, breadboard"\n'
        )
        values = parse_env_file(env)
        self.assertEqual(values["META_API_KEY"], "abc 123")
        self.assertEqual(values["MAX_API_CALLS"], "12")
        config = load_config(env)
        self.assertEqual(config.api_key, "abc 123")
        self.assertEqual(config.max_api_calls, 12)
        self.assertEqual(config.keywords, ("JST connector", "breadboard"))

    def test_quoted_value_with_trailing_comment(self):
        # .env is read by python-dotenv (CLAUDE.md), which strips both the comment and the quotes.
        env = self.tmp / ".env"
        env.write_text('META_API_KEY="abc"  # from the console\nMAX_API_CALLS="12"  # per day\n')
        config = load_config(env)
        self.assertEqual((config.api_key, config.max_api_calls), ("abc", 12))

    def test_key_comes_from_meta_api_key(self):
        # The project's .env holds META_API_KEY (the same key perceive.py uses); MODEL_API_KEY is not read.
        env = self.tmp / ".env"
        env.write_text(f"META_API_KEY={FAKE_KEY}\nMAX_API_CALLS=5\n")
        self.assertEqual(load_config(env).api_key, FAKE_KEY)
        env.write_text(f"MODEL_API_KEY={FAKE_KEY}\nMAX_API_CALLS=5\n")
        self.assertIsNone(load_config(env).api_key)

    def test_config_repr_never_shows_key(self):
        env = self.tmp / ".env"
        env.write_text(f"META_API_KEY={FAKE_KEY}\nMAX_API_CALLS=5\n")
        config = load_config(env)
        self.assertNotIn(FAKE_KEY, repr(config))
        self.assertNotIn(FAKE_KEY, str(config))

    def test_bad_max_api_calls_means_zero(self):
        # CLAUDE.md rule 1: no stated budget means zero calls, so an unreadable budget is no budget.
        env = self.tmp / ".env"
        env.write_text("META_API_KEY=x\nMAX_API_CALLS=lots\n")
        self.assertEqual(load_config(env).max_api_calls, 0)

    def test_missing_max_api_calls_means_zero(self):
        env = self.tmp / ".env"
        env.write_text("META_API_KEY=x\n")
        with mock.patch.dict(os.environ):
            os.environ.pop("MAX_API_CALLS", None)
            self.assertEqual(load_config(env).max_api_calls, 0)


# ---------------------------------------------------------------- audio

class AudioTests(VoiceTest):
    def test_16k_mono_fixture_reads_unchanged(self):
        samples, rate = audio.read_wav(FIXTURES / "tone_16k.wav")
        self.assertEqual((rate, len(samples)), (16_000, 16_000))

    def test_other_formats_convert_to_api_format(self):
        for name, seconds in [("stereo_44k.wav", 1.5), ("tone_8bit_22k.wav", 0.5)]:
            with self.subTest(name=name):
                samples, rate = audio.read_wav(FIXTURES / name)
                samples, rate = audio.to_api_format(samples, rate)
                self.assertEqual(rate, 16_000)
                self.assertEqual(samples.dtype, np.int16)
                self.assertLess(abs(len(samples) / rate - seconds), 0.01)
                with wave.open(io.BytesIO(audio.encode_wav(samples, rate))) as w:
                    self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16_000))

    def test_24k_is_kept_as_is(self):
        tone = (0.2 * np.sin(np.arange(24_000) / 10)).astype(np.float32)
        samples, rate = audio.to_api_format(tone, 24_000)
        self.assertEqual((rate, len(samples)), (24_000, 24_000))

    def test_resample_keeps_low_tone_and_removes_alias(self):
        rate = 48_000
        t = np.arange(rate) / rate
        low = np.sin(2 * np.pi * 300 * t)
        high = np.sin(2 * np.pi * 15_000 * t)  # above the 8 kHz Nyquist of 16 kHz
        out_low = audio.resample(low.astype(np.float32), rate, 16_000)
        out_high = audio.resample(high.astype(np.float32), rate, 16_000)
        self.assertGreater(np.sqrt(np.mean(out_low[200:-200] ** 2)), 0.6)
        self.assertLess(np.sqrt(np.mean(out_high[200:-200] ** 2)), 0.05)

    def test_silence_detection(self):
        silent, rate = audio.read_wav(FIXTURES / "silence_16k.wav")
        loud, _ = audio.read_wav(FIXTURES / "tone_16k.wav")
        self.assertTrue(audio.is_silent(silent, rate))
        self.assertFalse(audio.is_silent(loud, rate))
        self.assertTrue(audio.is_silent(np.zeros(0, dtype=np.float32), rate))

    def test_missing_and_garbage_files_raise_audio_error(self):
        with self.assertRaises(audio.AudioError):
            audio.read_wav(self.tmp / "nope.wav")

    def test_garbage_wav_raises_audio_error(self):
        bad = self.tmp / "bad.wav"
        bad.write_bytes(b"this is not audio" * 100)
        with self.assertRaises(audio.AudioError):
            audio.read_wav(bad)

    def test_hash_depends_on_audio_and_settings(self):
        a, b = wav_bytes("tone_16k.wav"), wav_bytes("narration_3s_16k.wav")
        self.assertEqual(audio.audio_hash(a, "x"), audio.audio_hash(a, "x"))
        self.assertNotEqual(audio.audio_hash(a, "x"), audio.audio_hash(b, "x"))
        self.assertNotEqual(audio.audio_hash(a, "x"), audio.audio_hash(a, "y"))


# ---------------------------------------------------------------- client: request shape

class ClientRequestTests(VoiceTest):
    def test_request_matches_documented_api(self):
        client, session, _ = make_client(self.tmp, ok(), keywords=["JST"])
        data = client.transcribe_wav(wav_bytes("tone_16k.wav"), MODE_PUSH_TO_TALK)
        self.assertEqual(data["transcript"], "What do I do next?")

        req = session.requests[0]
        self.assertEqual(req["url"], "https://api.meta.ai/v1/asr/transcribe")
        self.assertEqual(req["headers"]["Authorization"], f"Bearer {FAKE_KEY}")
        name, body, ctype = req["files"]["request"]
        self.assertIsNone(name)
        self.assertEqual(ctype, "application/json")
        self.assertEqual(json.loads(body), {"model": "muse-voice-transcribe-1.0", "mode": "PUSH_TO_TALK",
                                            "audioEncoding": "WAV", "keywords": ["JST"]})
        fname, wav, actype = req["files"]["audio"]
        self.assertTrue(fname.endswith(".wav"))
        self.assertEqual(actype, "audio/wav")
        with wave.open(io.BytesIO(wav)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16_000))


# ---------------------------------------------------------------- client: budget + cache

class ClientBudgetCacheTests(VoiceTest):
    def test_success_counts_one_call_and_caches(self):
        client, session, _ = make_client(self.tmp, ok())
        wav = wav_bytes("tone_16k.wav")
        self.assertIsNotNone(client.transcribe_wav(wav))
        self.assertEqual(client.calls_made, 1)
        self.assertEqual(client.transcribe_wav(wav)["transcript"], "What do I do next?")  # cache
        self.assertEqual((len(session.requests), client.calls_made), (1, 1))

    def test_cache_survives_a_new_process(self):
        client, _, _ = make_client(self.tmp, ok())
        wav = wav_bytes("tone_16k.wav")
        client.transcribe_wav(wav)
        fresh, fresh_session, _ = make_client(self.tmp)  # no responses queued
        self.assertEqual(fresh.transcribe_wav(wav)["transcript"], "What do I do next?")
        self.assertEqual(fresh_session.requests, [])
        self.assertEqual(fresh.calls_made, 0)

    def test_same_audio_different_mode_is_a_different_cache_entry(self):
        client, session, _ = make_client(self.tmp, ok(), ok("response_endpointing.json"))
        wav = wav_bytes("tone_16k.wav")
        client.transcribe_wav(wav, MODE_PUSH_TO_TALK)
        client.transcribe_wav(wav, MODE_ENDPOINTING)
        self.assertEqual(len(session.requests), 2)

    def test_budget_stops_calls(self):
        client, session, _ = make_client(self.tmp, ok(), ok(), max_calls=2)
        self.assertIsNotNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertIsNotNone(client.transcribe_wav(wav_bytes("narration_3s_16k.wav")))
        self.assertIsNone(client.transcribe_wav(wav_bytes("stereo_44k.wav")))  # over budget
        self.assertEqual((len(session.requests), client.calls_made), (2, 2))

    def test_budget_zero_means_no_calls(self):
        client, session, _ = make_client(self.tmp, max_calls=0)
        self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertEqual(session.requests, [])

    def test_cache_hit_works_even_when_budget_is_spent(self):
        client, _, _ = make_client(self.tmp, ok(), max_calls=1)
        wav = wav_bytes("tone_16k.wav")
        client.transcribe_wav(wav)
        self.assertEqual(client.calls_remaining, 0)
        self.assertIsNotNone(client.transcribe_wav(wav))

    def test_calls_go_into_the_shared_daily_ledger(self):
        client, _, _ = make_client(self.tmp, ok())
        client.transcribe_wav(wav_bytes("tone_16k.wav"))
        self.assertEqual(DailyBudget(30, self.tmp / "calls.json").used, 1)

    def test_calls_spent_today_by_other_clients_count(self):
        # SAM already spent 2 of 3 today in the same ledger: voice gets one call, not three.
        (self.tmp / "calls.json").write_text(json.dumps({date.today().isoformat(): 2}))
        client, session, _ = make_client(self.tmp, ok(), ok(), max_calls=3)
        self.assertEqual(client.calls_remaining, 1)
        self.assertIsNotNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertIsNone(client.transcribe_wav(wav_bytes("narration_3s_16k.wav")))
        self.assertEqual(len(session.requests), 1)

    def test_budget_survives_a_restart(self):
        client, _, _ = make_client(self.tmp, ok(), max_calls=1)
        client.transcribe_wav(wav_bytes("tone_16k.wav"))
        fresh, fresh_session, _ = make_client(self.tmp, ok(), max_calls=1)
        self.assertIsNone(fresh.transcribe_wav(wav_bytes("narration_3s_16k.wav")))
        self.assertEqual(fresh_session.requests, [])

    def test_budget_holds_under_threads(self):
        client, session, _ = make_client(self.tmp, *[ok() for _ in range(10)], max_calls=3)
        wavs = [audio.encode_wav((np.random.default_rng(i).standard_normal(1600) * 0.2).astype(np.float32),
                                 16_000) for i in range(10)]
        threads = [threading.Thread(target=client.transcribe_wav, args=(w,)) for w in wavs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((len(session.requests), client.calls_made), (3, 3))


# ---------------------------------------------------------------- client: retries + errors

class ClientErrorTests(VoiceTest):
    def test_429_retries_with_backoff_and_is_not_counted(self):
        client, session, sleeps = make_client(self.tmp, FakeResponse(429), FakeResponse(429), ok())
        self.assertIsNotNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertEqual((len(session.requests), client.calls_made), (3, 1))
        self.assertEqual(DailyBudget(30, self.tmp / "calls.json").used, 1)  # the ledger got the refunds too

    def test_429_gives_up_after_three_retries(self):
        client, session, sleeps = make_client(self.tmp, *[FakeResponse(429)] * 4)
        self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertEqual(sleeps, list(RETRY_DELAYS_429))
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertEqual((len(session.requests), client.calls_made), (4, 0))

    def test_http_errors_return_none_and_count(self):
        for status in [400, 406, 413, 500]:
            with self.subTest(status=status):
                tmp = self.tmp / str(status)
                client, session, sleeps = make_client(tmp, FakeResponse(status, text="nope"))
                self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
                self.assertEqual(client.calls_made, 1)
                self.assertEqual(sleeps, [])
                self.assertFalse(list((tmp / "cache").glob("*.json")))  # errors are never cached

    def test_network_error_returns_none_and_is_not_counted(self):
        client, _, _ = make_client(self.tmp, requests.ConnectionError("offline"))
        self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertEqual(client.calls_made, 0)

    def test_bad_body_returns_none(self):
        for resp in [FakeResponse(200, None, text="<html>"), FakeResponse(200, ["not", "a", "dict"])]:
            with self.subTest(text=resp.text):
                client, _, _ = make_client(self.tmp, resp)
                self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))

    def test_missing_key_makes_no_request(self):
        client, session, _ = make_client(self.tmp, key=None)
        self.assertIsNone(client.transcribe_wav(wav_bytes("tone_16k.wav")))
        self.assertEqual(session.requests, [])

    def test_key_never_appears_in_logs(self):
        client, _, _ = make_client(self.tmp, FakeResponse(429), FakeResponse(500, text="err"), ok())
        with self.assertLogs("assemvio.voice", level="DEBUG") as logs:
            client.transcribe_wav(wav_bytes("tone_16k.wav"))
            client.transcribe_wav(wav_bytes("narration_3s_16k.wav"))
        self.assertNotIn(FAKE_KEY, "\n".join(logs.output))


# ---------------------------------------------------------------- listen()

def fake_recording(name: str, status=record.OK):
    samples, rate = audio.read_wav(FIXTURES / name)
    return record.Recording(status, audio.to_int16(samples), rate, t_press=1000.0, t_release=1001.0)


class ListenTests(VoiceTest):
    def test_listen_returns_utterance(self):
        client, session, _ = make_client(self.tmp, ok())
        self.use_client(client)
        self.patch(api, "record_push_to_talk", lambda: fake_recording("tone_16k.wav"))
        utt = api.listen()
        self.assertEqual(utt, Utterance(text="What do I do next?", t_start=1000.0, t_end=1001.0, confidence=None))
        self.assertEqual(json.loads(session.requests[0]["files"]["request"][1])["mode"], "PUSH_TO_TALK")
        self.assertFalse(api.was_cancelled())

    def test_listen_silence_returns_none_without_api_call(self):
        client, session, _ = make_client(self.tmp)
        self.use_client(client)
        self.patch(api, "record_push_to_talk", lambda: fake_recording("silence_16k.wav"))
        self.assertIsNone(api.listen())
        self.assertEqual(session.requests, [])

    def test_listen_cancel_sets_flag(self):
        self.use_client(make_client(self.tmp)[0])
        self.patch(api, "record_push_to_talk", lambda: record.Recording(record.CANCELLED))
        self.assertIsNone(api.listen())
        self.assertTrue(api.was_cancelled())

    def test_listen_record_problems_return_none(self):
        self.use_client(make_client(self.tmp)[0])
        for status in [record.ERROR, record.TOO_SHORT]:
            with self.subTest(status=status), \
                    mock.patch.object(api, "record_push_to_talk", lambda: record.Recording(status)):
                self.assertIsNone(api.listen())
                self.assertFalse(api.was_cancelled())

    def test_listen_empty_transcript_returns_none(self):
        self.use_client(make_client(self.tmp, FakeResponse(200, {"transcript": "  ", "turns": []}))[0])
        self.patch(api, "record_push_to_talk", lambda: fake_recording("tone_16k.wav"))
        self.assertIsNone(api.listen())

    def test_listen_never_raises(self):
        self.use_client(make_client(self.tmp)[0])

        def boom():
            raise RuntimeError("mic exploded")

        self.patch(api, "record_push_to_talk", boom)
        with self.assertLogs("assemvio.voice", level="ERROR"):  # the traceback is logged, not raised
            self.assertIsNone(api.listen())


# ---------------------------------------------------------------- transcribe_file()

class TranscribeFileTests(VoiceTest):
    def test_transcribe_file_gives_timestamped_segments(self):
        client, session, _ = make_client(self.tmp, ok("response_endpointing.json"))
        self.use_client(client)
        result = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
        self.assertIsInstance(result, Transcript)
        self.assertEqual(result.duration, 3.0)
        self.assertEqual([(s.text, s.t_start, s.t_end) for s in result.segments], [
            ("Take the red wire.", 0.04, 1.18),
            ("Push it into slot three.", 1.82, 2.96),
        ])
        self.assertEqual(json.loads(session.requests[0]["files"]["request"][1])["mode"], "ENDPOINTING")
        self.assertIsNone(result.to_dict()["segments"][0]["confidence"])

    def test_transcribe_file_converts_stereo_44k(self):
        client, session, _ = make_client(self.tmp, ok("response_endpointing.json"))
        self.use_client(client)
        result = api.transcribe_file(str(FIXTURES / "stereo_44k.wav"))
        self.assertIsNotNone(result)
        self.assertEqual(result.duration, 1.5)
        with wave.open(io.BytesIO(session.requests[0]["files"]["audio"][1])) as w:
            self.assertEqual((w.getnchannels(), w.getframerate()), (1, 16_000))

    def test_transcribe_file_is_cached(self):
        client, session, _ = make_client(self.tmp, ok("response_endpointing.json"))
        self.use_client(client)
        first = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
        second = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
        self.assertEqual(first, second)
        self.assertEqual(len(session.requests), 1)

    def test_transcribe_file_silent_makes_no_call(self):
        client, session, _ = make_client(self.tmp)
        self.use_client(client)
        result = api.transcribe_file(str(FIXTURES / "silence_16k.wav"))
        self.assertEqual(result, Transcript(segments=[], duration=1.0))
        self.assertEqual(session.requests, [])

    def test_transcribe_file_missing_file_returns_none(self):
        self.use_client(make_client(self.tmp)[0])
        self.assertIsNone(api.transcribe_file(str(self.tmp / "missing.wav")))

    def test_transcribe_file_api_failure_returns_none(self):
        self.use_client(make_client(self.tmp, FakeResponse(500, text="budget"))[0])
        self.assertIsNone(api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav")))

    def test_long_files_are_chunked_with_offsets(self):
        self.patch(api, "CHUNK_SECONDS", 2)
        self.patch(api, "SPLIT_SEARCH_SECONDS", 1)
        first = {"transcript": "Take the red wire.",
                 "turns": [{"turnId": "a", "startMs": 40, "endMs": 1180, "transcript": "Take the red wire."}]}
        second = {"transcript": "Push it in.",
                  "turns": [{"turnId": "b", "startMs": 100, "endMs": 900, "transcript": "Push it in."}]}
        client, session, _ = make_client(self.tmp, FakeResponse(200, first), FakeResponse(200, second))
        self.use_client(client)
        result = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
        self.assertEqual(len(session.requests), 2)
        # The cut lands in the quiet gap (1.2 s - 1.8 s), and the second chunk is offset by it.
        cut = result.segments[1].t_start - 0.1
        self.assertTrue(1.2 <= cut <= 1.8, cut)
        self.assertEqual(result.segments[0].t_end, 1.18)
        self.assertEqual(result.duration, 3.0)


# ---------------------------------------------------------------- speak() + mute

class FakeEngine:
    def __init__(self, fail=False):
        self.said: list[str] = []
        self.fail = fail
        self.muted_during_speech: list[bool] = []

    def say(self, text):
        if self.fail:
            raise RuntimeError("no audio device")
        self.said.append(text)

    def runAndWait(self):
        self.muted_during_speech.append(mic_state.mic_muted())

    def setProperty(self, *a):
        pass

    def stop(self):
        self.stopped = True


class SpeakTests(VoiceTest):
    def test_each_speak_gets_a_fresh_engine(self):
        # pyttsx3 2.99's SAPI5 driver goes silent after its first runAndWait(): a reused engine
        # returns in ~0.3 s and says nothing (seen live, Oct 28). So every speak() builds its own.
        engines = []

        def new_engine():
            engines.append(FakeEngine())
            return engines[-1]

        self.patch(tts, "_new_engine", new_engine)
        tts.speak("Next, slot three.")
        tts.speak("What's next?")
        self.assertEqual([e.said for e in engines], [["Next, slot three."], ["What's next?"]])
        self.assertTrue(all(getattr(e, "stopped", False) for e in engines))

    def test_speak_blocks_and_mutes_mic(self):
        engine = FakeEngine()
        self.patch(tts, "_new_engine", lambda: engine)
        tts.speak("Next, slot three.")
        self.assertEqual(engine.said, ["Next, slot three."])
        self.assertEqual(engine.muted_during_speech, [True])
        self.assertTrue(mic_state.mic_muted())  # tail guard still active right after
        mic_state._last_speech_end = 0.0
        self.assertFalse(mic_state.mic_muted())

    def test_speak_ignores_empty_text(self):
        engine = FakeEngine()
        self.patch(tts, "_new_engine", lambda: engine)
        tts.speak("   ")
        tts.speak(None)  # type: ignore[arg-type]
        self.assertEqual(engine.said, [])

    def test_speak_never_raises_and_unmutes(self):
        engine = FakeEngine(fail=True)
        self.patch(tts, "_new_engine", lambda: engine)
        with self.assertLogs("assemvio.voice", level="ERROR"):
            tts.speak("hello")
        self.assertFalse(mic_state._speaking.is_set())
        self.assertTrue(engine.stopped)  # released even when it failed


# ---------------------------------------------------------------- push-to-talk recorder
# Fake sounddevice + pynput: the "mic" delivers 30 ms blocks whose value is the
# block number, and a script presses/releases keys at set times.

class RecorderTests(VoiceTest):
    def install_fake_audio_stack(self, script, mute_between=None):
        """script: list of (seconds_from_start, 'press'|'release', 'space'|'esc')."""
        Key = _types.SimpleNamespace(space="space", esc="esc")

        class Listener:
            def __init__(self, on_press, on_release):
                self.on_press, self.on_release = on_press, on_release
                self._stop = threading.Event()

            def start(self):
                def run():
                    t0 = _time.monotonic()
                    for at, action, key in script:
                        while _time.monotonic() - t0 < at:
                            if self._stop.wait(0.005):
                                return
                        (self.on_press if action == "press" else self.on_release)(getattr(Key, key))
                threading.Thread(target=run, daemon=True).start()

            def stop(self):
                self._stop.set()

        class InputStream:
            def __init__(self, samplerate, channels, dtype, blocksize, callback):
                self.block, self.callback = blocksize, callback
                self._stop = threading.Event()

            def __enter__(self):
                def run():
                    n, t0, phase = 0, _time.monotonic(), "before"
                    while not self._stop.is_set():
                        elapsed = _time.monotonic() - t0
                        if mute_between and phase == "before" and elapsed >= mute_between[0]:
                            mic_state.start_speaking()
                            phase = "speaking"
                        elif mute_between and phase == "speaking" and elapsed >= mute_between[1]:
                            mic_state.stop_speaking()  # starts the 0.3 s tail guard
                            phase = "after"
                        self.callback(np.full((self.block, 1), n, dtype=np.int16), self.block, None, None)
                        n += 1
                        self._stop.wait(0.03)
                self._thread = threading.Thread(target=run, daemon=True)
                self._thread.start()
                return self

            def __exit__(self, *exc):
                self._stop.set()
                self._thread.join()

        pynput = _types.ModuleType("pynput")
        pynput.keyboard = _types.SimpleNamespace(Key=Key, Listener=Listener)
        sd = _types.ModuleType("sounddevice")
        sd.InputStream = InputStream
        modules = mock.patch.dict(sys.modules, {"pynput": pynput, "pynput.keyboard": pynput.keyboard,
                                                "sounddevice": sd})
        modules.start()
        self.addCleanup(modules.stop)
        self.patch(mic_state, "_last_speech_end", 0.0)
        mic_state._speaking.clear()

    def test_recorder_captures_press_to_release_with_pre_roll(self):
        self.install_fake_audio_stack([(0.6, "press", "space"), (1.4, "release", "space")])
        rec = record.record_push_to_talk()
        self.assertEqual(rec.status, record.OK)
        self.assertTrue(0.75 <= rec.t_release - rec.t_press <= 0.9)
        blocks = np.unique(rec.samples)
        seconds = len(rec.samples) / rec.sample_rate
        # pre-roll (0.3 s) + hold (0.8 s) + post-roll (0.15 s), with scheduling slack
        self.assertTrue(1.0 <= seconds <= 1.5, seconds)
        self.assertGreater(blocks[0], 0)  # older audio than the pre-roll was dropped
        self.assertTrue(np.all(np.diff(blocks) == 1))  # no gaps

    def test_recorder_esc_cancels_while_waiting(self):
        self.install_fake_audio_stack([(0.2, "press", "esc")])
        self.assertEqual(record.record_push_to_talk().status, record.CANCELLED)

    def test_recorder_esc_cancels_while_recording(self):
        self.install_fake_audio_stack([(0.1, "press", "space"), (0.4, "press", "esc")])
        self.assertEqual(record.record_push_to_talk().status, record.CANCELLED)

    def test_recorder_tap_is_too_short(self):
        self.install_fake_audio_stack([(0.1, "press", "space"), (0.15, "release", "space")])
        self.assertEqual(record.record_push_to_talk().status, record.TOO_SHORT)

    def test_recorder_drops_audio_while_speaking(self):
        # speak() "talks" from 0.5 s to 1.0 s while SPACE is held 0.2 s - 1.6 s.
        self.install_fake_audio_stack([(0.2, "press", "space"), (1.6, "release", "space")],
                                      mute_between=(0.5, 1.0))
        rec = record.record_push_to_talk()
        self.assertEqual(rec.status, record.OK)
        gaps = np.diff(np.unique(rec.samples))
        # 0.5 s of speech + 0.3 s tail guard ~= 26 blocks missing
        self.assertGreaterEqual(gaps.max(), 20)

    def test_recorder_without_audio_libs_returns_error(self):
        modules = mock.patch.dict(sys.modules, {"sounddevice": None})  # import raises ImportError
        modules.start()
        self.addCleanup(modules.stop)
        self.assertEqual(record.record_push_to_talk().status, record.ERROR)


if __name__ == "__main__":
    unittest.main()
