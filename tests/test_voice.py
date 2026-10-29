"""Offline tests for knowforge.voice. No API calls, no mic, no speakers.

    python -m pytest tests/test_voice.py -q

Every test runs with real network access blocked; the API is replaced by
FakeSession, which plays back response shapes from Meta's docs.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knowforge.voice import api, audio, mic_state, record, tts  # noqa: E402
from knowforge.voice.client import (  # noqa: E402
    MODE_ENDPOINTING,
    MODE_PUSH_TO_TALK,
    RETRY_DELAYS_429,
    TranscribeClient,
)
from knowforge.voice.config import VoiceConfig, load_config, parse_env_file  # noqa: E402
from knowforge.voice.schema import Transcript, Utterance  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "voice"
FAKE_KEY = "sk-test-not-a-real-key-123"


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
    config = VoiceConfig(api_key=key, max_api_calls=max_calls, cache_dir=tmp_path / "cache",
                         keywords=tuple(keywords))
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


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("tests must not touch the network")

    monkeypatch.setattr(requests.Session, "send", blocked)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", blocked)


@pytest.fixture
def use_client(monkeypatch):
    def _install(client):
        monkeypatch.setattr(api, "_client", client)
        return client
    return _install


# ---------------------------------------------------------------- config

def test_env_parsing_handles_comments_quotes_and_export(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n\nexport MODEL_API_KEY='abc 123'\nMAX_API_CALLS=12  # inline\n"
        'VOICE_KEYWORDS="JST connector, breadboard"\n'
    )
    values = parse_env_file(env)
    assert values["MODEL_API_KEY"] == "abc 123"
    assert values["MAX_API_CALLS"] == "12"
    config = load_config(env)
    assert config.api_key == "abc 123"
    assert config.max_api_calls == 12
    assert config.keywords == ("JST connector", "breadboard")


def test_config_repr_never_shows_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"MODEL_API_KEY={FAKE_KEY}\nMAX_API_CALLS=5\n")
    config = load_config(env)
    assert FAKE_KEY not in repr(config)
    assert FAKE_KEY not in str(config)


def test_bad_max_api_calls_falls_back(tmp_path):
    env = tmp_path / ".env"
    env.write_text("MODEL_API_KEY=x\nMAX_API_CALLS=lots\n")
    assert load_config(env).max_api_calls == 30


# ---------------------------------------------------------------- audio

def test_16k_mono_fixture_reads_unchanged():
    samples, rate = audio.read_wav(FIXTURES / "tone_16k.wav")
    assert rate == 16_000 and len(samples) == 16_000


@pytest.mark.parametrize("name,seconds", [("stereo_44k.wav", 1.5), ("tone_8bit_22k.wav", 0.5)])
def test_other_formats_convert_to_api_format(name, seconds):
    samples, rate = audio.read_wav(FIXTURES / name)
    samples, rate = audio.to_api_format(samples, rate)
    assert rate == 16_000 and samples.dtype == np.int16
    assert abs(len(samples) / rate - seconds) < 0.01
    with wave.open(io.BytesIO(audio.encode_wav(samples, rate))) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16_000)


def test_24k_is_kept_as_is():
    tone = (0.2 * np.sin(np.arange(24_000) / 10)).astype(np.float32)
    samples, rate = audio.to_api_format(tone, 24_000)
    assert rate == 24_000 and len(samples) == 24_000


def test_resample_keeps_low_tone_and_removes_alias():
    rate = 48_000
    t = np.arange(rate) / rate
    low = np.sin(2 * np.pi * 300 * t)
    high = np.sin(2 * np.pi * 15_000 * t)  # above the 8 kHz Nyquist of 16 kHz
    out_low = audio.resample(low.astype(np.float32), rate, 16_000)
    out_high = audio.resample(high.astype(np.float32), rate, 16_000)
    assert np.sqrt(np.mean(out_low[200:-200] ** 2)) > 0.6
    assert np.sqrt(np.mean(out_high[200:-200] ** 2)) < 0.05


def test_silence_detection():
    silent, rate = audio.read_wav(FIXTURES / "silence_16k.wav")
    loud, _ = audio.read_wav(FIXTURES / "tone_16k.wav")
    assert audio.is_silent(silent, rate)
    assert not audio.is_silent(loud, rate)
    assert audio.is_silent(np.zeros(0, dtype=np.float32), rate)


def test_missing_and_garbage_files_raise_audio_error(tmp_path):
    with pytest.raises(audio.AudioError):
        audio.read_wav(tmp_path / "nope.wav")


def test_hash_depends_on_audio_and_settings():
    a, b = wav_bytes("tone_16k.wav"), wav_bytes("narration_3s_16k.wav")
    assert audio.audio_hash(a, "x") == audio.audio_hash(a, "x")
    assert audio.audio_hash(a, "x") != audio.audio_hash(b, "x")
    assert audio.audio_hash(a, "x") != audio.audio_hash(a, "y")


# ---------------------------------------------------------------- client: request shape

def test_request_matches_documented_api(tmp_path):
    client, session, _ = make_client(tmp_path, ok(), keywords=["JST"])
    data = client.transcribe_wav(wav_bytes("tone_16k.wav"), MODE_PUSH_TO_TALK)
    assert data["transcript"] == "What do I do next?"

    req = session.requests[0]
    assert req["url"] == "https://api.meta.ai/v1/asr/transcribe"
    assert req["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    name, body, ctype = req["files"]["request"]
    assert name is None and ctype == "application/json"
    assert json.loads(body) == {"model": "muse-voice-transcribe-1.0", "mode": "PUSH_TO_TALK",
                                "audioEncoding": "WAV", "keywords": ["JST"]}
    fname, wav, actype = req["files"]["audio"]
    assert fname.endswith(".wav") and actype == "audio/wav"
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16_000)


# ---------------------------------------------------------------- client: budget + cache

def test_success_counts_one_call_and_caches(tmp_path):
    client, session, _ = make_client(tmp_path, ok())
    wav = wav_bytes("tone_16k.wav")
    assert client.transcribe_wav(wav) is not None
    assert client.calls_made == 1
    assert client.transcribe_wav(wav)["transcript"] == "What do I do next?"  # cache
    assert len(session.requests) == 1 and client.calls_made == 1


def test_cache_survives_a_new_process(tmp_path):
    client, _, _ = make_client(tmp_path, ok())
    wav = wav_bytes("tone_16k.wav")
    client.transcribe_wav(wav)
    fresh, fresh_session, _ = make_client(tmp_path)  # no responses queued
    assert fresh.transcribe_wav(wav)["transcript"] == "What do I do next?"
    assert fresh_session.requests == [] and fresh.calls_made == 0


def test_same_audio_different_mode_is_a_different_cache_entry(tmp_path):
    client, session, _ = make_client(tmp_path, ok(), ok("response_endpointing.json"))
    wav = wav_bytes("tone_16k.wav")
    client.transcribe_wav(wav, MODE_PUSH_TO_TALK)
    client.transcribe_wav(wav, MODE_ENDPOINTING)
    assert len(session.requests) == 2


def test_budget_stops_calls(tmp_path):
    client, session, _ = make_client(tmp_path, ok(), ok(), max_calls=2)
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is not None
    assert client.transcribe_wav(wav_bytes("narration_3s_16k.wav")) is not None
    assert client.transcribe_wav(wav_bytes("stereo_44k.wav")) is None  # over budget
    assert len(session.requests) == 2 and client.calls_made == 2


def test_budget_zero_means_no_calls(tmp_path):
    client, session, _ = make_client(tmp_path, max_calls=0)
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None
    assert session.requests == []


def test_cache_hit_works_even_when_budget_is_spent(tmp_path):
    client, _, _ = make_client(tmp_path, ok(), max_calls=1)
    wav = wav_bytes("tone_16k.wav")
    client.transcribe_wav(wav)
    assert client.calls_remaining == 0
    assert client.transcribe_wav(wav) is not None


def test_budget_holds_under_threads(tmp_path):
    client, session, _ = make_client(tmp_path, *[ok() for _ in range(10)], max_calls=3)
    wavs = [audio.encode_wav((np.random.default_rng(i).standard_normal(1600) * 0.2).astype(np.float32),
                             16_000) for i in range(10)]
    threads = [threading.Thread(target=client.transcribe_wav, args=(w,)) for w in wavs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(session.requests) == 3 and client.calls_made == 3


# ---------------------------------------------------------------- client: retries + errors

def test_429_retries_with_backoff_and_is_not_counted(tmp_path):
    client, session, sleeps = make_client(tmp_path, FakeResponse(429), FakeResponse(429), ok())
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is not None
    assert sleeps == [1.0, 2.0]
    assert len(session.requests) == 3 and client.calls_made == 1


def test_429_gives_up_after_three_retries(tmp_path):
    client, session, sleeps = make_client(tmp_path, *[FakeResponse(429)] * 4)
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None
    assert sleeps == list(RETRY_DELAYS_429) == [1.0, 2.0, 4.0]
    assert len(session.requests) == 4 and client.calls_made == 0


@pytest.mark.parametrize("status", [400, 406, 413, 500])
def test_http_errors_return_none_and_count(tmp_path, status):
    client, session, sleeps = make_client(tmp_path, FakeResponse(status, text="nope"))
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None
    assert client.calls_made == 1 and sleeps == []
    assert not list((tmp_path / "cache").glob("*.json"))  # errors are never cached


def test_network_error_returns_none_and_is_not_counted(tmp_path):
    client, _, _ = make_client(tmp_path, requests.ConnectionError("offline"))
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None
    assert client.calls_made == 0


@pytest.mark.parametrize("resp", [FakeResponse(200, None, text="<html>"),
                                  FakeResponse(200, ["not", "a", "dict"])])
def test_bad_body_returns_none(tmp_path, resp):
    client, _, _ = make_client(tmp_path, resp)
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None


def test_missing_key_makes_no_request(tmp_path):
    client, session, _ = make_client(tmp_path, key=None)
    assert client.transcribe_wav(wav_bytes("tone_16k.wav")) is None
    assert session.requests == []


def test_key_never_appears_in_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    client, _, _ = make_client(tmp_path, FakeResponse(429), FakeResponse(500, text="err"), ok())
    client.transcribe_wav(wav_bytes("tone_16k.wav"))
    client.transcribe_wav(wav_bytes("narration_3s_16k.wav"))
    assert FAKE_KEY not in caplog.text


# ---------------------------------------------------------------- listen()

def fake_recording(name: str, status=record.OK):
    samples, rate = audio.read_wav(FIXTURES / name)
    return record.Recording(status, audio.to_int16(samples), rate, t_press=1000.0, t_release=1001.0)


def test_listen_returns_utterance(tmp_path, monkeypatch, use_client):
    client, session, _ = make_client(tmp_path, ok())
    use_client(client)
    monkeypatch.setattr(api, "record_push_to_talk", lambda: fake_recording("tone_16k.wav"))
    utt = api.listen()
    assert utt == Utterance(text="What do I do next?", t_start=1000.0, t_end=1001.0, confidence=None)
    assert json.loads(session.requests[0]["files"]["request"][1])["mode"] == "PUSH_TO_TALK"
    assert not api.was_cancelled()


def test_listen_silence_returns_none_without_api_call(tmp_path, monkeypatch, use_client):
    client, session, _ = make_client(tmp_path)
    use_client(client)
    monkeypatch.setattr(api, "record_push_to_talk", lambda: fake_recording("silence_16k.wav"))
    assert api.listen() is None and session.requests == []


def test_listen_cancel_sets_flag(tmp_path, monkeypatch, use_client):
    use_client(make_client(tmp_path)[0])
    monkeypatch.setattr(api, "record_push_to_talk", lambda: record.Recording(record.CANCELLED))
    assert api.listen() is None and api.was_cancelled()


@pytest.mark.parametrize("status", [record.ERROR, record.TOO_SHORT])
def test_listen_record_problems_return_none(tmp_path, monkeypatch, use_client, status):
    use_client(make_client(tmp_path)[0])
    monkeypatch.setattr(api, "record_push_to_talk", lambda: record.Recording(status))
    assert api.listen() is None and not api.was_cancelled()


def test_listen_empty_transcript_returns_none(tmp_path, monkeypatch, use_client):
    use_client(make_client(tmp_path, FakeResponse(200, {"transcript": "  ", "turns": []}))[0])
    monkeypatch.setattr(api, "record_push_to_talk", lambda: fake_recording("tone_16k.wav"))
    assert api.listen() is None


def test_listen_never_raises(tmp_path, monkeypatch, use_client):
    use_client(make_client(tmp_path)[0])

    def boom():
        raise RuntimeError("mic exploded")

    monkeypatch.setattr(api, "record_push_to_talk", boom)
    assert api.listen() is None


# ---------------------------------------------------------------- transcribe_file()

def test_transcribe_file_gives_timestamped_segments(tmp_path, use_client):
    client, session, _ = make_client(tmp_path, ok("response_endpointing.json"))
    use_client(client)
    result = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
    assert isinstance(result, Transcript)
    assert result.duration == 3.0
    assert [(s.text, s.t_start, s.t_end) for s in result.segments] == [
        ("Take the red wire.", 0.04, 1.18),
        ("Push it into slot three.", 1.82, 2.96),
    ]
    assert json.loads(session.requests[0]["files"]["request"][1])["mode"] == "ENDPOINTING"
    assert result.to_dict()["segments"][0]["confidence"] is None


def test_transcribe_file_converts_stereo_44k(tmp_path, use_client):
    client, session, _ = make_client(tmp_path, ok("response_endpointing.json"))
    use_client(client)
    result = api.transcribe_file(str(FIXTURES / "stereo_44k.wav"))
    assert result is not None and result.duration == 1.5
    with wave.open(io.BytesIO(session.requests[0]["files"]["audio"][1])) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16_000)


def test_transcribe_file_is_cached(tmp_path, use_client):
    client, session, _ = make_client(tmp_path, ok("response_endpointing.json"))
    use_client(client)
    first = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
    second = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
    assert first == second and len(session.requests) == 1


def test_transcribe_file_silent_makes_no_call(tmp_path, use_client):
    client, session, _ = make_client(tmp_path)
    use_client(client)
    result = api.transcribe_file(str(FIXTURES / "silence_16k.wav"))
    assert result == Transcript(segments=[], duration=1.0) and session.requests == []


def test_transcribe_file_missing_file_returns_none(tmp_path, use_client):
    use_client(make_client(tmp_path)[0])
    assert api.transcribe_file(str(tmp_path / "missing.wav")) is None


def test_transcribe_file_api_failure_returns_none(tmp_path, use_client):
    use_client(make_client(tmp_path, FakeResponse(500, text="budget"))[0])
    assert api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav")) is None


def test_long_files_are_chunked_with_offsets(tmp_path, monkeypatch, use_client):
    monkeypatch.setattr(api, "CHUNK_SECONDS", 2)
    monkeypatch.setattr(api, "SPLIT_SEARCH_SECONDS", 1)
    first = {"transcript": "Take the red wire.",
             "turns": [{"turnId": "a", "startMs": 40, "endMs": 1180, "transcript": "Take the red wire."}]}
    second = {"transcript": "Push it in.",
              "turns": [{"turnId": "b", "startMs": 100, "endMs": 900, "transcript": "Push it in."}]}
    client, session, _ = make_client(tmp_path, FakeResponse(200, first), FakeResponse(200, second))
    use_client(client)
    result = api.transcribe_file(str(FIXTURES / "narration_3s_16k.wav"))
    assert len(session.requests) == 2
    # The cut lands in the quiet gap (1.2 s - 1.8 s), and the second chunk is offset by it.
    cut = result.segments[1].t_start - 0.1
    assert 1.2 <= cut <= 1.8
    assert result.segments[0].t_end == 1.18 and result.duration == 3.0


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
        pass


def test_speak_blocks_and_mutes_mic(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(tts, "_engine", engine)
    tts.speak("Next, slot three.")
    assert engine.said == ["Next, slot three."]
    assert engine.muted_during_speech == [True]
    assert mic_state.mic_muted()  # tail guard still active right after
    mic_state._last_speech_end = 0.0
    assert not mic_state.mic_muted()


def test_speak_ignores_empty_text(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(tts, "_engine", engine)
    tts.speak("   ")
    tts.speak(None)  # type: ignore[arg-type]
    assert engine.said == []


def test_speak_never_raises_and_unmutes(monkeypatch):
    monkeypatch.setattr(tts, "_engine", FakeEngine(fail=True))
    tts.speak("hello")
    assert not mic_state._speaking.is_set()
    assert tts._engine is None  # reset for a fresh start next time


def test_garbage_wav_raises_audio_error(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio" * 100)
    with pytest.raises(audio.AudioError):
        audio.read_wav(bad)


# ---------------------------------------------------------------- push-to-talk recorder
# Fake sounddevice + pynput: the "mic" delivers 30 ms blocks whose value is the
# block number, and a script presses/releases keys at set times.

import time as _time  # noqa: E402
import types as _types  # noqa: E402


def install_fake_audio_stack(monkeypatch, script, mute_between=None):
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
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", pynput.keyboard)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(mic_state, "_last_speech_end", 0.0)
    mic_state._speaking.clear()


def test_recorder_captures_press_to_release_with_pre_roll(monkeypatch):
    install_fake_audio_stack(monkeypatch, [(0.6, "press", "space"), (1.4, "release", "space")])
    rec = record.record_push_to_talk()
    assert rec.status == record.OK
    assert 0.75 <= rec.t_release - rec.t_press <= 0.9
    blocks = np.unique(rec.samples)
    seconds = len(rec.samples) / rec.sample_rate
    # pre-roll (0.3 s) + hold (0.8 s) + post-roll (0.15 s), with scheduling slack
    assert 1.0 <= seconds <= 1.5
    assert blocks[0] > 0  # older audio than the pre-roll was dropped
    assert np.all(np.diff(blocks) == 1)  # no gaps


def test_recorder_esc_cancels_while_waiting(monkeypatch):
    install_fake_audio_stack(monkeypatch, [(0.2, "press", "esc")])
    assert record.record_push_to_talk().status == record.CANCELLED


def test_recorder_esc_cancels_while_recording(monkeypatch):
    install_fake_audio_stack(monkeypatch, [(0.1, "press", "space"), (0.4, "press", "esc")])
    assert record.record_push_to_talk().status == record.CANCELLED


def test_recorder_tap_is_too_short(monkeypatch):
    install_fake_audio_stack(monkeypatch, [(0.1, "press", "space"), (0.15, "release", "space")])
    assert record.record_push_to_talk().status == record.TOO_SHORT


def test_recorder_drops_audio_while_speaking(monkeypatch):
    # speak() "talks" from 0.5 s to 1.0 s while SPACE is held 0.2 s - 1.6 s.
    install_fake_audio_stack(monkeypatch, [(0.2, "press", "space"), (1.6, "release", "space")],
                             mute_between=(0.5, 1.0))
    rec = record.record_push_to_talk()
    assert rec.status == record.OK
    gaps = np.diff(np.unique(rec.samples))
    # 0.5 s of speech + 0.3 s tail guard ~= 26 blocks missing
    assert gaps.max() >= 20


def test_recorder_without_audio_libs_returns_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import raises ImportError
    assert record.record_push_to_talk().status == record.ERROR
