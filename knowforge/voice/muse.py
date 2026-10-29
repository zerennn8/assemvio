"""Muse Voice Transcribe, file endpoint: POST https://api.meta.ai/v1/asr/transcribe (multipart).

Written from https://dev.meta.ai/docs/speech-to-text: Bearer auth, model "muse-voice-transcribe-1.0", a
`request` JSON part plus an `audio` WAV part, JSON reply {transcript, audioDurationMs, turns[{startMs,
endMs, transcript, speaker}]}. The docs list no confidence scores and say `turns` is empty in PUSH_TO_TALK
mode (only `transcript` is filled), and that `speaker` appears only in DIARIZATION mode. The realtime
WebSocket endpoint is not used: one short WAV per key press goes to the file endpoint instead.

Order inside transcribe_audio: validate WAV -> cache -> key -> budget -> request. Only a real request spends a call.
"""
import hashlib
import json
import os
from pathlib import Path

from .budget import ApiBudget
from .types import Segment, Transcript, VoiceError
from .wav import check_wav

URL = "https://api.meta.ai/v1/asr/transcribe"
MODEL = "muse-voice-transcribe-1.0"
KEY_ENV = "META_API_KEY"
DEFAULT_CACHE = Path(__file__).resolve().parent.parent.parent / "cache" / "voice"   # gitignored
TIMEOUT_S = 60


class MuseTranscriber:
    def __init__(self, api_key=None, post=None, cache_dir=DEFAULT_CACHE, budget=None, env=None):
        self._api_key, self._post, self.cache_dir = api_key, post, Path(cache_dir)
        self.budget = budget if budget is not None else ApiBudget()    # default budget: zero calls
        self._env = os.environ if env is None else env

    def __repr__(self):
        return f"MuseTranscriber(model={MODEL!r}, calls={self.budget.used}/{self.budget.max_calls})"

    def _key(self):
        key = self._api_key
        if not key and self._env is os.environ:
            from dotenv import load_dotenv    # keys come from .env only
            load_dotenv()
        key = key or self._env.get(KEY_ENV)
        if not key:
            raise VoiceError(f"no API key: put {KEY_ENV} in .env")
        return key

    def transcribe_file(self, path, mode="DIARIZATION"):
        return self.transcribe_audio(Path(path).read_bytes(), mode)

    def transcribe_audio(self, wav, mode="DIARIZATION"):
        check_wav(wav)
        cached = self.cache_dir / f"{hashlib.sha256(wav).hexdigest()}-{mode}-{MODEL}.json"
        if cached.is_file():
            return Transcript.from_dict(json.loads(cached.read_text(encoding="utf-8")))
        key = self._key()
        self.budget.spend("Muse Voice Transcribe")
        post = self._post
        if post is None:
            import requests
            post = requests.post
        files = {"request": (None, json.dumps({"mode": mode, "model": MODEL, "audioEncoding": "WAV"}),
                             "application/json"),
                 "audio": ("audio.wav", wav, "audio/wav")}
        try:
            r = post(URL, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
                     files=files, timeout=TIMEOUT_S)
        except Exception as e:    # requests' own errors; message only, never the request (it holds the key)
            raise VoiceError(f"Muse Voice Transcribe request failed: {type(e).__name__}")
        if r.status_code != 200:
            body = str(r.text)[:200].replace(key, "***")
            raise VoiceError(f"Muse Voice Transcribe returned HTTP {r.status_code}: {body}")
        try:
            tr = _parse(r.json())
        except (ValueError, KeyError, TypeError):
            raise VoiceError("Muse Voice Transcribe sent a reply this code doesn't understand")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(tr.to_dict()), encoding="utf-8")
        return tr


def _parse(data):
    segs = [Segment(t["transcript"], t["startMs"] / 1000, t["endMs"] / 1000, t.get("speaker"))
            for t in data.get("turns") or []]
    return Transcript(data["transcript"], segs, data.get("audioDurationMs", 0) / 1000)
