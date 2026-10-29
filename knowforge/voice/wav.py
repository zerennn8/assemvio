"""WAV checks against the Muse Voice Transcribe file-upload limits, so a bad file costs no call."""
import io
import wave

from .types import VoiceError

MAX_BYTES = 32 * 1024 * 1024    # larger request bodies get HTTP 413
MAX_SECONDS = 600               # over 10 minutes gets HTTP 400
RATES = (16000, 24000)


def check_wav(data):
    """Duration in seconds, or VoiceError. Needs RIFF/WAVE, mono, 16-bit PCM, 16 or 24 kHz, <= 10 min, <= 32 MB."""
    if len(data) > MAX_BYTES:
        raise VoiceError(f"audio is {len(data) / 2**20:.1f} MB; the limit is 32 MB")
    try:
        with wave.open(io.BytesIO(data)) as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
    except (wave.Error, EOFError):
        raise VoiceError("not a readable PCM WAV file")
    if channels != 1:
        raise VoiceError(f"WAV must be mono, got {channels} channels")
    if width != 2:
        raise VoiceError(f"WAV must be 16-bit, got {8 * width}-bit")
    if rate not in RATES:
        raise VoiceError(f"WAV must be 16 kHz or 24 kHz, got {rate} Hz")
    seconds = frames / rate
    if seconds > MAX_SECONDS:
        raise VoiceError(f"audio is {seconds / 60:.1f} min; the limit is 10 min per request, split it")
    return seconds


def pcm_to_wav(pcm, rate):
    """Wrap raw mono 16-bit little-endian PCM in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()
