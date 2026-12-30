"""The two model files voice input needs, where they live, and how to load them. Both run on this computer.

    speech to text   NVIDIA Parakeet TDT-CTC 110M (English), CTC half, int8. CC-BY-4.0: commercial use is allowed,
                     with credit to NVIDIA.
    voice activity   Silero VAD v4. MIT.

scripts/get_voice_models.py downloads them into voices/ (gitignored). They run on onnxruntime; onnx-asr supplies the sound features (both MIT).
"""
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from . import match

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "voices" / "parakeet-110m-en"
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
ARCHIVE = "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2"
VAD = "silero_vad.onnx"
SHA256 = {
    ARCHIVE: "17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b",
    VAD: "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
}
WANTED = {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "vocab.txt"}   # in the archive -> the name onnx-asr reads
SHORT_S = 3.5   # no command takes longer to say, silence around it included
FILES = (*WANTED.values(), VAD)


def missing(folder=FOLDER):
    return [name for name in FILES if not (Path(folder) / name).is_file()]


def _fetch(name, into):
    path = Path(into) / name
    with urllib.request.urlopen(RELEASE + name, timeout=60) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != SHA256[name]:
        raise ValueError(f"{name} is not the file this was tested with (sha256 {got}). Nothing was installed.")
    return path


def install(folder=FOLDER, fetch=_fetch):
    """Download, check and unpack both models. Files are only put in place once everything has checked out."""
    folder = Path(folder)
    with tempfile.TemporaryDirectory() as tmp:
        archive, vad = fetch(ARCHIVE, tmp), fetch(VAD, tmp)
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                name = WANTED.get(Path(member.name).name)
                if name and member.isfile():   # copied by content: a path in the archive is never used
                    with tar.extractfile(member) as src, open(folder / name, "wb") as out:
                        shutil.copyfileobj(src, out)
        shutil.copyfile(vad, folder / VAD)
    if missing(folder):
        raise ValueError(f"the download did not contain {', '.join(missing(folder))}")


class Recognizer:
    """recognize(float32 mono 16 kHz) -> text. A short utterance that sounds like a command comes back spelled as one
    (match.py); anything else as the model spells it."""

    def __init__(self, folder=FOLDER):
        import onnx_asr   # lazy: a station without voice never loads it
        import onnxruntime
        session = lambda path: onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._features = session(Path(onnx_asr.__file__).parent / "preprocessors" / "data" / "nemo80.onnx").run
        self._model = session(Path(folder) / "model.int8.onnx").run
        lines = (Path(folder) / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.vocab = [line.rsplit(" ", 1)[0] for line in lines]
        self.blank = self.vocab.index("<blk>")
        self.table = match.phrases(self.vocab, self.blank)

    def logprobs(self, audio):
        """(frames of 80 ms, vocabulary) for one utterance."""
        features, n = self._features(None, {"waveforms": audio[None], "waveforms_lens": np.array([len(audio)])})
        out = self._model(["logprobs"], {"audio_signal": features, "length": n})[0][0]
        return out[:(int(n[0]) - 1) // 8 + 1]

    def spell(self, logprobs):
        best = logprobs.argmax(axis=1)
        new = np.diff(best, prepend=self.blank) != 0
        return "".join(self.vocab[k] for k in best[new & (best != self.blank)]).replace("\u2581", " ").strip()

    def __call__(self, audio):
        logprobs = self.logprobs(audio)
        said = match.match(logprobs, self.table) if len(audio) <= SHORT_S * 16_000 else None
        return said or self.spell(logprobs)


class SileroVad:
    """vad(512 samples at 16 kHz) -> how likely it is speech, 0 to 1. Remembers the sound so far until reset()."""

    def __init__(self, path=FOLDER / VAD):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1   # runs 31 times a second: more threads only take cores from the camera
        self._run = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run
        self._zeros = np.zeros((2, 1, 64), np.float32)
        self.reset()

    def reset(self):
        self._h = self._c = self._zeros

    def __call__(self, block):
        prob, self._h, self._c = self._run(None, {"x": block[None], "h": self._h, "c": self._c})
        return float(prob[0, 0])
