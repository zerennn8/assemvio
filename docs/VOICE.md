# Hands-free voice

**Why.** A worker with a wire in each hand shouldn't have to reach for a keyboard to get it checked. Speech goes in and out on
the station's own computer: no audio leaves it and none is saved.

## Set up and run

```powershell
pip install -e .[dev]                  # adds onnx-asr and onnxruntime
python scripts/get_voice_models.py     # once, about 105 MB into voices/
python scripts/voice_check.py          # talk to it: prints what it heard and which command that is
assemvio-mentor --voice
```

Use a headset. The default Windows input device is the microphone. **m** switches it off and on; off closes the device.

## What to say

| Say | It does |
|---|---|
| "check", "check it", "done", "next step" | Asks the camera to check the step (key n) |
| "repeat", "say again" | Says the fix or the instruction again (r) |
| "question, why is it wrong?" | Asks the local model (?). "Question" alone waits 12 s for the question |
| "cancel", "never mind" | Drops a check or an answer that is on its way (Esc) |
| "next unit" | Starts the next unit once this one is finished (u) |
| "stop listening" | Microphone off (m turns it on again) |

The full list is `PHRASES` in `assemvio/voice/commands.py`. While something is being typed (a question, or learn mode's
narration) speech fills the box instead, and Enter sends it.

## Rules

- **No phrase passes a step.** "Check" asks for a camera check and the camera check decides. A step the camera can't check
  still needs key c, because a misheard word would pass it with nothing behind it.
- **Whole phrases only.** "Did you check it yesterday?" is not a command.
- **It can't hear itself.** Sound that arrives while Assemvio talks is thrown away. So a worker can't talk over it.
- **Bystanders aren't recorded.** The event log gets the command, or only a word count when it wasn't one. The words of a
  question do go to the program's console output, as typed questions already did.
- Voice failing (no microphone, no model, an error) never stops the keys or the camera.

## Parts

| Part | Licence | File |
|---|---|---|
| Speech to text: NVIDIA Parakeet TDT-CTC 110M, int8, on the CPU | CC-BY-4.0: selling is allowed, NVIDIA must be credited | `assemvio/voice/models.py` |
| Speech detector: Silero VAD v4 | MIT | `assemvio/voice/models.py` |
| onnx-asr, onnxruntime | MIT | |
| Microphone thread, cutting sound into utterances | this repo | `assemvio/voice/ears.py` |
| Phrases; what each may do | this repo | `assemvio/voice/commands.py`, `control.py` |

**Considered.** Whisper: slower on the CPU, and known to invent words in silence. The sherpa-onnx package: ready-made, but
its text-to-speech half uses espeak-ng (GPL-3.0), which could be a problem for selling closed software. Piper, the voice that
talks, is GPL-3.0 already and still has to be replaced before that.

Written from scratch on Dec 30, 2026. The prototype removed in the Nov 4 authorship audit was not read or reused.

## How well it hears

Measured Dec 30, 2026 with the real speech model, on computer-made voices (Piper, up to 904 speakers) with computer-made noise.
Phrases, thresholds and the detector were set on one batch; these numbers are from a second batch with new sentences.

| Noise (level under the voice) | Commands understood | Taken for a different command |
|---|---|---|
| None | 14 of 15 | 0 |
| Motor hum, 15 dB / 8 dB | 23 of 23 / 12 of 13 | 0 / 0 |
| Metal clanks, 10 dB | 14 of 17 | 0 |
| Three people talking, 20 dB / 12 dB | 7 of 8 / 13 of 17 | 0 / 0 |
| **All** | **83 of 93 (89%)** | **0** |

Of 204 other sentences, picked to be hard ("Chuck it", "Not done yet", "Next Tuesday"), 11 were taken for "check" or "done",
mostly "Dan", "Gone", "Read that" and "Chuck it". Each would cost one extra camera look. None became any other command.
Computer-made voices are clearer than people, so expect worse until this is measured at a real bench.

The recognizer often spells short words badly ("Canil." for "Cancel."), so a short utterance is also scored against each phrase on
the model's own probabilities (`assemvio/voice/match.py`). On the first batch that raised the commands it got right without letting other
speech in: commands scored within 8 of the best free spelling, other speech 16 or more away.

## Not done

English only. No wake word. Not tried yet on a real microphone, on Windows, or in a real shop.
