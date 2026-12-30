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
its builds normally include espeak-ng (GPL-3.0), which is a problem for selling closed software. Piper, the voice that
talks, is GPL-3.0 already and still has to be replaced before that.

Written from scratch on Dec 30, 2026. The prototype removed in the Nov 4 authorship audit was not read or reused.

@@RESULTS@@
## Not done

English only. No wake word. Not tried yet on a real microphone, on Windows, or in a real shop.
