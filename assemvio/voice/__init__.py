"""assemvio.voice: what Assemvio says, and with --voice what it hears (docs/VOICE.md).

    from assemvio import voice
    voice.speak("Next, slot three.")   # pyttsx3; assemvio.tts_piper.speak is the Piper voice in front of it

Out: tts.py says a line and mutes the mic meanwhile (mic_state.py); cue.py plays the short tick during a check.
In: ears.py (microphone to text, with models.py and match.py), commands.py (text to command), control.py (command to action).
"""
from .tts import speak

__all__ = ["speak"]
