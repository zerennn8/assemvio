"""assemvio.voice: Assemvio's spoken output.

    from assemvio import voice
    voice.speak("Next, slot three.")   # pyttsx3; assemvio.tts_piper.speak is the Piper voice in front of it

tts.py says a line and mutes the mic meanwhile (mic_state.py); cue.py plays the short tick during a check.
Voice input (Muse Voice Transcribe) was removed from the submission on Nov 4: keys are the only control path.
"""

from .tts import speak

__all__ = ["speak"]
