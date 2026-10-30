"""VoiceBridge: Listener(on_intent) -> what the demo loop hears, without blocking the Listener's thread.

    ears = Worker(name="assemvio-voice")
    voice = VoiceBridge(ears)
    Listener(voice.on_intent).start()
    run(..., voice=voice)          # the loop takes what was heard when no key is pressed

on_intent only submits a job (Worker.submit never blocks); the job appends (Intent, transcript) to a deque
that the camera loop reads, so only that thread touches the mentor (jobs.py). The lane is the bridge's own,
not the SAM lane: "repeat" must not wait behind a 3 s SAM call. The loop turns each intent into the same
keys a worker would press (mentor_view.heard_keys), so voice and keys share every handler.
"""
import collections


class VoiceBridge:
    def __init__(self, lane):
        self.lane, self._heard = lane, collections.deque()   # deque append/popleft are thread-safe

    def on_intent(self, intent, transcript, t_monotonic):
        """The Listener's thread: one submit, returns at once."""
        self.lane.submit("voice", lambda: self._heard.append((intent, transcript)))

    def take(self):
        """The next (Intent, transcript) heard, oldest first, or None. Camera loop thread."""
        try:
            return self._heard.popleft()
        except IndexError:
            return None
