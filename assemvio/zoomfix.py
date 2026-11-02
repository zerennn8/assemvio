"""Win the zoom back: when the gate says the camera is zoomed out, re-apply camera.json's zoom.

Logitech auto-framing (or a driver reset) can undo the saved zoom mid-session. The loop calls update() every
frame with "is the gate tripped"; this re-applies the zoom at most once per REAPPLY_S, and after
MAX_FAILED re-applies that did not clear the gate it stops and says what to check. No model, no API.
"""
import time

REAPPLY_S = 5.0     # between re-applies; the zoom ramps for ~2-3 s (camera.ZOOM_SETTLE_S), so 5 s is a fair look
MAX_FAILED = 3      # re-applies that did not clear the gate before giving up
SAY_S = 10.0        # the give-up message is spoken at most this often
GIVE_UP = "Camera zoomed out: check Logi auto-framing"


class ZoomRecovery:
    def __init__(self, reapply, say, clock=time.monotonic):
        self.reapply, self.say, self.clock = reapply, say, clock
        self._reset()

    def _reset(self):
        self.attempts, self.failed, self.gave_up = 0, 0, False
        self.last_apply = self.last_say = None

    def update(self, zoomed_out):
        """Call once per frame. A re-apply is judged failed when the gate is still tripped REAPPLY_S after it."""
        if not zoomed_out:
            self._reset()
            return
        now = self.clock()
        if not self.gave_up and (self.last_apply is None or now - self.last_apply >= REAPPLY_S):
            if self.last_apply is not None:
                self.failed += 1
            if self.failed >= MAX_FAILED:
                self.gave_up = True
            else:
                self.attempts += 1
                self.last_apply = now
                self.reapply()
        if self.gave_up and (self.last_say is None or now - self.last_say >= SAY_S):
            self.last_say = now
            self.say(GIVE_UP)
