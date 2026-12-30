"""The lead's panel at the bench: O, then a PIN, then Y (it is right) or X (it is wrong). Esc leaves.

Opens only on a "not sure" (Mentor.unsure). The decision goes to Mentor.approve or Mentor.reject together with the verdict
the lead was shown, so nothing that happened since can be approved by mistake. Each PIN is good for one decision.
Only typed keys reach key(): no voice command may call it.
"""
import time

from . import leads as leads_file

ENTER, ESC, BACKSPACE = (10, 13), 27, 8
MAX_WRONG = 5       # wrong PINs in a row, then the panel stays shut for LOCK_S
LOCK_S = 60.0
IDLE_S = 60.0       # an open panel closes by itself: a lead who walked away must not leave it signed in


class OverridePanel:
    def __init__(self, mentor, leads, clock=time.monotonic):
        self.mentor, self.leads, self.clock = mentor, leads, clock
        self.stage = None        # None (closed), "pin" or "decide"
        self.pin, self.lead, self.note = "", None, ""
        self.verdict, self.slots = None, {}
        self._wrong, self._locked_until, self._touched = 0, float("-inf"), 0.0

    @property
    def active(self):
        """Open right now. Closes itself when idle, or when the "not sure" it was opened on is no longer the last word."""
        if self.stage is not None:
            if self.clock() - self._touched > IDLE_S:
                self.close()
            elif self.mentor.last is not self.verdict or not self.mentor.unsure():
                self.close()
        return self.stage is not None

    def close(self):
        self.stage, self.pin, self.lead, self.note, self.verdict, self.slots = None, "", None, "", None, {}

    def open(self):
        slots = self.mentor.unsure()
        if not slots:
            self.mentor._out("Nothing here for a lead to settle.")
        elif not self.leads:
            self.mentor._out("No leads are set up yet.")
        elif self.clock() < self._locked_until:
            self.mentor._out("Too many wrong PINs. Wait a minute.")
        else:
            self.close()
            self.stage, self.verdict, self.slots, self._touched = "pin", self.mentor.last, slots, self.clock()

    def key(self, k):
        """One typed key (cv2.waitKey & 0xFF) while active. Keys that mean nothing here do nothing."""
        if k in (-1, 255):
            return
        self._touched = self.clock()
        if k == ESC:
            self.close()
        elif self.stage == "pin":
            self._pin_key(k)
        elif self.stage == "decide" and k in (ord("y"), ord("Y")):
            lead, verdict = self.lead, self.verdict
            self.close()
            self.mentor.approve(lead, verdict)
        elif self.stage == "decide" and k in (ord("x"), ord("X")):
            lead, verdict = self.lead, self.verdict
            self.close()
            self.mentor.reject(lead, verdict)

    def _pin_key(self, k):
        if ord("0") <= k <= ord("9") and len(self.pin) < 8:
            self.pin, self.note = self.pin + chr(k), ""
        elif k == BACKSPACE:
            self.pin = self.pin[:-1]
        elif k in ENTER and self.pin:
            lead, self.pin = leads_file.who(self.pin, self.leads), ""
            if lead is not None:
                self.stage, self.lead, self.note, self._wrong = "decide", lead, "", 0
                return
            self._wrong += 1
            self.note = "That PIN is not a lead's."
            if self._wrong >= MAX_WRONG:
                self._wrong, self._locked_until = 0, self.clock() + LOCK_S
                self.close()
                self.mentor._out("Too many wrong PINs. Wait a minute.")
