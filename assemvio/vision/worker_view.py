"""The worker's screen: one step, a picture of the connector, and one answer big enough to read at arm's length.

WorkerScreen is a Mentor observer (mentor._tell) and draws the window for mentor_view.run. It decides nothing: card()
turns the mentor's state into words, and every state has its own word and mark, so colour is never the only sign.
The setup view (mentor_view.render, key v) keeps the gate's details for whoever is aligning the camera.
"""
import time
from functools import lru_cache

import cv2
import numpy as np

from .. import hardware
from ..crosscheck import NOT_RECOGNISED, NOT_SEATED, disagreements
from ..geometry import board_to_image
from ..memory import RECHECK, REMEMBERED
from ..mentor import _cap, _terminal, unsure_slots
from ..unit_record import already_built
from ..voice.control import say_check

W, H = 1280, 720
PASS_S = 2.5   # how long "Right" stays up after a step passes, while the next step is already showing

# BGR
PAGE, CARD, INK, QUIET, LINE = (247, 248, 248), (255, 255, 255), (40, 32, 28), (120, 108, 100), (214, 208, 204)
GREEN, RED, AMBER, BLUE = (74, 140, 30), (44, 44, 200), (0, 128, 214), (190, 96, 24)
PURPLE = (160, 50, 120)   # a lead said so, not the camera
WIRE = {"red": (52, 52, 214), "blue": (200, 104, 30), "yellow": (40, 200, 240), "green": (80, 160, 50),
        "orange": (20, 130, 250), "black": (30, 30, 30), "white": (238, 238, 238), "brown": (40, 75, 120),
        "purple": (170, 60, 130), "grey": (150, 150, 150)}

# View.reason (mentor.ViewGate) up to its bracket -> what the worker can do about it
WAITING = {
    "settling": "Hold still for a moment.",
    "hand in view": "Move your hands out of the picture.",
    "terminal block not found": "The camera can't find the connector. Is it on the sheet?",
    "block ends not sure": "The camera can't see the whole connector. Clear the space around it.",
    "camera zoomed out: fix zoom": "The camera is zoomed out. Ask for help with setup.",
}


@lru_cache(maxsize=1)
def _font():
    return cv2.FontFace("sans")   # built into OpenCV 5


def _width(text, size, weight):
    return cv2.getTextSize((W, H), text, (0, 0), _font(), size, weight)[2]


def _text(img, text, xy, size, color=INK, weight=400, align="left"):
    x, y = xy
    if align != "left":
        w = _width(text, size, weight)
        x -= w if align == "right" else w // 2
    cv2.putText(img, text, (int(x), int(y)), color, _font(), size, weight)


@lru_cache(maxsize=256)
def _fit(text, width, size, weight, lines, smallest=18):
    """(size, wrapped lines): the text wrapped to width, shrunk until it takes at most that many lines. Text that
    still doesn't fit at the smallest size is cut with '...'."""
    while True:
        out = [""]
        for word in text.split():
            trial = f"{out[-1]} {word}".strip()
            if not out[-1] or _width(trial, size, weight) <= width:
                out[-1] = trial
            else:
                out.append(word)
        if len(out) <= lines and all(_width(o, size, weight) <= width for o in out):
            return size, tuple(out)
        if size <= smallest:
            out = out[:lines]
            while out[-1] and _width(out[-1] + "...", size, weight) > width:
                out[-1] = out[-1][:-1]
            return size, tuple(out[:-1]) + (out[-1] + "...",)
        size = max(smallest, size - 2)


def _block(img, text, xy, width, size, color=INK, weight=400, lines=2):
    """Wrapped text from its first baseline; returns the y under the last line."""
    size, out = _fit(text, width, size, weight, lines)
    x, y = xy
    for line in out:
        _text(img, line, (x, y), size, color, weight)
        y += round(size * 1.35)
    return y


def _panel(img, x0, y0, x1, y1, fill, edge=None, thick=1):
    cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1)
    if edge is not None:
        cv2.rectangle(img, (x0, y0), (x1, y1), edge, thick, cv2.LINE_AA)


def _tint(color, amount=0.10):
    return tuple(round(255 + (c - 255) * amount) for c in color)


def _inside(img, picture, x0, y0, x1, y1):
    """picture scaled to fit inside the box and centred."""
    h, w = picture.shape[:2]
    if not h or not w:
        return
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
    s = min((x1 - x0) / w, (y1 - y0) / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    x, y = x0 + (x1 - x0 - nw) // 2, y0 + (y1 - y0 - nh) // 2
    img[y:y + nh, x:x + nw] = cv2.resize(picture, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def waiting_words(reason, dim=False):
    key = reason.split(" (")[0].lower()
    if key.startswith("markers"):
        return "A corner square is covered or out of view."
    words = WAITING.get(key, "The camera needs a clearer view.")
    return words + (" It is also too dark." if dim else "")


class WorkerScreen:
    def __init__(self, job, unit=lambda: "", clock=time.monotonic):
        """unit() -> the serial of the unit being built. Set mentor before the first draw."""
        self.job, self.unit, self.clock, self.mentor = job, unit, clock, None
        self.panel = None       # override.OverridePanel, when leads can settle a "not sure"
        self.led_steps, self.led_slots = set(), {}   # step ids and {slot: lead} that rest on a lead's word
        self.on = True
        self.voice = None       # voice/control.VoiceControl, when voice input is on
        self.passed = None      # (when, words) of the last step that passed
        self.already_built = False   # one look settled the whole unit (unit_record.ALREADY_BUILT)
        self.flipped = False    # the camera sees the sheet upside down: turn "Camera now" to match the picture

    def __call__(self, kind, **data):
        if kind == "plan":
            self.passed, self.already_built = None, False
            self.led_steps, self.led_slots = set(), {}
        elif kind == "done":
            ids = [s.id for s in data["steps"]]
            self.already_built = self.already_built or already_built(data["steps"], self.mentor.plan.steps)
            steps = f"Step {ids[0]}" if len(ids) == 1 else f"Steps {ids[0]} to {ids[-1]}"
            how = {"worker": "confirmed", "lead": f"approved by {', '.join(sorted(set(data['taken'].values())))}"}
            self.passed = (self.clock(), f"{steps} {how.get(data['how'], 'checked')}.", data["how"])
            if data["how"] != "worker":   # a look settles every wire so far, so the last one says what still rests on a lead
                self.led_slots = data["taken"]
            if data["how"] == "lead":
                self.led_steps.update(ids)

    def toggle(self):
        self.on = not self.on

    # ---------------------------------------------------------------- what to say

    def card(self, view):
        """_card's answer; while the microphone is listening, "press N" reads as what to say."""
        state, title, detail = self._card(view)
        return state, title, say_check(detail) if self.voice is not None and self.voice.listening else detail

    def _card(self, view):
        """(state, title, detail) for the answer card. state is one of lost, done, again, checking, waiting,
        wrong, missing, unsure, pin, decide, sent_back, pass, approved, confirm, ready."""
        m = self.mentor
        if view.reason.startswith("camera lost"):
            return "lost", "Camera lost", "Reconnecting. Check the camera cable."
        if self.panel is not None and self.panel.active:
            p = self.panel
            if p.stage == "pin":
                return "pin", "Lead's PIN", p.note or "Type it, then press Enter."
            loose = p.verdict is not None and NOT_SEATED in p.verdict.reason
            return "decide", p.lead, "Look at the connector, not the screen. Is it as listed on the left" + (
                " and pushed fully in?" if loose else "?")
        if m.done and self.already_built:
            return "again", "Already built?", "Every wire was in at the first check. Same unit? Swap it, press U."
        if m.done and (self.led_steps or self.led_slots):
            return "led", "Unit finished", "With a lead's approval. Swap in the next unit first, then press U."
        if m.done:
            return "done", "Unit finished", "Swap in the next unit first, then press U."
        if m.pending is not None or m.voting is not None or (m.wanted and view.ready):
            again = m.voting is not None
            return "checking", "Checking again" if again else "Checking", "Keep your hands clear."
        if m.wanted:
            return "waiting", "Waiting to check", waiting_words(view.reason, view.dim)
        if m.rejected is not None:
            lead, slots = m.rejected
            where = ", ".join(s[1:] for s in slots)
            return "sent_back", "Fix it", f"{lead} found terminal{'s' * (len(slots) > 1)} {where} wrong. Fix it, press N."
        v = m.last
        if v is not None and v.state == "FAIL":
            return "wrong", "Wrong", m.say(m.step, v)
        if v is not None and v.state == "INCOMPLETE":
            return "missing", "Wire missing", m.say(m.step, v)
        if v is not None and v.state in ("UNSURE", "UNKNOWN", "VERIFYING"):
            lead = " Still not sure? Get a lead." if self.panel is not None and m.unsure() else ""
            if NOT_SEATED in v.reason:   # the same words as the voice: there is nothing to straighten
                return "unsure", "Not pushed in", f"{m.say(m.step, v)} Then press N.{lead}"
            if NOT_RECOGNISED in v.reason:
                return "unsure", "Unknown wire", f"{m.say(m.step, v)} Is it the right one? Fix it, then press N.{lead}"
            slots = unsure_slots(v.reason)
            return "unsure", "Not sure", f"{self._why_unsure(slots)} Look closely, straighten the wire, press N.{lead}"
        if m.status == "block ends not sure":
            return "unsure", "Not sure", "Can't find the holes. Clear around the connector, press N."
        if m.status == "check failed":
            return "unsure", "Not checked", "Something went wrong during the check. Press N to try again."
        if self.passed is not None and self.clock() - self.passed[0] < PASS_S:
            return ("approved", "Approved", self.passed[1]) if self.passed[2] == "lead" else ("pass", "Right", self.passed[1])
        if m.step.verification == "human":
            return "confirm", "Your check", "The camera can't check this step. Press C when you have done it."
        return "ready", "Your turn", "Press N when it is in."

    def _why_unsure(self, slots):
        """The first terminal it can't read, with what was known about it before."""
        if not slots:
            return "Can't read the wires."
        slot, m = slots[0], self.mentor
        wire = m.memory.wires.get(slot)
        if slot in m.ended:
            return f"{_cap(_terminal(slot))} may have changed since {m.ended[slot][0]} approved it."
        if wire is not None and wire.now == RECHECK:
            return f"{_cap(_terminal(slot))} changed since step {wire.last['step']}."
        if wire is not None and wire.now == REMEMBERED:
            return f"Can't read {_terminal(slot)} now. It was right at step {wire.last['step']}."
        return f"Can't read {_terminal(slot)}."

    def marks(self, state):
        """{slot: (mark, colour name or None)} for the connector picture. mark: placed, target, wrong, unsure, led."""
        m, out = self.mentor, {}
        last = len(m.plan.steps) - 1 if m.done else m.k - 1   # done may have jumped past m.k
        for slot, p in (m.plan.expected_after(last) if last >= 0 else {}).items():
            out[slot] = ("led" if slot in self.led_slots else "placed", p.part.split()[0])
        if m.done:
            return out
        for slot, p in m.step.place.items():
            out[slot] = ("target", p.part.split()[0])
        if state in ("wrong", "missing"):
            if m.last_look is not None:   # a hole the two checks split on is not shown as settled
                out.update({slot: ("unsure", None) for slot in disagreements(m.last_look.shape, m.last_look.colour)})
            for e in m.last.errors:
                out[e["slot"]] = ("wrong", (e["observed"] or "").split()[0] if e["observed"] else None)
        elif state in ("pin", "decide"):
            out.update({slot: ("unsure", None) for slot in self.panel.slots})
        elif state == "sent_back":
            out.update({slot: ("wrong", None) for slot in m.rejected[1]})
        elif state == "unsure" and m.last is not None:
            for slot in unsure_slots(m.last.reason):
                out[slot] = ("unsure", None)
        return out

    # ---------------------------------------------------------------- drawing

    def draw(self, frame, view, typing=None):
        m = self.mentor
        img = np.full((H, W, 3), PAGE, np.uint8)
        state, title, detail = self.card(view)
        self._see_direction(view)
        self._header(img)
        words = "All steps are done." if m.done else m.step.instruction or m.say(m.step)
        if state in ("pin", "decide"):
            words = "Should be: " + ", ".join(f"terminal {s[1:]} {p.part if p else 'empty'}"
                                              for s, p in self.panel.slots.items()) + "."
        _block(img, words, (40, 142), 760, 46, weight=700, lines=3)
        self._connector(img, self.marks(state), 40, 330, 800, 560)
        self._progress(img, state)
        self._answer(img, state, title, detail)
        self._picture(img, frame, state)
        self._footer(img, state, typing)
        return img

    def _see_direction(self, view):
        if view.pose is not None and view.H_board2img is not None and self.on:
            pose = view.pose
            ends = board_to_image(np.array([pose.p0, pose.p0 + pose.length_mm * pose.u]), view.H_board2img).reshape(-1, 2)
            if abs(ends[1][0] - ends[0][0]) > abs(ends[1][1] - ends[0][1]):   # lying across the picture
                self.flipped = bool(ends[1][0] < ends[0][0])

    def _header(self, img):
        m = self.mentor
        _panel(img, 0, 0, W, 68, INK)
        size, job = _fit(self.job, 540, 26, 700, 1)
        _text(img, job[0], (40, 44), size, CARD, 700)
        _text(img, f"Unit {self.unit()}" if self.unit() else "", (800, 43), 24, CARD, 400, "center")
        n = len(m.plan.steps)
        _text(img, f"{n} of {n} done" if m.done else f"Step {m.k + 1} of {n}", (W - 40, 43), 24, CARD, 400, "right")

    def _connector(self, img, marks, x0, y0, x1, y1):
        _panel(img, x0, y0, x1, y1, CARD, LINE, 2)
        names = hardware.TERMINALS   # 1 on the left, as the sheet reads and as "What the camera saw" shows it
        pitch = (x1 - x0) / len(names)
        r = int(min(42, pitch * 0.36))
        cy = (y0 + y1) // 2 + 8
        targets = () if self.mentor.done else self.mentor.step.place
        for i, slot in enumerate(names):
            cx = int(x0 + pitch * (i + 0.5))
            mark, colour = marks.get(slot, (None, None))
            fill = WIRE.get(colour, QUIET)
            if mark in ("placed", "led"):
                cv2.circle(img, (cx, cy), r, fill, -1, cv2.LINE_AA)
                if mark == "led":   # L: a lead's word, not the camera's
                    cv2.circle(img, (cx, cy), r, PURPLE, 8, cv2.LINE_AA)
                    _text(img, "L", (cx, cy + r * 0.4), int(r * 1.1), CARD, 800, "center")
            elif mark == "target":
                cv2.circle(img, (cx, cy), r, _tint(fill, 0.25), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), r, fill, 6, cv2.LINE_AA)
            elif mark == "wrong":
                cv2.circle(img, (cx, cy), r, _tint(RED, 0.15), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), r, RED, 4, cv2.LINE_AA)
                d = int(r * 0.45)
                cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), RED, 8, cv2.LINE_AA)
                cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), RED, 8, cv2.LINE_AA)
            elif mark == "unsure":
                cv2.circle(img, (cx, cy), r, _tint(AMBER, 0.2), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), r, AMBER, 6, cv2.LINE_AA)
                _text(img, "?", (cx, cy + r * 0.45), int(r * 1.3), INK, 700, "center")
            else:
                cv2.circle(img, (cx, cy), r, LINE, 3, cv2.LINE_AA)
            if slot in targets:   # stays when the hole itself shows wrong or not sure
                tip = cy - r - 12
                cv2.fillPoly(img, [np.array([[cx - 15, tip - 22], [cx + 15, tip - 22], [cx, tip]])], INK, cv2.LINE_AA)
            _text(img, slot[1:], (cx, y1 - 22), 28, INK if mark else QUIET, 700 if mark else 400, "center")

    def _progress(self, img, state):
        m, n = self.mentor, len(self.mentor.plan.steps)
        gap = 8 if n <= 30 else 2
        w = (760 - gap * (n - 1)) / n
        now = {"wrong": RED, "missing": RED, "sent_back": RED, "unsure": AMBER, "pin": PURPLE, "decide": PURPLE}.get(state, BLUE)
        for i in range(n):
            x = 40 + i * (w + gap)
            color = (PURPLE if m.plan.steps[i].id in self.led_steps else GREEN) if m.done or i < m.k else now if i == m.k else LINE
            cv2.rectangle(img, (int(x), 590), (int(x + w), 604), color, -1)

    def _answer(self, img, state, title, detail):
        color = {"wrong": RED, "missing": RED, "sent_back": RED, "pin": PURPLE, "decide": PURPLE, "approved": PURPLE,
                 "led": PURPLE, "unsure": AMBER, "again": AMBER, "lost": RED, "pass": GREEN, "done": GREEN,
                 "checking": BLUE, "waiting": BLUE}.get(state)
        x0, y0, x1, y1 = 840, 96, W - 40, 326
        _panel(img, x0, y0, x1, y1, _tint(color) if color else CARD, color or LINE, 4 if color else 2)
        self._mark(img, state, (x0 + 48, y0 + 56), color or QUIET)
        size, words = _fit(title, x1 - x0 - 120, 42, 800, 1)
        _text(img, words[0], (x0 + 96, y0 + 71), size, INK, 800)
        if state == "pin" and self.panel.pin:
            detail = "* " * len(self.panel.pin)
        _block(img, detail, (x0 + 28, y0 + 126), x1 - x0 - 56, 25, lines=3)

    def _mark(self, img, state, c, color):
        x, y = c
        if state in ("pass", "done", "approved", "led"):
            cv2.polylines(img, [np.array([[x - 20, y], [x - 6, y + 14], [x + 20, y - 16]])], False, color, 9, cv2.LINE_AA)
        elif state in ("wrong", "missing", "lost", "sent_back"):
            cv2.line(img, (x - 16, y - 16), (x + 16, y + 16), color, 9, cv2.LINE_AA)
            cv2.line(img, (x - 16, y + 16), (x + 16, y - 16), color, 9, cv2.LINE_AA)
        elif state in ("unsure", "again", "pin", "decide"):
            cv2.circle(img, c, 26, color, 5, cv2.LINE_AA)
            _text(img, "?", (x, y + 13), 36, INK, 800, "center")
        elif state in ("checking", "waiting"):
            for dx in (-18, 0, 18):
                cv2.circle(img, (x + dx, y), 6, color, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(img, [np.array([[x - 12, y - 18], [x + 18, y], [x - 12, y + 18]])], color, cv2.LINE_AA)

    def _picture(self, img, frame, state):
        """What the camera saw at the check when there is a problem to look at; the live camera otherwise."""
        x0, y0, x1, y1 = 840, 346, W - 40, 604
        look = self.mentor.last_look
        seen = state in ("wrong", "missing", "unsure", "pin", "decide") and look is not None and look.crop is not None
        _panel(img, x0, y0, x1, y1, (232, 230, 228), LINE, 2)
        now = cv2.rotate(frame, cv2.ROTATE_180) if self.flipped and not seen else frame
        _inside(img, look.crop if seen else now, x0 + 4, y0 + 34, x1 - 4, y1 - 4)
        _text(img, "What the camera saw" if seen else "Camera now", (x0 + 12, y0 + 24), 17, INK, 600)

    def _footer(self, img, state, typing):
        _panel(img, 0, 632, W, H, CARD, LINE)
        if typing is not None:
            tail = typing
            while tail and _width(f"Ask: {tail}_", 26, 400) > W - 460:
                tail = tail[1:]
            _text(img, f"Ask: {tail}_", (40, 685), 26)
            _text(img, "Enter to ask, Esc to cancel", (W - 40, 684), 20, QUIET, 400, "right")
            return
        others = (("R", "Say it again"), ("?", "Ask"), ("V", "Setup view"), ("Q", "Quit"))
        if state == "pin":
            main, others = ("Enter", "Use this PIN"), (("Esc", "Leave"),)
        elif state == "decide":
            main, others = ("Y", "It is right"), (("X", "It is wrong"), ("Esc", "Leave"))
        elif self.mentor.done:
            main = ("U", "Next unit")
        elif self.mentor.step.verification == "human":
            main = ("C", "I did it")
        else:
            main = ("N", "Check it")
            if state == "unsure" and self.panel is not None and self.mentor.unsure():
                others = (("O", "Lead"),) + others
        x = 40
        for i, (key, words) in enumerate((main, *others)):
            strong = i == 0
            wide = max(40, _width(key, 24, 700) + 20)
            _panel(img, x, 656, x + wide, 696, INK if strong else CARD, INK if strong else QUIET, 2)
            _text(img, key, (x + wide // 2, 685), 24, CARD if strong else INK, 700, "center")
            _text(img, words, (x + wide + 12, 684), 22, INK if strong else QUIET, 700 if strong else 400)
            x += wide + 12 + _width(words, 22, 700 if strong else 400) + 44
        if self.voice is not None:
            size, words = _fit(self.voice.status(), W - 40 - x - 24, 22, 700, 1)
            cv2.circle(img, (x + 6, 677), 7, GREEN if self.voice.listening else QUIET, -1, cv2.LINE_AA)
            _text(img, words[0], (x + 24, 684), size, INK, 700)
