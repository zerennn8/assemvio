"""The mentor demo's window: drawing and the key/frame loop (used by scripts/mentor_demo.py).

Moved verbatim from scripts/ in the Assemvio rename; bodies unchanged."""
import logging
from pathlib import Path
import cv2
import numpy as np
from assemvio import hardware
from assemvio.events import log_event
from assemvio.geometry import board_to_image
from assemvio.perf import TIMINGS

ROOT = Path(__file__).resolve().parents[2]


DEFAULT_PLAN = ROOT / "config" / "plan_demo.json"
SHOW_W = 960
log = logging.getLogger("assemvio.mentor")


def draw_block(out, view, block, scale):
    """The detected block body (outline) and T1..Tn at each hole, projected into the shown frame: green when
    the block's ends held up, red with "holes not sure" when they didn't. So a shifted numbering is visible
    before n is pressed (builder, Oct 29). The pose is the gate's (2 px/mm): it may sit ~1 mm off the check's."""
    pose, H_board2img = view.pose, view.H_board2img
    px = lambda pts: np.round(board_to_image(np.asarray(pts, np.float64), H_board2img).reshape(-1, 2) * scale).astype(np.int32)
    color = (0, 220, 0) if pose.ok else (0, 0, 255)
    L, D = pose.length_mm, pose.depth_mm
    body = [pose.p0, pose.p0 + L * pose.u, pose.p0 + L * pose.u - D * pose.n, pose.p0 - D * pose.n]
    cv2.polylines(out, [px(body)], True, color, 1, cv2.LINE_AA)
    for i, name in enumerate(hardware.TERMINALS, 1):
        c = pose.hole_center(i, block)
        (a, b), (lx, ly) = px([c, c + 2 * pose.n]), px([c + 4 * pose.n])[0]
        cv2.line(out, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(out, name, (lx - tw // 2, ly + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if not pose.ok:
        x, y = px([pose.p0 - (D + 3) * pose.n])[0]
        cv2.putText(out, "holes not sure", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def render(frame, view, mentor, status, typing=None, block=None, prompt="Q", plan_lines=None, question=None,
           heard=None):
    """The frame at SHOW_W wide with the block's hole labels, and lines on top: the step, the gate, the budget,
    and the question (prompt "Q") or narration being typed. plan_lines: a just-learned plan, drawn big.
    question: what learn mode is asking the expert about an UNSURE terminal; they type the answer."""
    scale = SHOW_W / frame.shape[1]
    out = cv2.resize(frame, (SHOW_W, max(1, round(frame.shape[0] * scale))))
    if block is not None and view.pose is not None and view.H_board2img is not None:
        draw_block(out, view, block, scale)
    lines = [mentor.status, f"view: {view.reason}" + ("   Light too dim" if getattr(view, "dim", False) else "")
             + (f"   zoom {view.px_per_mm:.1f} px/mm" if getattr(view, "px_per_mm", None) is not None else ""),
             f"{status()}   n = check   c = confirm   r = repeat   ? = ask   L = learn   q = quit"]
    if question:
        lines.append(question)
    if heard:   # the last transcript and what became of it, small, so a missed or wrong command is visible
        cv2.putText(out, heard, (10, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                    cv2.LINE_AA)
    if typing is not None:
        enter = {"Q": "ask", "Answer": "answer"}.get(prompt, "learn")
        lines.append(f"{prompt}: {typing}_   (Enter = {enter}, Esc = cancel)")
    cv2.rectangle(out, (0, 0), (SHOW_W, 26 * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        color = (0, 255, 0) if i == 1 and view.ready else (0, 255, 255) if i == 3 or text == question else (255, 255, 255)
        cv2.putText(out, text, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    draw_message(out, getattr(mentor, "message", ""))
    if plan_lines:
        draw_plan(out, plan_lines)
    return out


PLAN_SCALE, PLAN_THICK = 1.0, 2


def draw_plan(out, lines):
    """A learned plan, one line per step, big on a black panel in the middle; shrunk only to fit the width."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    widest = max(cv2.getTextSize(t, font, PLAN_SCALE, PLAN_THICK)[0][0] for t in lines)
    scale = min(PLAN_SCALE, PLAN_SCALE * (out.shape[1] - 40) / max(widest, 1))
    line_h = cv2.getTextSize("Ag", font, scale, PLAN_THICK)[0][1] + 18
    top = max(0, (out.shape[0] - line_h * len(lines)) // 2 - 10)
    cv2.rectangle(out, (0, top), (out.shape[1], min(out.shape[0], top + line_h * len(lines) + 20)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (20, top + line_h * (i + 1)), font, scale, (255, 255, 255), PLAN_THICK, cv2.LINE_AA)


MSG_SCALE, MSG_THICK = 1.4, 3   # ~30 px tall caps at SHOW_W: readable from arm's length, unlike the 0.6 status


def draw_message(out, text):
    """The last words said, big, white on a black band across the bottom, word-wrapped to the window."""
    if not text:
        return
    font, lines = cv2.FONT_HERSHEY_SIMPLEX, [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if cv2.getTextSize(trial, font, MSG_SCALE, MSG_THICK)[0][0] <= out.shape[1] - 20 or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    line_h = cv2.getTextSize("Ag", font, MSG_SCALE, MSG_THICK)[0][1] + 20
    top = out.shape[0] - line_h * len(lines) - 10
    cv2.rectangle(out, (0, top), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, top + line_h * (i + 1) - 10), font, MSG_SCALE, (255, 255, 255), MSG_THICK,
                    cv2.LINE_AA)


ENTER, ESC, BACKSPACE = (10, 13), 27, 8
NO_KEY = (-1, 255)   # cv2.waitKey(1) & 0xFF is 255 with no key; fakes return -1

def _step_id(mentor):
    """The current step's id, for tagging jobs; None for a mentor without a plan (tests' fakes)."""
    try:
        return mentor.step.id
    except AttributeError:
        return None


# Spoken commands press the same keys (voice/intents.py). There is no QUIT in the grammar yet; if one is
# added, it presses q like the rest.
VOICE_KEYS = {"CHECK": "n", "REPEAT": "r", "CONFIRM": "c", "QUIT": "q"}


def heard_keys(intent, transcript, typing, learning=False):
    """The keys one heard utterance presses, given what is being typed now. While a question, narration or
    answer is being typed, the transcript is text, like typed letters: a spoken "check" is not a command
    then. A key is an int; ("text", s) appends s to what is being typed, and is dropped if nothing is."""
    kind = getattr(intent.kind, "value", intent.kind)
    if kind == "DONE_TEACHING":   # ends the narration like Enter; anywhere else it is ignored (PL-2)
        return [ENTER[0]] if typing is not None and learning else []
    if typing is not None:   # learn narration (and a question or answer) takes the words, as it takes keys
        return [("text", transcript)]
    if kind in VOICE_KEYS:
        return [ord(VOICE_KEYS[kind])]
    if kind == "LEARN":   # L, then the words after "learn" start the narration; Enter still ends it
        return [ord("L"), ("text", intent.text)]
    if kind == "QUESTION":
        return [ord("?"), ("text", intent.text), ENTER[0]]
    return []


def heard_label(intent, transcript, keys, typing, scrub_ignored=False):
    """(status line, intent label, text to store) for one utterance. NONE, and a command that pressed nothing
    here (DONE_TEACHING outside narration), are "ignored"; while typing, words that went into the text are
    "text". With scrub_ignored (strict voice) an ignored utterance's words are never shown, logged or stored:
    only "(N words)" is."""
    kind = getattr(intent.kind, "value", intent.kind)
    if typing is not None and not (kind == "DONE_TEACHING" and keys):
        label = "text"
    else:
        label = kind if kind != "NONE" and keys else "ignored"
    if scrub_ignored and label == "ignored":
        return f"heard: ignored ({len(transcript.split())} words)", label, f"({len(transcript.split())} words)"
    return f'heard: "{transcript}" -> {label}', label, transcript


def _log_gate(prev, view):
    """Log the gate's state, with the zoom, whenever it changes. The countdown in "settling (0.4 s still)" is
    not a change, so the reason is compared up to its bracket. Returns the new state."""
    state = (bool(view.ready), bool(getattr(view, "zoomed_out", False)), view.reason.split(" (")[0])
    if state != prev:
        px = getattr(view, "px_per_mm", None)
        log.info("gate: %s (%s)  zoom %s", "clear" if view.ready else "not ready", view.reason,
                 "n/a" if px is None else f"{px:.2f} px/mm")
    return state


def run(cap, gate, mentor, show, key, status, on_typing=None, learner=None, jobs=None, voice=None, zoom=None, scrub_ignored=True):
    """Frame loop. Each frame is assessed and offered to the mentor, then shown; then one key is read.
    '?' (or '/') starts a typed question: printable keys are text (q and n too), Backspace deletes, Enter
    asks it (mentor.ask), Esc drops it. L / l (with a learner, assemvio/learn.py) takes the one learn look on
    this frame; if it is trusted, the narration is typed the same way and Enter hands it to learner.finish.
    With jobs, narration starts the instant L is pressed (P4b-1): while the look is pending every key but Esc
    is narration text, never a command; if the look comes back untrusted, the narration is dropped.
    Returns 0 on q / Esc (Esc while a job runs cancels it instead), 1 if the camera stops.

    jobs (assemvio/jobs.Worker, the mentor's too): learn's look and compile run on it, and each frame polls it
    first, so finished SAM / Spark / learn results are applied on this thread. Nothing here then waits on a job.

    voice (voice/bridge.VoiceBridge, optional): on a frame with no key pressed, the next heard utterance
    presses its keys (heard_keys), one per frame; a pressed key always goes first.

    zoom (zoomfix.ZoomRecovery, optional): told every frame whether the gate says zoomed out, it re-applies
    camera.json's zoom. Every change of the gate's state is logged with the px/mm."""
    commands = {ord("n"): "n", ord("r"): "r", ord("c"): "c"}
    typing = None   # the question or narration so far, or None when not typing
    learning = False   # what is being typed: the narration (True) or a question (False)
    t_frame = None
    answering = False   # typing the answer to a learn question about an UNSURE terminal
    learn_no = []   # a learn look the worker didn't trust: this loop ends the narration it started on L
    learn_pending = []   # a finish that stopped for an answer: this loop starts asking
    voiced = []   # keys the last heard utterance still has to press
    gate_state = None
    heard_line = None   # 'heard: "<text>" -> INTENT or ignored', drawn small on the status bar

    def looked(job):
        if job.error is not None or not job.result:
            learn_no.append(job)

    def finished(job):
        """The learner's finish came back (camera thread): ask the next question, or run the saved plan."""
        if job.error is None:
            use(job.result)

    def use(result):
        if getattr(result, "pending", False):
            learn_pending.append(result)
        elif getattr(result, "loaded", None) is not None and hasattr(mentor, "load_plan"):
            mentor.load_plan(result.loaded)

    def compile_now(text=None):
        """The learner's finish: on the worker's learn_compile lane if there is one, else here."""
        if jobs is not None:
            jobs.submit("learn_compile", lambda: learner.finish(text), step_id=_step_id(mentor), on_done=finished)
        else:
            use(learner.finish(text))
    while True:
        if t_frame is not None:   # "frame": all the loop did with the last frame, keys included; not the camera wait
            TIMINGS.add("frame", (TIMINGS.clock() - t_frame) * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            log.info("camera stopped delivering frames")
            return 1
        t_frame = TIMINGS.clock()
        if jobs is not None:
            jobs.poll(current_step=_step_id(mentor))
            if learn_no:
                learn_no.clear()
                if learning:   # the learner has said why; keys are commands again
                    typing, learning = None, False
        if learn_pending:
            learn_pending.clear()
            typing, learning, answering = "", False, True
        view = gate.assess(frame)
        gate_state = _log_gate(gate_state, view)
        if zoom is not None:
            zoom.update(getattr(view, "zoomed_out", False))
        mentor.frame(frame, view)   # blocks while it speaks and SAM runs
        if typing is not None and on_typing:
            on_typing(typing)
        with TIMINGS.timed("render"):
            show(render(frame, view, mentor, status, typing, block=getattr(gate, "block", None),
                        prompt="Narration" if learning else "Answer" if answering else "Q",
                        plan_lines=learner.showing if learner else None, heard=heard_line,
                        question=getattr(learner, "question", None) if answering else None))
        k = key()
        if k in NO_KEY and voice is not None:
            if not voiced:
                heard = voice.take()
                if heard is not None:
                    keys = heard_keys(*heard, typing, learning)
                    heard_line, label, stored = heard_label(heard[0], heard[1], keys, typing, scrub_ignored)
                    log.info("heard %s", heard_line[len("heard: "):])
                    log_event("key", _step_id(mentor), source="voice", text=stored, intent=label)
                    voiced.extend(keys)
            if voiced:
                k = voiced.pop(0)
        if isinstance(k, tuple):   # heard text: into whatever is being typed, else nowhere
            if typing is not None and k[1]:
                typing = f"{typing} {k[1]}" if typing.strip() else k[1]
            continue
        if typing is not None:
            if k in ENTER:
                if answering:
                    learner.answer(typing)   # refused (not red/blue/yellow/none): the same question stays
                    typing = ""
                    if learner.question is None:
                        answering = False
                        compile_now()
                        if learn_pending:   # no jobs: finish ran here and wants another answer
                            continue
                        typing = None
                    continue
                if learning:
                    text = typing
                    compile_now(text)   # blocks while the narration compiles, without jobs
                elif typing.strip():
                    mentor.ask(typing.strip())   # blocks while Spark answers and the answer is spoken
                typing, learning = None, False
            elif k == ESC:
                if not (learning or answering):   # ANSWER mode: the typed question is dropped
                    log_event("cancel", _step_id(mentor), what="ask")
                if learning and jobs is not None:
                    jobs.cancel_kinds(("learn_look",))   # the look, if still pending
                if learning or answering:
                    learner.cancel()
                typing, learning, answering = None, False, False
            elif k == BACKSPACE:
                typing = typing[:-1]
            elif 32 <= k <= 126:
                typing += chr(k)
            continue
        if k == ESC and jobs is not None and jobs.busy(("sam", "spark", "learn_look", "learn_compile")):
            mentor.cancel()   # Esc during a job cancels it (P4-3); Esc with nothing running quits
            if jobs.cancel_kinds(("learn_look", "learn_compile")) and learner is not None:
                learner.cancel()
            continue
        if k == ESC and getattr(mentor, "wanted", False) and hasattr(mentor, "cancel"):
            mentor.cancel()   # PL-1: an n press still waiting for a clear view; the next Esc quits
            continue
        if k in (ord("q"), ESC):
            return 0
        if k in (ord("?"), ord("/")):   # / is ? without shift
            typing, learning = "", False
        elif learner is not None and k in (ord("l"), ord("L")) and jobs is not None:
            if not jobs.busy(("learn_look", "learn_compile")) and not answering:
                still = frame.copy()
                jobs.submit("learn_look", lambda: learner.start(still, view), step_id=_step_id(mentor), on_done=looked)
                typing, learning = "", True   # now, not when the look lands: no key in between is a command
        elif learner is not None and k in (ord("l"), ord("L")):
            if learner.start(frame, view):   # blocks while SAM looks; speaks why if it can't be trusted
                typing, learning = "", True
        elif k in commands:
            mentor.key(commands[k])
