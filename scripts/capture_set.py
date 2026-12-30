"""Collect labelled photos of the wired block: it says which layout to build, you build it and press SPACE.

    python scripts/capture_set.py [--cam 1] [--count 30] [--out frames/set_<date>]

The truth is the layout asked for, written to truth.json (same format as test_photos/). The checker is never run
or shown here, so it can't influence the labels. FRAMES photos are taken per layout; they are of one still scene,
so split fit and test by layout (the number before the "_"), never by photo.
Keys: SPACE save, S skip, B back one, Q quit. Run it again with the same --out to carry on where you stopped.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/capture_set.py` finds the package

COLOURS = ("red", "blue", "yellow", "green")
BGR = {"red": (60, 40, 220), "blue": (220, 100, 30), "yellow": (40, 210, 240), "green": (90, 150, 30),
       "orange": (20, 130, 250), "black": (0, 0, 0), "grey": (150, 150, 150), "white": (255, 255, 255),
       "brown": (40, 75, 120), "purple": (170, 60, 130)}   # every colour --colours takes
FRAMES, GAP_S, HANDS_OFF_S = 5, 0.4, 3.0


def layouts(count, holes, seed=1, focus=(), avoid=(), colours=COLOURS):
    """count different {terminal: colour}, each one wire away from the last (added, moved or taken out), going for
    the colour-and-hole pairs asked for least so far. Same arguments, same list.
    focus: colours that are in every layout and move first; every fourth change goes to another colour.
    colours: the wires to place, one of each; new colours are taught by photographing them (docs/NEW_COLOURS.md).
    avoid: layouts already photographed, never asked for again."""
    if avoid:   # many orders, those free of old layouts, then the one whose least-seen colour is seen most
        tries = [_layouts(count, holes, seed + k, focus, colours, anywhere=True) for k in range(1, 2000)]
        fresh = [t for t in tries if not any(s in avoid for s in t)]
        if not fresh:
            raise SystemExit("no list without old layouts found: ask for fewer with --count")
        holes_seen = lambda out, c: len({t for s in out for t, k in s.items() if k == c})
        times_seen = lambda out, c: sum(c in s.values() for s in out)
        return max(fresh, key=lambda out: (min(holes_seen(out, c) for c in colours),
                                              min(times_seen(out, c) for c in colours)))
    if focus:   # a hole can be taken when its turn comes, so try some orders and keep the one that covers most
        tries = [_layouts(count, holes, seed + k, focus, colours) for k in range(100)]
        return max(tries, key=lambda out: (len({(t, c) for s in out for t, c in s.items() if c in focus}),
                                             len({c for s in out for c in s.values()})))
    return _layouts(count, holes, seed, focus, colours)


def _layouts(count, holes, seed, focus, colours=COLOURS, anywhere=False):
    rng, slots = random.Random(seed), [f"T{i}" for i in range(1, holes + 1)]
    now, out, used = {"red": "T2"}, [], {}          # colour -> terminal
    if focus:
        now = {c: slots[2 * i] for i, c in enumerate(focus)}
    if anywhere:   # a random first layout: the usual one has been photographed before
        now = dict(zip(focus or rng.sample(colours, 1), rng.sample(slots, len(focus) or 1)))
    while True:
        out.append({t: c for c, t in sorted(now.items(), key=lambda x: x[1])})
        for pair in now.items():
            used[pair] = used.get(pair, 0) + 1
        if len(out) == count:
            return out
        options = []
        for c in colours:
            for t in [None, *slots]:
                new = {k: v for k, v in now.items() if k != c}
                if focus and ((c in focus) == (len(out) % 4 == 0) or (t is None and c in focus)):
                    continue
                if t == now.get(c) or t in new.values() or (t is None and len(new) < 1):
                    continue
                if t is not None:
                    new[c] = t
                if len(new) >= holes and len(now) < holes:   # always a hole free, or nothing could move next
                    continue
                if {v: k for k, v in new.items()} in out:
                    continue
                # a wire going out covers no new pair, so it is chosen only now and then
                options.append((used.get((c, t), 0) if t else rng.choice((1, 9, 9)), rng.random(), new))
        now = min(options, key=lambda o: o[:2])[2]


def marker_note(at, first):
    """What to fix before a photo counts, or None. All four corner markers at the first layout, so the paper is placed
    right; three later, as in the live check, because a wire may cover one. at: {marker id: its (x, y) in the picture}."""
    missing = sorted({0, 1, 2, 3} - set(at))
    if len(missing) <= (0 if first else 1):
        return None
    if len(missing) > 1:
        return f"Only {4 - len(missing)} of 4 corner markers show: move the paper"
    m = missing[0]   # ids run round the page, so the fourth corner follows from the other three
    x, y = (at[(m + 1) % 4][k] + at[(m + 3) % 4][k] - at[(m + 2) % 4][k] for k in (0, 1))
    mid = [sum(p[k] for p in at.values()) / 3 for k in (0, 1)]
    corner = f"{'top' if y < mid[1] else 'bottom'} {'left' if x < mid[0] else 'right'}"
    return f"The {corner} marker is cut off or covered: move the paper"


def record(folder, number, layout, names):
    """Add these photos, with the layout as their truth, to folder/truth.json."""
    path = folder / "truth.json"
    truth = json.loads(path.read_text()) if path.exists() else {}
    truth.update({n: {t: f"{c} wire" for t, c in layout.items()} for n in names})
    path.write_text(json.dumps(truth, indent=1) + "\n")


def draw(frame, number, count, layout, holes, note):
    import cv2
    import numpy as np
    view = cv2.resize(frame, (1120, 630))
    bar = np.full((230, 1120, 3), 35, np.uint8)
    say = lambda s, x, y, size=0.7, colour=(255, 255, 255): cv2.putText(bar, s, (x, y), 0, size, colour, 2, cv2.LINE_AA)
    say(f"Layout {number} of {count}", 20, 40, 0.9)
    say(note, 330, 40, 0.8, (90, 230, 255))
    for i in range(1, holes + 1):
        x, c = 60 + (i - 1) * 175, layout.get(f"T{i}")
        cv2.rectangle(bar, (x, 65), (x + 140, 115), (95, 140, 60), -1)
        say(f"hole {i}", x + 25, 98)
        if c:
            cv2.line(bar, (x + 70, 117), (x + 70, 165), BGR[c], 12)
        say(c or "empty", x + 30, 192, 0.7, BGR[c] if c else (130, 130, 130))
    say("SPACE save    S skip    B back    Q quit        hole 1 = the HOLE 1 THIS END side", 20, 220, 0.55)
    return np.vstack([bar, view])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="capture_set.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--focus", default="", help="colours to put in every layout, such as green,blue")
    ap.add_argument("--colours", default=",".join(COLOURS), help=f"the wires you have, from {', '.join(BGR)}")
    ap.add_argument("--avoid", type=Path, nargs="*", default=[], help="earlier sets whose layouts must not come back")
    ap.add_argument("--out", default=str(ROOT / "frames" / time.strftime("set_%Y%m%d")))
    args = ap.parse_args(argv)
    split = lambda s: tuple(c.strip() for c in s.split(",") if c.strip())
    colours, focus = split(args.colours), split(args.focus)
    if unknown := [c for c in colours if c not in BGR] or [c for c in focus if c not in colours]:
        ap.error(f"{', '.join(unknown)}: --colours takes {', '.join(BGR)}, and --focus only colours in --colours")
    import cv2
    from assemvio import hardware
    from assemvio.camera import open_camera
    from assemvio.vision.rig import _find_markers, _gray
    holes, out = len(hardware.TERMINALS), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    old = [{t: part.split()[0] for t, part in s.items()} for folder in args.avoid
           for f in (folder / "truth.json", folder / "truth_corrected.json") if f.exists()
           for s in json.loads(f.read_text()).values()]
    todo = layouts(args.count, holes, focus=focus, avoid=old, colours=colours)
    done = lambda i: (out / f"{i + 1:02d}_{FRAMES - 1}.png").exists()
    i = next((k for k in range(len(todo)) if not done(k)), len(todo))
    cap, win = open_camera(args.cam), "Assemvio: build this layout"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    start, names, said = None, [], "Take every other wire out. Build this, press SPACE"
    first, looks, fix = i, 0, "Looking for the corner markers"
    try:
        while i < len(todo):
            ok, frame = cap.read()
            if not ok:
                print("camera stopped delivering frames")
                return 1
            now = time.monotonic()
            if looks % 8 == 0 and not names:   # a few times a second is plenty
                at = {m: tuple(c.mean(axis=0)) for m, c in _find_markers(_gray(frame)).items() if m in range(4)}
                fix = marker_note(at, first=i == first)
            looks += 1
            if start is not None and not names and now >= start and fix:
                start, said = None, "Not saved. Press SPACE again"
            note = (fix or said) if start is None or now >= start else f"Hands off... {int(start - now) + 1}"
            if start is not None and now >= start + len(names) * GAP_S:
                names.append(f"{i + 1:02d}_{len(names)}.png")
                cv2.imwrite(str(out / names[-1]), frame)
                note = "Saving, hold still"
                if len(names) == FRAMES:
                    record(out, i + 1, todo[i], names)
                    print(f"saved layout {i + 1}: {todo[i]}", flush=True)
                    start, names, i = None, [], i + 1
                    said = "Saved. Change one wire, then press SPACE"
                    continue
            cv2.imshow(win, draw(frame, i + 1, len(todo), todo[i], holes, note))
            key = cv2.waitKey(1) & 255
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if start is None and key == ord(" ") and not fix:
                start = now + HANDS_OFF_S
            elif start is None and key == ord("s"):
                i, said = i + 1, "Skipped. Build this one, then press SPACE"
            elif start is None and key == ord("b") and i:
                i, said = i - 1, "Back one: SPACE takes it again"
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"{sum(done(k) for k in range(len(todo)))} of {len(todo)} layouts saved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
