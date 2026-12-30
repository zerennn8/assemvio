"""Fit the Bayesian wire model (assemvio/bayes.py) on labelled photos, and test it on layouts it was not fitted on.

    $env:ASSEMVIO_BLOCK = "terminal_block_6.json"
    python scripts/fit_wire_model.py frames/set_20261229 [more sets] [--out config/wire_model_6.json]
    python scripts/fit_wire_model.py frames/new_set --score config/wire_model_6.json   (before training on it)

The folder is scripts/capture_set.py's: NN_i.png and truth.json, or truth_corrected.json if there is one. It splits
by layout, never by photo: FOLDS groups of neighbouring layouts, each scored by a model fitted on the others. Both
columns are the real live path per terminal (photo.perceive's strips, colour, crosscheck's comparison), one photo
at a time. The saved model is then fitted on every layout. Photos with three of the four markers are used here;
the live check asks for hardware.MIN_MARKERS. No model calls, no network.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio import bayes, hardware  # noqa: E402

PX_PER_MM, FOLD_SIZE, MIN_MARKERS = 6, 5, 3


def layout_of(name):
    """("set_20261229", 7) for "set_20261229/07_3.png": the same number in two sets is two layouts."""
    folder, _, photo = name.rpartition("/")
    return folder, int(photo.split("_")[0])


def read(path):
    """(name, (shape Observation, colour Observation, strips, plug_area)) for one photo, or (name, why it can't be used)."""
    from assemvio.block import Block
    from assemvio.board import Board
    from assemvio.colour import colour_observation
    from assemvio.vision.photo import perceive
    cv2.setNumThreads(1)
    path, block, info = Path(path), Block.load(), {}
    try:
        obs, rows, norm, pose = perceive(cv2.imread(str(path)), Board.load(ROOT / "config" / "board_paper.json"),
                                         PX_PER_MM, block, info, min_markers=MIN_MARKERS)
    except Exception as e:   # no markers, no connector: say so and leave the photo out
        return f"{path.parent.name}/{path.name}", f"{type(e).__name__}: {e}"
    colour, _ = colour_observation(norm, pose, block, PX_PER_MM, gains=info["gains"])
    strips = bayes.strips_of(norm, pose, rows, PX_PER_MM)
    return f"{path.parent.name}/{path.name}", (obs, colour, strips, bayes.plug_area(norm, pose, block, PX_PER_MM))


def examples(looks, truth):
    """bayes.fit's input: {class: {(layout, terminal): [features per photo]}}, the strongest strip per terminal."""
    out = defaultdict(lambda: defaultdict(list))
    for name, (_, _, strips, _) in looks.items():
        best = {}
        for s in strips:
            if s["terminal"] and (s["terminal"] not in best or s["score"] > best[s["terminal"]]["score"]):
                best[s["terminal"]] = s
        for t, s in best.items():
            out[truth[name].get(t, bayes.NOT_A_WIRE)][layout_of(name), t].append(s["x"])
    return out


def fitted(looks, truth):
    """The whole model from these photos: both measurements, and how light bare paper is (bayes.paper_level)."""
    plugs = defaultdict(list)
    for name, (_, _, _, dark) in looks.items():
        for t in truth[name]:
            plugs[layout_of(name), t].append(dark[t])
    return {**bayes.fit_looks(examples(looks, truth)), "paper": bayes.paper_level(plugs)}


def reading(shape, colour):
    """{terminal: part, "-" (empty) or "?" (not sure)} as crosscheck would take one look."""
    from assemvio.crosscheck import disagreements, merged
    both = merged(shape, colour)
    split = set(disagreements(both, colour))
    low = {t for t in both.occupied if shape.scores.get(t, 1.0) < hardware.SHAPE_MIN_SCORE}
    return {t: "?" if t in split | low else both.occupied[t].part if t in both.occupied else "-"
            for t in hardware.TERMINALS}


def held_out(looks, truth, model=None):
    """({"today" | "bayes": Counter of right / not sure / wrong}, Counter of the Bayesian version's misses).
    model: score this one as it is, with no fitting; it must not have been fitted on these layouts."""
    layouts = sorted({layout_of(n) for n in looks})
    score, misses = {"today": Counter(), "bayes": Counter()}, Counter()
    for i in range(0, len(layouts), FOLD_SIZE):
        held = set(layouts[i:i + FOLD_SIZE])
        used = model or fitted({n: v for n, v in looks.items() if layout_of(n) not in held}, truth)
        for name, (shape, colour, strips, dark) in looks.items():
            if layout_of(name) not in held:
                continue
            for who, got in (("today", reading(shape, colour)),
                             ("bayes", reading(*bayes.fuse(shape, colour, strips, used, dark)))):
                for t, saw in got.items():
                    want = truth[name].get(t, "-")
                    result = "not sure" if saw == "?" else "right" if saw == want else "wrong"
                    score[who][result] += 1
                    if who == "bayes" and result != "right":
                        misses[f"{name.rpartition('/')[0]} layout {layout_of(name)[1]} {t}: {want} read as {saw}"] += 1
    return score, misses


def by_part(looks, truth, misses):
    """{part or "-": Counter of right / not sure / wrong}, the Bayesian column split by what was really in the hole."""
    out = defaultdict(Counter)
    for name in looks:
        for t in hardware.TERMINALS:
            out[truth[name].get(t, "-")]["right"] += 1
    for what, n in misses.items():
        want, saw = what.rpartition(": ")[2].split(" read as ")
        out[want]["right"] -= n
        out[want]["not sure" if saw == "?" else "wrong"] += n
    return out


def newly_wrong(looks, truth, known, misses):
    """What teaching a new colour broke: {part: extra wrong answers} on the layouts that hold only known parts, against
    a fit without the new colour's photos; held-out layouts both times. Empty: safe to save.
    misses: held_out's, for the fit on everything."""
    old = {n: v for n, v in looks.items() if set(truth[n].values()) <= known}
    mine = tuple(f"{folder} layout {number} " for folder, number in {layout_of(n) for n in old})
    after = by_part(old, truth, {k: n for k, n in misses.items() if k.startswith(mine)})
    before = by_part(old, truth, held_out(old, truth)[1]) if old else {}
    return {p: c["wrong"] - before[p]["wrong"] for p, c in after.items() if c["wrong"] > before[p]["wrong"]}


def report(title, score, misses):
    print(title)
    for who, c in score.items():
        print(f"  {who:6} right {c['right']}, not sure {c['not sure']}, wrong {c['wrong']} of {sum(c.values())}")
    for what, n in sorted(misses.items()):
        print(f"    {what} ({n})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--score", type=Path, help="only score this saved model, no fitting: for photos it never saw")
    ap.add_argument("--out", type=Path, help="save the model fitted on every layout here; not if a new colour adds "
                                             "wrong answers on the ones the file there already knows")
    ap.add_argument("--force", action="store_true", help="save it anyway")
    args = ap.parse_args(argv)
    truth, paths = {}, []
    for folder in args.folders:
        fixed = folder / "truth_corrected.json"
        labels = json.loads((fixed if fixed.exists() else folder / "truth.json").read_text())
        truth.update({f"{folder.name}/{n}": v for n, v in labels.items()})
        paths += [str(folder / n) for n in sorted(labels)]
    with ProcessPoolExecutor(6) as pool:
        got = dict(pool.map(read, paths))
    looks = {n: v for n, v in got.items() if not isinstance(v, str)}
    for n in sorted(set(got) - set(looks)):
        print(f"left out {n}: {got[n]}")
    if args.score:
        report(f"{len(looks)} photos, {args.score.name} as it is", *held_out(looks, truth, bayes.load(args.score)))
        return 0
    score, misses = held_out(looks, truth)
    parts = by_part(looks, truth, misses)
    report(f"{len(looks)} photos of {len({layout_of(n) for n in looks})} layouts, each scored by a model that never "
           "saw it", score, misses)
    print("  bayes, by what was in the hole (- is empty):")
    for part, c in sorted(parts.items()):
        print(f"    {part:12} right {c['right']}, not sure {c['not sure']}, wrong {c['wrong']} of {sum(c.values())}")
    if args.out and args.out.exists():
        known = set.intersection(*(set(look["classes"]) for look in bayes.load(args.out)["looks"].values()))
        new = set(parts) - known
        broke = newly_wrong(looks, truth, known, misses) if new else {}
        if broke and not args.force:
            print(f"not saved: with {', '.join(sorted(new))} added, more wrong answers on "
                  + ", ".join(f"{p} (+{n})" for p, n in sorted(broke.items())) + ". Take more photos, or --force.")
            return 1
    if args.out:
        args.out.write_text(json.dumps(fitted(looks, truth), indent=1) + "\n")
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
