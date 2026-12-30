"""How often does memory.changed() call it right? Scored on scripts/capture_set.py folders, no camera and no model.

    $env:ASSEMVIO_BLOCK = "terminal_block_6.json"
    python scripts/score_memory.py frames/set_20261229 [more sets]

Neighbouring layouts differ by one wire, moved by hand while the others stayed in. So the last photo of one layout against
the first of the next is a real before and after: a hole whose label changed must be called changed, and one whose
label didn't should mostly not be. The same hole with another wire in it, in any two layouts of a set, stands in
for a swap. Then a simulated lead approves every hole the camera can't read, and it counts how many wrong wires would
ride on that approval, with the picture compared and without.
"""
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio import bayes, hardware, memory  # noqa: E402
from scripts.fit_wire_model import MIN_MARKERS, PX_PER_MM, reading  # noqa: E402


def read(path):
    """(Scene, {terminal: part, "-" or "?"}) for one photo, or None when it can't be used."""
    from assemvio.block import Block
    from assemvio.board import Board
    from assemvio.colour import colour_observation
    from assemvio.vision.photo import perceive
    cv2.setNumThreads(1)
    block, info = Block.load(), {}
    try:
        obs, rows, norm, pose = perceive(cv2.imread(path), Board.load(ROOT / "config" / "board_paper.json"),
                                         PX_PER_MM, block, info, min_markers=MIN_MARKERS)
    except Exception:
        return None
    colour, _ = colour_observation(norm, pose, block, PX_PER_MM, gains=info["gains"])
    model = hardware.wire_model_json()
    both = bayes.apply(obs, colour, rows, norm, pose, PX_PER_MM, model and bayes.load(model), block)
    return memory.take(norm, pose, block, PX_PER_MM), reading(*both)


def pairs(layouts):
    """(kind, before photo, after photo) for one set's {layout: [photos]}."""
    order = sorted(layouts)
    for a in order:
        for later in layouts[a][1:]:
            yield "same scene", layouts[a][0], later
        if a + 1 in layouts:
            yield "next layout", layouts[a][-1], layouts[a + 1][0]
        for b in order:
            if b != a:
                yield "any two", layouts[a][0], layouts[b][0]


def main(folders):
    called, rode = defaultdict(Counter), Counter()
    for folder in map(Path, folders):
        fixed = folder / "truth_corrected.json"
        truth = json.loads((fixed if fixed.exists() else folder / "truth.json").read_text())
        names = sorted(truth)
        with ProcessPoolExecutor(4) as pool:
            looks = {n: v for n, v in zip(names, pool.map(read, [str(folder / n) for n in names])) if v}
        layouts = defaultdict(list)
        for n in sorted(looks):
            layouts[int(n.split("_")[0])].append(n)
        print(f"{folder.name}: {len(looks)} of {len(names)} photos, {len(layouts)} layouts")
        for kind, a, b in pairs(layouts):
            for t in hardware.TERMINALS:
                was, now = truth[a].get(t), truth[b].get(t)
                hit = memory.changed(looks[a][0], looks[b][0], t)
                if kind == "any two":
                    if was and now and was != now:
                        called["another wire in the hole"][hit] += 1
                        if {was, now} == {"blue wire", "green wire"}:
                            called["  of those, blue and green"][hit] += 1
                    if was != now and looks[b][1][t] == "?":
                        rode["wrong now, not readable"] += 1
                        rode["  still approved, picture compared"] += not hit
                    continue
                label = "same still scene" if kind == "same scene" else "wire put in, moved or taken out" if was != now \
                    else "wire left alone while another was handled" if was else "empty hole, another handled"
                called[label][hit] += 1
                if kind == "next layout" and was == now and was and looks[b][1][t] == "?":
                    rode["left alone, not readable"] += 1
                    rode["  the lead is asked again"] += hit
    for label, c in called.items():
        print(f"{label}: called changed {c[True]} of {sum(c.values())}")
    for label, n in rode.items():
        print(f"{label}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
