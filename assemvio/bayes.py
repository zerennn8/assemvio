"""What each strip the shape check traced really is, and how sure that is: a wire colour, or not a wire at all.

Two mistakes made up nearly all the errors on the J1702C webcam (Dec 29, 30 layouts): green read as blue, and a
shadow read as a wire. Both checks use fixed cutoffs, so neither can say how close the call was. Here the strip is
measured in two ways, each compared with labelled examples, and both must give the same answer. "edge":
  G - B, R - G       of the insulation's most coloured pixels, as a share of paper-white. Not ratios: a wire is
                     almost black in one channel, where a few grey levels swing a ratio, and green ran into blue
  chroma             how coloured the insulation is
  plug darkness      the brightest the strip gets across the plug: a real plug is black, a shadow only grey
"across": the light the wire takes away, against the white paper either side of it (_across), and plug darkness.
Each class is one Gaussian whose mean and spread are not known exactly: a normal-inverse-Wishart prior, which makes
the prediction a Student-t. Few examples give wide tails, so it is less sure of what it has seen little of. All
classes are equally likely beforehand. Several photos of one still scene count as one example (fit), because they
repeat the same evidence. Under model["sure"] the answer is "not sure".

The model file belongs to one connector, camera and light. The connector's config names it ("wire_model"); with
none named, nothing here runs. scripts/fit_wire_model.py makes it and tests it on layouts it was not fitted on.
"""
import json
from math import lgamma
from pathlib import Path

import numpy as np

from . import hardware
from .observe import Observation, Seen
from .shape import COLOUR_MM, CONTRAST_CAP, FAINT, MARGIN_MM, PX, SOLID, _edge_contrast, _front, seat_gaps

NOT_A_WIRE = "-"
SURE = 0.95                 # fixed before any result was seen
PLUG_MM = (2.0, 8.0)        # where the black plug is, in front of the face
WIRE_WIDTHS_MM = (1.0, 1.4, 1.8)
CENTRE_PULL = 0.2           # how much uncapped contrast draws the path to the middle of the wire
START_PX = 12               # the wire leaves its plug at most this far to the side
ACROSS_PX = 10              # half the width summed over: the wire and its blurred edges
PAPER_PX = (12, 16)         # where the paper beside it is read, from the wire's middle
PLUG_HALF_MM = 2.0          # how far to the side of its hole a plug's darkest column can be
PLUG_SHARE = 99             # % of training plugs that must be darker than "bare paper"
STAND_IN = "? "             # starts the name of a class made from recoloured photos: a colour nobody taught
RARE = 0.001                # a strip this far out in its class's tail isn't that class: 1 in 1,000 real ones would be
PRIOR_SPREAD = 0.1          # prior variance of a class, as a fraction of the variance over all classes
PRIOR_MEAN_WEIGHT = 0.05    # the prior mean counts as this many examples


def features(norm, pose, rows, px_per_mm):
    """{"edge": [...], "across": [...]} for each of shape.find_wires' rows: two measurements of the same strip."""
    front = _front(norm, pose, px_per_mm)
    edge = _edge(front, pose, rows)
    return [{"edge": e, "across": a + e[-1:]} for e, a in zip(edge, _across(front, pose, rows))]


def _pixels(row, pose):
    """The strip's (columns, rows) in the straightened front."""
    rel = row["path_mm"] - pose.p0
    return ((rel @ pose.u + MARGIN_MM) * PX).round().astype(int), ((rel @ pose.n) * PX).round().astype(int)


def _edge(front, pose, rows):
    """[G - B, R - G, chroma, plug darkness], shares of paper-white. Paper-white is ~190. It drifts to the wire's edge, where a dark wire
    still shows its colour but a shadow can mix in."""
    contrast = _edge_contrast(front)[0]
    out = []
    for r in rows:
        cols, ys = _pixels(r, pose)
        plug = [front[y, max(x - 3, 0):x + 4].max(1).min() for x, y in zip(cols, ys)
                if PLUG_MM[0] * PX <= y <= PLUG_MM[1] * PX]
        # follow the strip on over the insulation, as shape._colour does
        col = int(cols[np.abs(ys - COLOUR_MM[0] * PX).argmin()])
        pixels = []
        for y in range(round(COLOUR_MM[0] * PX), min(round(COLOUR_MM[1] * PX), len(front))):
            lo = max(col - 1, 0)
            window = contrast[y, lo:col + 2]
            if window.max() > SOLID * FAINT and window.max() > contrast[y, col]:
                col = lo + int(window.argmax())
            pixels.append(front[y, max(col - 2, 0):col + 3])
        bgr = np.concatenate(pixels).astype(float)
        chroma = bgr.max(1) - bgr.min(1)
        vivid = chroma >= np.percentile(chroma, 60)     # the wire's own pixels, not the paper beside it
        b, g, red = bgr[vivid].mean(0) / 190
        out.append([float(g - b), float(red - g), float(chroma[vivid].mean() / 190),
                    float(np.median(plug) / 190)])
    return out


def _centre(contrast, col):
    """Column of the wire's middle at each row, from col at the first one: the best unbroken path, at most 1 px sideways a
    row. Contrast is mostly capped, so leaving the wire always costs more than a stronger neighbour gives back."""
    worth = np.minimum(contrast, CONTRAST_CAP) + CENTRE_PULL * np.clip(contrast, 0, 200)
    x = np.arange(worth.shape[1])
    total = np.where(np.abs(x - col) <= START_PX, worth[0] - 3.0 * np.abs(x - col), -1e6)   # a wire may leave its plug off centre
    moves = []
    for row in worth[1:]:
        padded = np.pad(total, 1, constant_values=-1e6)
        options = np.stack([padded[:-2] - 1, padded[1:-1], padded[2:] - 1])
        pick = options.argmax(axis=0)
        total = row + options.max(axis=0)
        moves.append(pick - 1)
    cols = [int(total.argmax())]
    for move in reversed(moves):
        cols.append(int(np.clip(cols[-1] + move[cols[-1]], 0, len(x) - 1)))
    return np.array(cols[::-1])


def _across(front, pose, rows):
    """[log G/B, log R/G, mean] of the light the wire takes away, summed across its whole width, as a share of the paper
    just left and right of it in the same row. The paper is the colour reference, so warm light cancels; summing
    across the width cancels blur."""
    contrast = _edge_contrast(front, WIRE_WIDTHS_MM)[1]   # wire-wide strips only: a shadow is wider
    ys = np.arange(round(COLOUR_MM[0] * PX), min(round(COLOUR_MM[1] * PX), len(front)))
    pixels, out = front.astype(float), []
    left, right = (np.arange(-PAPER_PX[1], -PAPER_PX[0]), np.arange(PAPER_PX[0], PAPER_PX[1]))
    width = np.arange(-ACROSS_PX, ACROSS_PX + 1)
    t = ((width + ACROSS_PX) / (2 * ACROSS_PX))[None, :, None]
    for r in rows:
        cols, path_ys = _pixels(r, pose)
        middle = _centre(contrast[ys], int(cols[np.abs(path_ys - ys[0]).argmin()]))
        at = lambda offsets: pixels[ys[:, None], np.clip(middle[:, None] + offsets, 0, front.shape[1] - 1)]
        paper = np.median(at(left), 1)[:, None] * (1 - t) + np.median(at(right), 1)[:, None] * t
        taken = np.clip(1 - at(width) / np.maximum(paper, 10), -0.2, 1).sum(1)
        b, g, red = np.maximum(np.median(taken, 0) / ACROSS_PX, 0.02)
        out.append([float(np.log(g / b)), float(np.log(red / g)), float((b + g + red) / 3)])
    return out


def fit(examples, sure=SURE):
    """The model (plain dict, saved as JSON) from {class: {scene: [features, one per photo]}}."""
    means = np.array([np.mean(v, 0) for scenes in examples.values() for v in scenes.values()])
    d = means.shape[1]
    scale0, mean0 = np.diag(means.var(0)) * PRIOR_SPREAD, means.mean(0)
    k0, nu0 = PRIOR_MEAN_WEIGHT, d + 2
    classes = {}
    for name, scenes in examples.items():
        groups = [np.asarray(v, float) for v in scenes.values()]
        n = len(groups)                                               # scenes, not photos
        mean = np.mean([g.mean(0) for g in groups], 0)
        scatter = sum((g - mean).T @ (g - mean) / len(g) for g in groups)
        k, nu = k0 + n, nu0 + n
        scale = scale0 + scatter + k0 * n / k * np.outer(mean - mean0, mean - mean0)
        df = nu - d + 1
        classes[name] = {"n": n, "mean": ((k0 * mean0 + n * mean) / k).tolist(), "df": df,
                         "scale": (scale * (k + 1) / (k * df)).tolist()}
    return {"sure": sure, "classes": classes}


def plug_area(norm, pose, block, px_per_mm):
    """{terminal: the darkest column where its plug would be, 1 = paper-white}. A plug fills the column from the face
    out, so each column's median counts; a thin or slanted wire crossing it does not."""
    front = _front(norm, pose, px_per_mm).max(axis=2)[round(PLUG_MM[0] * PX):round(PLUG_MM[1] * PX)]
    out = {}
    for i, t in enumerate(hardware.TERMINALS, 1):
        c = ((pose.hole_center(i, block) - pose.p0) @ pose.u + MARGIN_MM) * PX
        lo, hi = int(max(c - PLUG_HALF_MM * PX, 0)), int(c + PLUG_HALF_MM * PX) + 1
        out[t] = float(np.median(front[:, lo:hi], axis=0).min() / 190)
    return out


def paper_level(plugs):
    """The model's "paper": at or under it a hole is too dark to call empty. plugs: {scene: [plug_area per photo]} of
    holes that hold a plug."""
    return float(np.percentile([np.mean(v) for v in plugs.values()], PLUG_SHARE))


def fit_looks(examples, sure=SURE):
    """The whole model: fit() once per measurement, from {class: {scene: [{"edge": ..., "across": ...}, ...]}}."""
    return {"sure": sure, "looks": {look: fit({c: {k: [x[look] for x in v] for k, v in g.items()}
                                               for c, g in examples.items()}, sure) for look in ("edge", "across")}}


def load(path):
    return json.loads(Path(path).read_text())


def log_likelihoods(x, model):
    """{class: log density of x}, each class's Student-t."""
    out = {}
    for name, c in model["classes"].items():
        off, scale, df = np.asarray(x) - c["mean"], np.array(c["scale"]), c["df"]
        d = len(off)
        out[name] = float(lgamma((df + d) / 2) - lgamma(df / 2) - d / 2 * np.log(df * np.pi)
                          - np.linalg.slogdet(scale)[1] / 2
                          - (df + d) / 2 * np.log1p(off @ np.linalg.solve(scale, off) / df))
    return out


def posterior(x, model):
    """{class: probability}, every class equally likely beforehand."""
    ll = log_likelihoods(x, model)
    top = max(ll.values())
    p = {c: np.exp(v - top) for c, v in ll.items()}
    total = sum(p.values())
    return {c: float(v / total) for c, v in p.items()}


def tail(x, c):
    """The share of class c (one of a model's "classes") that lies further out than x: the Student-t's own Mahalanobis
    distance, turned into a probability. The number of features must be even, which gives it in closed form."""
    off, half, k = np.asarray(x) - c["mean"], c["df"] / 2, len(x) // 2
    if len(x) % 2:
        raise ValueError(f"tail() needs an even number of features, got {len(x)}")
    far = float(off @ np.linalg.solve(np.array(c["scale"]), off)) / c["df"]
    inside, term, total = far / (1 + far), 1.0, 1.0
    for j in range(1, k):
        term *= (half + j - 1) / j * inside
        total += term
    return (1 + far) ** -half * total


def unfamiliar(x, model, looks):
    """True if a strip looks like no class the model was taught: more like a stand-in for an untaught colour than like
    any of them, or too far out (RARE) in the class it is nearest to, in either measurement. looks: its posteriors."""
    total = {c: sum(p[c] for p in looks) for c in looks[0]}
    taught = max(v for c, v in total.items() if not c.startswith(STAND_IN))
    if sum(v for c, v in total.items() if c.startswith(STAND_IN)) > taught:
        return True
    return any(tail(x[look], fitted["classes"][max(p, key=p.get)]) < RARE
               for p, (look, fitted) in zip(looks, model["looks"].items()))


def fuse(shape, colour, strips, model, dark=None, seat_gap=hardware.SEAT_GAP_MM):
    """(shape, colour) Observations with each strip's class in place of both witnesses' reading at its terminal.

    strips: shape rows with their features as "x". Each measurement reads the strip on its own, and only the same sure
    answer from both counts: on the Dec 29 photos they were each wrong on different layouts. Sure of "not a wire": the terminal is empty. Sure of a colour:
    both say it. Not sure: the likeliest wire, scored under SHAPE_MIN_SCORE, which crosscheck makes UNSURE. A low
    shape score (a faint strip, or one between two holes) is kept: colour can't settle where a wire goes.
    A terminal with no strip is left alone, so a wire only the colour check sees is still a disagreement.
    dark: plug_area(). A terminal that would come out empty but isn't clearly bare paper (model["paper"]) is not sure
    instead: on Dec 30 a plug beside a dark shadow was never traced, and the hole passed as empty.
    seat_gap: a wire with at least this much paper between the block and its plug ("gap") is not sure too, and is
    listed in the shape Observation's loose, so the worker is told to push it in.
    A strip unlike every taught class (unfamiliar) is not sure as well, and listed in unknown: never "empty", never a
    colour, and never told to be pushed in."""
    loose, unknown = set(), set()
    seen, scores, other = dict(shape.occupied), dict(shape.scores), dict(colour.occupied)
    best = {}
    for s in strips:
        t = s["terminal"]
        if t in seen and (t not in best or s["score"] > best[t]["score"]):   # as photo.perceive picks
            best[t] = s
    for t, s in best.items():
        looks = [posterior(s["x"][look], fitted) for look, fitted in model["looks"].items()]
        names = {max(p, key=p.get) for p in looks}
        weakest = min(max(p.values()) for p in looks)
        name = names.pop()
        strange = unfamiliar(s["x"], model, looks)
        sure = not names and weakest >= model["sure"] and not strange
        if sure and name == NOT_A_WIRE:
            del seen[t]
            scores.pop(t, None)
            other.pop(t, None)
            continue
        if not sure:
            name = max((c for c in looks[0] if c != NOT_A_WIRE and not c.startswith(STAND_IN)), key=lambda c: sum(p[c] for p in looks))
            scores[t] = min(scores.get(t, 1.0), weakest * hardware.SHAPE_MIN_SCORE)   # always under it
        if strange:
            unknown.add(t)
        elif seat_gap is not None and s.get("gap", 0) >= seat_gap:
            loose.add(t)
            scores[t] = min(scores.get(t, 1.0), 0.9 * hardware.SHAPE_MIN_SCORE)   # under it, so it can't pass
        seen[t] = Seen(name, seen[t].theta_deg, seen[t].direction_deg)
        other[t] = Seen(name, seen[t].theta_deg)
    for t, level in (dark or {}).items():
        if t not in seen and level <= model.get("paper", -1):
            seen[t] = other[t] = Seen("wire", 0.0)
            scores[t] = level * hardware.SHAPE_MIN_SCORE   # always under it: level is well below 1
    return (Observation(seen, set(shape.occluded), scores, loose, unknown),
            Observation(other, set(colour.occluded), dict(colour.scores)))


def strips_of(norm, pose, rows, px_per_mm):
    """fuse()'s strips from shape.find_wires' rows."""
    return [{"terminal": r["terminal"], "score": r["score"], "x": x, "gap": gap} for r, x, gap in
            zip(rows, features(norm, pose, rows, px_per_mm), seat_gaps(norm, pose, rows, px_per_mm))]


def apply(shape, colour, rows, norm, pose, px_per_mm, model, block):
    """fuse() for one live look. No model (the connector's config names none): both observations come back untouched."""
    if model is None:
        return shape, colour
    return fuse(shape, colour, strips_of(norm, pose, rows, px_per_mm), model, plug_area(norm, pose, block, px_per_mm))
