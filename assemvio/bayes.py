"""What each strip the shape check traced really is, and how sure that is: a wire colour, or not a wire at all.

Two mistakes made up nearly all the errors on the J1702C webcam (Dec 29, 30 layouts): green read as blue, and a
shadow read as a wire. Both checks use fixed cutoffs, so neither can say how close the call was. Here four numbers
measured on the strip are compared with labelled examples instead:
  log G/B, log R/G   of the insulation's most coloured pixels (a ratio, so brightness cancels)
  chroma             how coloured the insulation is
  plug darkness      the brightest the strip gets across the plug: a real plug is black, a shadow only grey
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
from .shape import COLOUR_MM, FAINT, MARGIN_MM, PX, SOLID, _edge_contrast, _front

NOT_A_WIRE = "-"
SURE = 0.95                 # fixed before any result was seen
PLUG_MM = (2.0, 8.0)        # where the black plug is, in front of the face
PRIOR_SPREAD = 0.1          # prior variance of a class, as a fraction of the variance over all classes
PRIOR_MEAN_WEIGHT = 0.05    # the prior mean counts as this many examples


def features(norm, pose, rows, px_per_mm):
    """[log G/B, log R/G, chroma, plug darkness] for each of shape.find_wires' rows. Paper-white is ~190."""
    front = _front(norm, pose, px_per_mm)
    contrast = _edge_contrast(front)[0]
    out = []
    for r in rows:
        rel = r["path_mm"] - pose.p0
        cols = ((rel @ pose.u + MARGIN_MM) * PX).round().astype(int)
        ys = ((rel @ pose.n) * PX).round().astype(int)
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
        b, g, red = np.maximum(bgr[vivid].mean(0), 4)
        out.append([float(np.log(g / b)), float(np.log(red / g)), float(chroma[vivid].mean() / 190),
                    float(np.median(plug) / 190)])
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


def fuse(shape, colour, strips, model):
    """(shape, colour) Observations with each strip's class in place of both witnesses' reading at its terminal.

    strips: shape rows with their features as "x". Sure of "not a wire": the terminal is empty. Sure of a colour:
    both say it. Not sure: the likeliest wire, scored under SHAPE_MIN_SCORE, which crosscheck makes UNSURE. A low
    shape score (a faint strip, or one between two holes) is kept: colour can't settle where a wire goes.
    A terminal with no strip is left alone, so a wire only the colour check sees is still a disagreement."""
    seen, scores, other = dict(shape.occupied), dict(shape.scores), dict(colour.occupied)
    best = {}
    for s in strips:
        t = s["terminal"]
        if t in seen and (t not in best or s["score"] > best[t]["score"]):   # as photo.perceive picks
            best[t] = s
    for t, s in best.items():
        p = posterior(s["x"], model)
        name = max(p, key=p.get)
        sure = p[name] >= model["sure"]
        if sure and name == NOT_A_WIRE:
            del seen[t]
            scores.pop(t, None)
            other.pop(t, None)
            continue
        if not sure:
            name = max((c for c in p if c != NOT_A_WIRE), key=p.get)
            scores[t] = min(scores.get(t, 1.0), max(p.values()) * hardware.SHAPE_MIN_SCORE)   # always under it
        seen[t] = Seen(name, seen[t].theta_deg, seen[t].direction_deg)
        other[t] = Seen(name, seen[t].theta_deg)
    return (Observation(seen, set(shape.occluded), scores),
            Observation(other, set(colour.occluded), dict(colour.scores)))


def apply(shape, colour, rows, norm, pose, px_per_mm, model):
    """fuse() for one live look. No model (the connector's config names none): both observations come back untouched."""
    if model is None or not rows:
        return shape, colour
    strips = [{"terminal": r["terminal"], "score": r["score"], "x": x}
              for r, x in zip(rows, features(norm, pose, rows, px_per_mm))]
    return fuse(shape, colour, strips, model)
