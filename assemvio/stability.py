"""Did the scene hold still across the looks of a vote?

A vote only means something if every look is of the same scene (frames/mentor_20261029-144601_step1: a blue
wire sat in T3 on the first looks and was gone 62 s later, and the majority of "empty" looks passed the step).
Two checks, run before any majority is taken, on the looks the vote uses (the disagreeing look included):
  (a) the set of occupied terminals, the shape check's or colour's, is identical in every look. Either witness flickering
      on one wire is not a change; a terminal gaining or losing a wire is.
  (b) each wire's end, as one witness measured it, moves at most TOL_MM between any two looks. Wires are matched
      by part (colour) and nearest position. A look without ends (a synthetic one) is not compared on (b).
"""
import math

TOL_MM = 1.5


def _occupied(look):
    return set(look.shape.occupied) | set(look.colour.occupied)


def _moved(a, b):
    """Largest distance between matched wire ends of one witness in two looks (greedy nearest, same part)."""
    worst = 0.0
    left = list(b)
    for part, p in a:
        near = [(math.dist(p, q), i) for i, (part2, q) in enumerate(left) if part2 == part]
        if near:
            d, i = min(near)
            left.pop(i)
            worst = max(worst, d)
    return worst


def changed(looks, tol_mm=TOL_MM):
    """Why the scene is not the same across looks: the terminals (sorted) whose occupancy differs, or "?" for a
    wire that moved more than tol_mm. [] if the scene held still."""
    sets = [_occupied(look) for look in looks]
    differing = set().union(*sets) - set.intersection(*sets) if sets else set()
    if differing:
        return sorted(differing, key=lambda s: (len(s), s))
    for w in ("shape", "colour"):
        per = [[(part, xy) for who, part, xy in (look.ends or ()) if who == w] for look in looks]
        if any(_moved(x, y) > tol_mm for i, x in enumerate(per) for y in per[i + 1:]):
            return ["?"]
    return []


def wire_ends(shape_rows, colour_rows):
    """Look.ends from the two witnesses' rows (photo.perceive's and colour_observation's): every wire with an end."""
    return tuple((who, r["part"], tuple(r["end_mm"])) for who, rows in (("shape", shape_rows), ("colour", colour_rows))
                 for r in rows if r.get("end_mm") is not None)
