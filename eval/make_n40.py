"""Writes the N = 40 blind evaluation files from one fixed seed. Pure stdlib, no camera, no API.

    python eval/make_n40.py            (rewrites the files below with SEED)

  schedule_n40.csv             the 12 plans (A-L) and the planted mistake per step, seed on line 1
  blind_eval_template_n40.csv  the observer's form (blind_eval.py template format), 40 rows
  rounds_yellow.csv            optional rounds M-P: red, blue, yellow; 4 planted mistakes, scored separately
  cards.md                     one card per planted mistake, round order
  teach_plans.md               the expert's build per round + the Copy-Item line that saves its plan
  plan_A.json ... plan_P.json  each round's plan written straight from the schedule, in the format learn mode
                               saves (config/plan_learned.json), so a round can run with no paid shape check

Round A-L: step 1 red, step 2 blue, terminals T1-T7. 16 planted mistakes over the 24 steps:
  adjacent x8  the step's wire one terminal off (5.08 mm)
  far x3       the step's wire >= 3 terminals off
  colour x3    the other wire into this step's terminal: step 1 only (at step 2 the other wire, red, is in)
  swapped x2   step 2: red moved into blue's terminal, then blue into red's (both empty when entered)
Rules: no planted wire goes into an occupied terminal; at most one mistake per step; every round has one;
each step gets at least 6; no two rounds share a plan. Draws are re-rolled until every rule holds.
"""
import csv
import io
import json
import random
from pathlib import Path

SEED = 20261104
TERMINALS = range(1, 8)   # T1-T7 (the block has 8 holes; T8 is left out of the eval)
ROUNDS = "ABCDEFGHIJKL"
YELLOW_ROUNDS = "MNOP"
MIX = ["adjacent"] * 8 + ["far"] * 3 + ["colour"] * 3 + ["swapped"] * 2
YELLOW_MIX = ["adjacent", "adjacent", "far", "colour"]
COLOURS = ("red", "blue", "yellow")
WHY = {"red": "power", "blue": "ground", "yellow": "signal"}   # the one-word "why" each step's plan carries
COLUMNS = ["round", "step", "planted", "mistake_type", "placed_terminal", "placed_colour", "verdict_on_screen",
           "t_wall", "notes"]
OUT = Path(__file__).resolve().parent


def _target(rng, kind, plan, k):
    """(terminal, colour) of the planted wire at step k (0-based), or None if this kind can't go here.
    Occupied at step k: the plan terminals of steps before k (each earlier mistake was redone first)."""
    want, colour, busy = plan[k], COLOURS[k], set(plan[:k])
    if kind == "swapped":
        return (plan[0], "blue") if k == 1 and len(plan) == 2 else None
    if kind == "colour":
        others = [c for c in COLOURS[k + 1:len(plan)]]   # wires not yet placed
        return (want, rng.choice(others)) if others else None
    near = [t for t in TERMINALS if t not in busy and
            (abs(t - want) == 1 if kind == "adjacent" else abs(t - want) >= 3)]
    return (rng.choice(near), colour) if near else None


def _draw(rng, letters, steps, mix, min_per_step):
    """[(letter, plan, {step k: (kind, terminal, colour)})] satisfying the module docstring's rules."""
    while True:
        plans = set()
        while len(plans) < len(letters):
            plans.add(tuple(rng.sample(TERMINALS, steps)))
        plans = sorted(plans)
        rng.shuffle(plans)
        slots = [(i, k) for i in range(len(letters)) for k in range(steps)]
        rng.shuffle(slots)
        kinds = mix[:]
        rng.shuffle(kinds)
        chosen, ok = {}, True
        for kind in kinds:
            for s in slots:
                hit = None if s in chosen else _target(rng, kind, plans[s[0]], s[1])
                if hit:
                    chosen[s] = (kind, *hit)
                    slots.remove(s)
                    break
            else:
                ok = False
        rounds_hit = {i for i, _ in chosen}
        per_step = [sum(1 for _, k in chosen if k == j) for j in range(steps)]
        if ok and len(rounds_hit) == len(letters) and min(per_step) >= min_per_step:
            return [(letters[i], plans[i], {k: v for (j, k), v in chosen.items() if j == i})
                    for i in range(len(letters))]


def _csv(rows, columns, head=""):
    f = io.StringIO()
    f.write(head)
    w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def _template(rounds):
    out = []
    for letter, plan, planted in rounds:
        for k, t in enumerate(plan):
            base = {"round": letter, "step": k + 1, "verdict_on_screen": "", "t_wall": "", "notes": ""}
            if k in planted:
                kind, mt, mc = planted[k]
                out.append(dict(base, planted="Y", mistake_type=kind, placed_terminal=f"T{mt}", placed_colour=mc))
            out.append(dict(base, planted="N", mistake_type="none", placed_terminal=f"T{t}", placed_colour=COLOURS[k]))
    return out


def _card(letter, plan, k, kind, mt, mc):
    head = f"## Round {letter}, step {k + 1}: put the {mc} wire in terminal {mt}"
    if kind == "swapped":
        head = (f"## Round {letter}, step {k + 1}: put the {mc} wire in terminal {mt} "
                f"(first move the red wire from terminal {plan[0]} to terminal {plan[1]})")
    fix = (f"red wire back into terminal {plan[0]}, blue wire into terminal {plan[1]}" if kind == "swapped"
           else f"{COLOURS[k]} wire into terminal {plan[k]}")
    return (f"{head}\n\n"
            f"Wait for Assemvio's verdict, observer writes it down. Then put it right: {fix}.\n\n"
            f"<sub>{kind}</sub>\n\n<div style=\"page-break-after: always\"></div>\n")


def _narration(plan):
    return ", then ".join(f"{COLOURS[k]} wire into terminal {t}" for k, t in enumerate(plan))


def _teach(rounds):
    lines = []
    for letter, plan, _ in rounds:
        lines += [f"## Round {letter}", "",
                  "Build on the empty block: " + "; ".join(f"{COLOURS[k]} wire in terminal {t}"
                                                         for k, t in enumerate(plan)) + ".",
                  "", f"Press L, type: `{_narration(plan)}.`", "", "Then save it:", "", "```powershell",
                  f"Copy-Item config\\plan_learned.json eval\\plan_{letter}.json", "```", ""]
    return lines


def _plan_json(plan):
    """The plan dict learn.merge builds (instruction as learn._instruction words it), dumped as learn saves it."""
    steps = [{"id": k + 1, "instruction": f"{COLOURS[k].capitalize()} wire into terminal {t}.",
              "place": [{"slot": f"T{t}", "part": f"{COLOURS[k]} wire"}], "verification": "visual",
              "why": WHY[COLOURS[k]]} for k, t in enumerate(plan)]
    return json.dumps({"steps": steps}, indent=1) + "\n"


def build(seed=SEED):
    """{file name: text} for every file this module writes."""
    rng = random.Random(seed)
    main = _draw(rng, ROUNDS, 2, MIX, 6)
    yellow = _draw(rng, YELLOW_ROUNDS, 3, YELLOW_MIX, 1)
    sched = []
    for letter, plan, planted in main:
        for k, t in enumerate(plan):
            kind, mt, mc = planted.get(k, ("none", "", ""))
            sched.append({"round": letter, "step": k + 1, "colour": COLOURS[k], "terminal": f"T{t}",
                          "mistake_type": kind, "mistake_terminal": f"T{mt}" if mt else "", "mistake_colour": mc,
                          "note": f"red moved T{plan[0]}->T{plan[1]} first" if kind == "swapped" else ""})
    head = f"# seed={seed}, generator=eval/make_n40.py (python eval/make_n40.py rewrites every eval n40 file)\n"
    cards = ["# Planted-mistake cards", "",
             "One card per planted mistake, round order. Hand the novice the card at that step; the verifier is "
             "never told. Rounds M-P (yellow) are optional and scored separately.", "",
             "<div style=\"page-break-after: always\"></div>", ""]
    for letter, plan, planted in main + yellow:
        for k in sorted(planted):
            cards.append(_card(letter, plan, k, *planted[k]))
    teach = ["# Teach plans", "",
             "For each round the expert builds the plan once, in learn mode (`python scripts/mentor_demo.py`), "
             "presses L, types the narration, and copies the saved plan. Run each round with "
             "`python scripts/mentor_demo.py --plan eval\\plan_<X>.json`.", "",
             "Every eval\\plan_<X>.json is already written by `python eval/make_n40.py` straight from the "
             "schedule (no paid call). Teaching a round is optional: its Copy-Item line replaces that file with "
             "what learn mode saw.", "",
             "Rounds A-L: red + blue (the N = 40 numbers).", ""] + _teach(main) + \
            ["Rounds M-P (optional, yellow; scored on their own from eval/rounds_yellow.csv).", ""] + _teach(yellow)
    return {
        "schedule_n40.csv": _csv(sched, ["round", "step", "colour", "terminal", "mistake_type", "mistake_terminal",
                                         "mistake_colour", "note"], head),
        "blind_eval_template_n40.csv": _csv(_template(main), COLUMNS),
        "rounds_yellow.csv": _csv(_template(yellow), COLUMNS),
        "cards.md": "\n".join(cards),
        "teach_plans.md": "\n".join(teach),
        **{f"plan_{letter}.json": _plan_json(plan) for letter, plan, _ in main + yellow},
    }


if __name__ == "__main__":
    for name, text in build().items():
        (OUT / name).write_text(text, newline="\n")
        print(f"wrote eval/{name}")
