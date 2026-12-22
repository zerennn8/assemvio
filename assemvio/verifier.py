"""Step verifier: set comparison + per-slot belief tracker -> PASS / FAIL / UNKNOWN / INCOMPLETE / VERIFYING.

Evidence per slot each check:
  mismatch (wrong part, orientation, polarity, or part where none belongs) -> odds *= r/a
  clean or empty-but-expected                                              -> odds *= (1-r)/(1-a), floored at the prior
  occluded, or polarity expected but no mark seen                          -> no update, slot UNKNOWN
P(error) = odds / (1 + odds). The floor keeps a long clean streak from hiding a new mistake.

Second witness (optional judge): the first flag on a slot comes from the segmenter; every later
consecutive flag is the judge's call, weighed at the judge's own rates: "mismatch" -> odds *=
r_judge/a_judge; "match" -> odds *= (1-r_judge)/(1-a_judge), floored at the prior; "unsure" makes the
slot UNKNOWN for this check (see judge.py).
"""
from dataclasses import dataclass, field


@dataclass
class Verdict:
    state: str
    errors: list = field(default_factory=list)   # structured, for the language model to put into words
    missing: list = field(default_factory=list)
    p_error: dict = field(default_factory=dict)
    reason: str = ""
    expected: dict = field(default_factory=dict)  # slot -> part for E_k, so a fix can say where a part goes


def angle_diff(a, b, period=180):
    d = abs(a - b) % period
    return min(d, period - d)


class StepVerifier:
    # r_judge, a_judge: the judge's own catch and false-alarm rates (placeholders until eval measures
    # them). A vision model reading one crop is assumed weaker than the segmenter's r, a.
    # polarity_tol: once the axis is within angle_tol, the direction is either ~0 or ~180 off, so 90
    # just asks "which end is the mark on", which survives a noisy band centroid.
    def __init__(self, plan, k, r=0.99, a=0.01, prior_odds=0.001, fail_p=0.9, settle_p=0.05,
                 pass_frames=3, angle_tol=20, judge=None, r_judge=0.9, a_judge=0.1, polarity_tol=90):
        self.expected = plan.expected_after(k)
        self.verification = plan.steps[k].verification
        self.flag, self.clean = r / a, (1 - r) / (1 - a)
        self.judge_flag, self.judge_clean = r_judge / a_judge, (1 - r_judge) / (1 - a_judge)
        self.prior, self.fail_p, self.settle_p = prior_odds, fail_p, settle_p
        self.pass_frames, self.angle_tol, self.polarity_tol = pass_frames, angle_tol, polarity_tol
        self.odds, self.last_error, self.streak, self.confirmed = {}, {}, 0, False
        self.judge, self.flags = judge, {}   # flags: slot -> consecutive mismatches that counted

    def confirm(self):
        self.confirmed = True

    def _evidence(self, slot, obs):
        exp, seen = self.expected.get(slot), obs.occupied.get(slot)
        if seen is None:
            return ("missing", None) if exp else ("clean", None)
        if exp is None:
            return "mismatch", {"slot": slot, "kind": "unexpected", "expected": None, "observed": seen.part}
        if seen.part != exp.part:
            return "mismatch", {"slot": slot, "kind": "wrong_part", "expected": exp.part, "observed": seen.part}
        if exp.orientation_deg is not None and angle_diff(seen.theta_deg, exp.orientation_deg) > self.angle_tol:
            return "mismatch", {"slot": slot, "kind": "orientation",
                                "expected": exp.orientation_deg, "observed": round(seen.theta_deg)}
        if exp.polarity_deg is not None:
            if seen.direction_deg is None:
                return "unseen_mark", None   # can't see which way round, so we don't guess
            if angle_diff(seen.direction_deg, exp.polarity_deg, 360) > self.polarity_tol:
                return "mismatch", {"slot": slot, "kind": "polarity",
                                    "expected": exp.polarity_deg, "observed": round(seen.direction_deg) % 360}
        return "clean", None

    def _second_witness(self, slot, crop_for):
        """Ask the judge about a repeat flag. Returns (answer, judged): answer is "mismatch", "match",
        or "unsure"; judged is False when the segmenter's word stands (no judge, or first flag)."""
        if self.judge is None or self.flags.get(slot, 0) == 0:
            return "mismatch", False
        crop = crop_for(slot) if crop_for else None
        return self.judge.judge(crop, slot, self.expected.get(slot)), True

    def update(self, obs, crop_for=None):
        """crop_for(slot) -> image of that slot, only needed when a judge is set."""
        unknown, missing = [], []
        for slot in sorted(set(self.expected) | set(obs.occupied) | set(self.odds) | obs.occluded):
            if slot in obs.occluded:
                unknown.append(slot)
                continue
            kind, err = self._evidence(slot, obs)
            if kind == "unseen_mark":
                unknown.append(slot)
                continue
            odds = self.odds.get(slot, self.prior)
            if kind == "mismatch":
                answer, judged = self._second_witness(slot, crop_for)
                if answer == "unsure":
                    unknown.append(slot)
                    continue
                if answer == "match":
                    # The judge's "match" is a clean check by a second witness, weighed at its own rates.
                    # flags[slot] is left as is, so the segmenter's next flag on this still frame goes
                    # to the judge again instead of restarting as a fresh first flag.
                    self.odds[slot] = max(self.prior, odds * self.judge_clean)
                    continue
                # Whoever raised the flag sets its weight: the judge's mismatch is worth r_J/a_J, not r/a.
                odds *= self.judge_flag if judged else self.flag
                self.flags[slot] = self.flags.get(slot, 0) + 1
                self.last_error[slot] = err
            else:
                self.flags[slot] = 0
                odds = max(self.prior, odds * self.clean)
                if kind == "missing":
                    missing.append(slot)
            self.odds[slot] = odds

        p = {s: o / (1 + o) for s, o in self.odds.items()}
        failing = [s for s in sorted(p) if p[s] >= self.fail_p]
        suspect = any(v > self.settle_p for v in p.values())

        state, reason = None, ""
        if failing:
            state, reason = "FAIL", "mistake confirmed"
        elif unknown:
            state, reason = "UNKNOWN", f"can't see: {', '.join(unknown)}"
        elif suspect:
            state, reason = "VERIFYING", "possible mistake, looking again"
        elif missing:
            state, reason = "INCOMPLETE", f"waiting for: {', '.join(missing)}"

        self.streak = self.streak + 1 if state is None else 0
        if state is None:
            if self.streak < self.pass_frames:
                state, reason = "VERIFYING", "looks right, confirming"
            elif self.verification == "human" and not self.confirmed:
                state, reason = "UNKNOWN", "camera can't verify this step, worker must confirm"
            else:
                state, reason = "PASS", "step verified"
        return Verdict(state, [self.last_error[s] for s in failing], missing, p, reason,
                       {s: e.part for s, e in self.expected.items()})
