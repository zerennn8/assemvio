"""knowforge/crosscheck.py: one SAM look + the colour witness on the same frame decide a step."""
import unittest

from knowforge.crosscheck import CrossCheckVerifier, Look, disagreements
from knowforge.observe import Observation, Seen
from knowforge.plan import Plan
from tests.synth import board

PLAN = Plan.from_dict({"steps": [
    {"id": 1, "place": [{"slot": "T1", "part": "red wire"}], "verification": "visual"},
    {"id": 2, "place": [{"slot": "T2", "part": "blue wire"}], "verification": "visual"},
    {"id": 3, "place": [], "verification": "human"}]}, board())


def obs(occluded=(), **slots):
    return Observation({s: Seen(p, 90.0) for s, p in slots.items()}, set(occluded))


def same(**slots):
    return Look(obs(**slots), obs(**slots))


class DisagreementTests(unittest.TestCase):
    def test_same_wires_agree(self):
        self.assertEqual(disagreements(obs(T1="red wire"), obs(T1="red wire")), [])

    def test_a_different_colour_or_a_wire_only_one_sees_disagrees(self):
        self.assertEqual(disagreements(obs(T1="red wire"), obs(T1="blue wire")), ["T1"])
        self.assertEqual(disagreements(obs(T1="red wire"), obs()), ["T1"])
        self.assertEqual(disagreements(obs(), obs(T3="red wire")), ["T3"])

    def test_colour_abstains_where_it_cannot_see(self):
        # Black wires (shrouds are black), uncoloured "wire", and parts that aren't wires.
        self.assertEqual(disagreements(obs(T1="black wire", T2="wire", T3="diode"), obs()), [])


class CrossCheckTests(unittest.TestCase):
    def test_agreeing_and_right_passes_in_one_look(self):
        v = CrossCheckVerifier(PLAN, 0).update(same(T1="red wire"))
        self.assertEqual(v.state, "PASS")
        self.assertEqual(v.expected, {"T1": "red wire"})

    def test_agreeing_and_wrong_fails_in_one_look(self):
        v = CrossCheckVerifier(PLAN, 0).update(same(T1="blue wire"))
        self.assertEqual(v.state, "FAIL")
        self.assertEqual(v.errors, [{"slot": "T1", "kind": "wrong_part", "expected": "red wire",
                                     "observed": "blue wire"}])

    def test_a_part_where_none_belongs_fails(self):
        v = CrossCheckVerifier(PLAN, 0).update(same(T1="red wire", T3="blue wire"))
        self.assertEqual((v.state, v.errors[0]["kind"], v.errors[0]["slot"]), ("FAIL", "unexpected", "T3"))

    def test_agreeing_and_empty_is_incomplete(self):
        v = CrossCheckVerifier(PLAN, 1).update(same(T1="red wire"))
        self.assertEqual((v.state, v.missing), ("INCOMPLETE", ["T2"]))

    def test_a_fail_still_lists_empty_slots(self):
        v = CrossCheckVerifier(PLAN, 1).update(same(T1="blue wire"))
        self.assertEqual((v.state, v.missing), ("FAIL", ["T2"]))

    def test_disagreement_looks_again(self):
        v = CrossCheckVerifier(PLAN, 0).update(Look(obs(T1="red wire"), obs(T1="blue wire")))
        self.assertEqual(v.state, "VERIFYING")
        self.assertEqual(v.reason, "SAM and colour disagree: T1")

    def test_occluded_is_unknown(self):
        v = CrossCheckVerifier(PLAN, 0).update(Look(obs(occluded={"T1"}), obs()))
        self.assertEqual((v.state, v.reason), ("UNKNOWN", "can't see: T1"))

    def test_human_step_needs_the_worker(self):
        cc = CrossCheckVerifier(PLAN, 2)
        self.assertEqual(cc.update(same(T1="red wire", T2="blue wire")).state, "UNKNOWN")
        cc.confirm()
        self.assertEqual(cc.update(same(T1="red wire", T2="blue wire")).state, "PASS")


if __name__ == "__main__":
    unittest.main()
