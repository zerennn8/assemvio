"""assemvio/crosscheck.py: one shape check look + the colour witness on the same frame decide a step."""
import unittest

from assemvio.crosscheck import CrossCheckVerifier, Look, disagreements, merged
from assemvio.observe import Observation, Seen
from assemvio.plan import Plan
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
        # Black wires (shrouds are black) and parts that aren't wires: colour can't see them by construction.
        self.assertEqual(disagreements(obs(T1="black wire", T3="diode"), obs()), [])

    def test_occupancy_first_shape_without_a_colour_takes_the_witness_colour(self):
        # Builder, Oct 29: compare which terminals hold a wire; colour from the shape check's body if it has one, else colour.
        shape, colour = obs(T2="wire"), obs(T2="red wire")
        self.assertEqual(disagreements(shape, colour), [])
        self.assertEqual({s: o.part for s, o in merged(shape, colour).occupied.items()}, {"T2": "red wire"})

    def test_sams_own_colour_wins_when_present(self):
        self.assertEqual(merged(obs(T2="red wire"), obs(T2="red wire")).occupied["T2"].part, "red wire")
        self.assertEqual(merged(obs(T4="black wire"), obs()).occupied["T4"].part, "black wire")

    def test_an_uncoloured_shape_wire_colour_cant_find_is_an_occupancy_disagreement(self):
        self.assertEqual(disagreements(obs(T2="wire"), obs()), ["T2"])

    def test_two_colours_that_differ_disagree(self):
        self.assertEqual(disagreements(obs(T1="black wire"), obs(T1="blue wire")), ["T1"])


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

    def test_an_uncoloured_shape_wire_with_a_red_witness_passes(self):
        self.assertEqual(CrossCheckVerifier(PLAN, 0).update(Look(obs(T1="wire"), obs(T1="red wire"))).state, "PASS")

    def test_disagreement_looks_again(self):
        v = CrossCheckVerifier(PLAN, 0).update(Look(obs(T1="red wire"), obs(T1="blue wire")))
        self.assertEqual(v.state, "VERIFYING")
        self.assertEqual(v.reason, "shape and colour disagree: T1")

    def test_occluded_is_unknown(self):
        v = CrossCheckVerifier(PLAN, 0).update(Look(obs(occluded={"T1"}), obs()))
        self.assertEqual((v.state, v.reason), ("UNKNOWN", "can't see: T1"))

    def test_human_step_needs_the_worker(self):
        cc = CrossCheckVerifier(PLAN, 2)
        self.assertEqual(cc.update(same(T1="red wire", T2="blue wire")).state, "UNKNOWN")
        cc.confirm()
        self.assertEqual(cc.update(same(T1="red wire", T2="blue wire")).state, "PASS")



class UnsureTests(unittest.TestCase):
    """P2-8: a shape score under shape_min_score, or a disagreement still there on the recheck -> UNSURE naming
    the terminal."""

    def scored(self, score, **slots):
        o = obs(**slots)
        return Look(Observation(o.occupied, set(), {s: score for s in slots}), obs(**slots))

    def test_shape_min_score_is_in_the_config(self):
        import json
        from pathlib import Path
        from assemvio import hardware
        cfg = json.loads((Path(__file__).resolve().parent.parent / "config" / "terminal_block.json").read_text())
        self.assertEqual(cfg["shape_min_score"], 0.5)
        self.assertEqual(hardware.SHAPE_MIN_SCORE, 0.5)

    def test_a_low_shape_score_is_unsure_naming_the_terminal(self):
        v = CrossCheckVerifier(PLAN, 0).update(self.scored(0.3, T1="red wire"))
        self.assertEqual(v.state, "UNSURE")
        self.assertIn("T1", v.reason)
        self.assertNotEqual(v.state, "PASS")

    def test_a_score_at_the_limit_passes(self):
        self.assertEqual(CrossCheckVerifier(PLAN, 0).update(self.scored(0.5, T1="red wire")).state, "PASS")

    def test_a_disagreement_is_verifying_first_then_unsure_on_the_recheck(self):
        look = Look(obs(T1="red wire"), obs(T1="blue wire"))
        v = CrossCheckVerifier(PLAN, 0)
        self.assertEqual(v.update(look).state, "VERIFYING")
        u = v.update(look, recheck=True)
        self.assertEqual(u.state, "UNSURE")
        self.assertIn("T1", u.reason)


if __name__ == "__main__":
    unittest.main()
