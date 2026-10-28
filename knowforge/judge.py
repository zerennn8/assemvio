"""Second witness. A segmenter flag alone can't fail a step: the second flag must come from a Judge.

judge(crop, slot, expected) looks at a board-space crop of one slot and answers:
  "mismatch" -> it agrees something is wrong; the flag counts
  "match"    -> it disagrees; counts as a clean check at the judge's own rates (r_judge, a_judge)
  "unsure"   -> the slot becomes UNKNOWN for this check; we never alarm on a shrug
The real judge (Muse Spark, vision) comes later. Two independent witnesses make the r/a update honest:
two flags from the same segmenter on the same still frame are not independent evidence.
"""
from typing import Literal, Protocol, runtime_checkable

Answer = Literal["match", "mismatch", "unsure"]
ANSWERS = ("match", "mismatch", "unsure")


@runtime_checkable
class Judge(Protocol):
    def judge(self, crop, slot: str, expected) -> Answer: ...   # expected: plan.Placement or None
