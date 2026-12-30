"""Second witness. A segmenter flag alone can't fail a step: the second flag must come from a Judge.

judge(crop, slot, expected) looks at a board-space crop of one slot and answers:
  "mismatch" -> it agrees something is wrong; the flag counts at the judge's own rates, odds *= r_J/a_J
  "match"    -> it disagrees; a clean check at the judge's rates, odds *= (1-r_J)/(1-a_J)
  "unsure"   -> the slot becomes UNKNOWN for this check; we never alarm on a shrug
The real judge (the language model, vision) comes later. Two independent witnesses make the r/a update honest:
two flags from the same segmenter on the same still frame are not independent evidence.
"""
from typing import Literal, Protocol, runtime_checkable

Answer = Literal["match", "mismatch", "unsure"]
ANSWERS = ("match", "mismatch", "unsure")


@runtime_checkable
class Judge(Protocol):
    def judge(self, crop, slot: str, expected) -> Answer: ...   # expected: plan.Placement or None
