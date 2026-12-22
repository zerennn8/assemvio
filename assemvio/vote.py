"""State of one vote (mentor.Mentor): the fresh looks so far and the clock bookkeeping.

shape and colour disagreed on a terminal; the mentor then takes VOTE_FRAMES fresh frames, each a full check
(the shape check + colour + cross-check), and CrossCheckVerifier.vote() decides each terminal by majority. This object only
counts: captures made, when the last one was, and how long the vote has waited for a clear view.
"""
from dataclasses import dataclass, field


@dataclass
class Vote:
    tick: float            # clock at the last frame the vote saw (to add up the waiting)
    last_capture: float    # clock when the previous look was taken: the first fresh frame is measured from it
    split: str = ""        # the terminals that disagreed, "T2, T3", for the words if the vote can't finish
    captured: int = 0
    waited: float = 0.0    # seconds spent without a clear view
    looks: list = field(default_factory=list)
    first: object = None   # the look that disagreed: part of the scene the looks must agree on

    def __post_init__(self):
        if self.last_capture is None:
            self.last_capture = self.tick
