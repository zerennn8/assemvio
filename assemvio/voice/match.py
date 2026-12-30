"""Was that one of the commands? Asked of the sound itself, not of the recognizer's spelling.

The recognizer spells short words badly ("Canil." for "Cancel."), though the right letters are often a close second. So
for a short utterance every command phrase is scored against the recognizer's own frame-by-frame probabilities (CTC),
over the whole utterance: extra words before or after cost as much as wrong ones. A phrase counts only if it is
nearly as likely as the best free spelling, and clearly likelier than any phrase that means something else.
"""
import numpy as np

from . import commands

MAX_GAP = 8.0    # log probability. In the tuning set commands stayed under 8 and other speech over 16 (docs/VOICE.md)
MIN_LEAD = 2.0
END_MARKS = (".", ",", "!", "?")


class Phrase:
    """All ways the vocabulary can spell one phrase, as one table to run the CTC best path through."""

    def __init__(self, text, kind, vocab, blank):
        self.text, self.kind = text, kind
        target = "\u2581" + text.replace(" ", "\u2581")   # the vocabulary marks a word's start with this
        n = len(target)
        # A state is "a token was just said" (arc) or "nothing, at this point of the phrase" (one per position).
        arcs = [(i, i + len(t), k) for k, t in enumerate(vocab) for i in range(n)
                if t and target.startswith(t.lower(), i)]
        arcs += [(n, n + 1, k) for k, t in enumerate(vocab) if t in END_MARKS]
        points = range(n + 2)
        self.tokens = np.array([k for _, _, k in arcs] + [blank] * len(points))
        begin = np.array([i for i, _, _ in arcs] + [-1] * len(points))
        end = np.array([j for _, j, _ in arcs] + list(points))
        is_arc = np.arange(len(begin)) < len(arcs)
        # from (row) -> to (column)
        into_arc = (end[:, None] == begin[None, :]) & is_arc[None, :]
        into_arc &= ~(is_arc[:, None] & (self.tokens[:, None] == self.tokens[None, :]))   # the same token twice needs a blank between
        into_blank = (end[:, None] == end[None, :]) & ~is_arc[None, :]
        self.steps = np.where(into_arc | into_blank | np.eye(len(begin), dtype=bool), 0.0, -np.inf)
        self.first = np.where((is_arc & (begin == 0)) | (~is_arc & (end == 0)), 0.0, -np.inf)
        self.last = np.where(end >= n, 0.0, -np.inf)

    def score(self, logprobs):
        """Log probability of the best path that says exactly this phrase."""
        emit = logprobs[:, self.tokens]
        at = self.first + emit[0]
        for row in emit[1:]:
            at = (at[:, None] + self.steps).max(axis=0) + row
        return float((at + self.last).max())


def phrases(vocab, blank):
    return [Phrase(p, kind, vocab, blank) for kind, ps in commands.PHRASES.items() for p in ps]


def rank(logprobs, table):
    """(gap to the free spelling, lead over the best other meaning, phrase) of the best phrase."""
    scored = sorted(((p.score(logprobs), p) for p in table), key=lambda s: s[0], reverse=True)
    top, best = scored[0]
    other = next((s for s, p in scored if p.kind != best.kind), -np.inf)
    return float(logprobs.max(axis=1).sum()) - top, top - other, best


def match(logprobs, table):
    """The phrase that was said, or None."""
    gap, lead, best = rank(logprobs, table)
    return best.text if gap <= MAX_GAP and lead >= MIN_LEAD else None
