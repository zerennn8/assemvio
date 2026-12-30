# Wire memory, and approvals that expire

**Why.** Every check reads the whole connector again and forgot what earlier checks saw. And a lead's approval kept
counting after the wire was swapped, if the camera still couldn't read that hole. Picked by the builder on Dec 30, 2026.

**What is kept.** For each wire (`assemvio/memory.py`, `wires` in `record.json`, "Each wire" in the PDF): when the camera
first and last read it right, the photo, and separately what is known now:

| Now | Meaning |
|---|---|
| seen | read right at the last check |
| remembered | can't be read now; was right earlier, and the hole looks the same |
| recheck | can't be read now, and the hole changed since, or the camera was gone |
| lead | rests on a lead's word |
| wrong, unread | wrong or missing; never read |

**Only "seen" is a camera pass.** Remembered wires don't pass a step. The check says "not sure" as before, and the screen
adds that the wire was right at step N, or changed since.

**What counts as changed.** The hole's plug and wire in two checked photos, compared in the connector's own frame.

- Hands passing through: only checked looks are compared, and those are still and have no hand in them.
- Shadows and nudges: paper is levelled first, and a wire up to 2 mm sideways is the same wire.
- Bumped camera or sheet: nothing changes, the corner markers put the picture back in place.
- Connector moved over 15 mm or turned over 15 degrees: every hole counts as changed.
- Slow drift adds up, because the first picture is the one compared with. No picture counts as changed.

## Measured

290 bench photos of Dec 29-30, 58 layouts, three lights (`scripts/score_memory.py`; layout 9 of the first set is left
out because its labels are in doubt). The limit was chosen on these same
photos, so expect worse on new ones. Layouts are real; the "swaps" pair up two layouts and nobody swapped a wire live.

| | Called changed |
|---|---:|
| Wire put in, moved or taken out by hand | 99 of 99 |
| Another colour in the same hole, any two layouts of a set | 1,636 of 1,638 |
| Those that are blue against green | 246 of 246 |
| Same still scene, photographed again | 29 of 1,392 |
| Wire left alone while another was handled | 53 of 137 |

- With a lead's approval simulated on them, 820 holes were wrong and unreadable in the later photo. The approval ended in
  818.
- The cost: of 33 approved wires left alone but still unreadable, 13 would call the lead again. Holes without an
  approval get exactly the verdict they got before, so "not sure" doesn't rise there.
- Camera bump and dimmer lamp are simulated, on October photos (`tests/test_memory.py`).

**Can't see:** a wire swapped for another of the same colour, a wire pulled back a little, or anything done after the
last check of a unit. Not run live yet.

**Left out on purpose:** letting a remembered, unchanged wire count as right. It would remove some "not sure" answers,
but it is a new way to pass, so it needs live swaps first.
