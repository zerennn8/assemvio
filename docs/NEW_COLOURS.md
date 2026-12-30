# Teaching new wire colours, and the pushed-in check

Both are for the taped 6-hole row (`ASSEMVIO_BLOCK=terminal_block_6.json`), the one connector with a learned wire model.

## Teach a colour

No code changes. Photograph it, then refit on every set:

    $env:ASSEMVIO_BLOCK = "terminal_block_6.json"
    python scripts/capture_set.py --colours red,blue,yellow,green,orange,black --focus orange,black --count 15 --out frames/set_new
    python scripts/fit_wire_model.py frames/set_20261229 frames/set_20261229_lamp frames/set_20261230_third frames/set_new --out config/wire_model_6.json

The fit prints right / not sure / wrong per colour on layouts it wasn't fitted on. It won't save a model that gives more
wrong answers on the colours it already knew. Check it on a second, fresh set with `--score` before trusting it.

The scores below use the colour measurement of Dec 30 (8aa1855).

## A wire nobody taught

"I don't recognise the wire at terminal 3." The hole is "not sure": it can't pass, and it is never called empty. Two rules
(`bayes.unfamiliar`), either is enough:

- **Stand-ins.** The fit recolours the yellow wires in the training photos to orange and brown and learns those as colours
  nobody taught. A strip more like one of them than like any taught colour is unknown. Once a colour has real photos, its
  stand-in is dropped.
- **Too far out.** Under 1 in 1,000 real wires of the nearest class would look this unusual, by the Student-t's own tail.

| Untaught wire | Sure and wrong before | Now |
|---|---|---|
| Orange (recoloured photos) | 27 of 48 | 0 |
| Yellowish orange (recoloured) | 41 | 2 |
| Reddish orange (recoloured) | 3 | 0 |
| Brown (recoloured) | 21 | 0 |
| Black (recoloured) | 1 | 0 |
| Purple (recoloured) | 9 | 9, read as red |
| Real red, blue, yellow, green, each left out of the fit in turn | 9 of 1,005 (7 as "empty") | 1 |

What it costs, on layouts the model wasn't fitted on: right answers on taught wires go from 717 to 675 of 1,005 (yellow
198 to 162), and on empty holes from 693 to 687 of 735. No wrong answers before or after. 34 of the 1,005 taught wires are
told "I don't recognise". Trained on two lights and scored on the third, right answers go from 727 to 699 of 870, 326 to
326 of 420, and 306 to 286 of 450.

**Mahalanobis distance or Student-t tail?** Nearly the same rule: the tail is that distance turned into a probability that
allows for how few examples a class has. Set to refuse 1, 2 and 5% of right answers, plain Mahalanobis left 71, 56 and 40
of 216 wrong answers on untaught wires and the tail left 79, 69 and 49. In a light it hadn't seen, Mahalanobis refused
3.3, 8.3 and 23.9% of right answers and the tail 3.1, 6.2 and 14.8%. Neither is enough alone, because orange is not far from yellow. The
stand-ins do most of the work.

Limits: the orange and brown tests use the same recolouring as the stand-ins, so they are the easy case; yellowish orange
and purple are fairer. Rules and cutoffs were picked on these photos. A purple stand-in fixed purple in a trial but cost
about 40 more right answers; nobody here has a purple wire yet. Real orange and brown wires have not been tried.

## Pushed in

A wire standing off the block shows paper between the block and its black plug (`shape.seat_gaps`). From
`seat_gap_mm` (0.8) on, the hole can't pass and the worker hears "Push the wire at terminal 3 fully in."

| Wires moved out by | Passed before | Pass now | Told to push it in |
|---|---|---|---|
| 0 mm (as photographed) | 135 of 201 | 134 | 1 |
| 0.5 mm | 130 | 126 | 7 |
| 1 mm | 126 | 3 | 195 |
| 2 mm | 120 | 0 | 199 |
| 3 mm | 104 | 0 | 196 |

Measured before 8aa1855. On all 290 usable photos as taken (1,740 holes, layouts held out): 1,324 right / 416 not sure / 0 wrong before, 1,320 /
420 / 0 with it. The moved rows score one photo of each of 58 layouts with the shipped model, which was fitted on them.

The moved wires are simulated: the photo's wires are shifted away from the block, the gap filled
with paper colour and a dark pin drawn across it.
The cutoff was picked on these photos. It needs real ones.

## What an overhead 1080p webcam can't see (about 5 pixels per mm)

- A loose strand: 0.1 to 0.25 mm, about one pixel or less.
- Whether the metal is gripped inside the hole, or a gap under about 0.8 mm.
- White insulation on white paper: no contrast. It needs a darker sheet.
- Resistor values: the colour bands are 2 to 3 pixels wide.

## Real photos needed

1. Orange and black: 15 layouts to teach, then 15 others to score.
2. Wires pulled out about 1, 2 and 3 mm, and the same ones pushed in: about 10 of each.
3. The still-owed fourth set of the four known colours, which also tests the 0.8 mm cutoff on seated wires.
