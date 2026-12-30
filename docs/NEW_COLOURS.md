# Teaching new wire colours, and the pushed-in check

Both are for the taped 6-hole row (`ASSEMVIO_BLOCK=terminal_block_6.json`), the one connector with a learned wire model.

## Teach a colour

No code changes. Photograph it, then refit on every set:

    $env:ASSEMVIO_BLOCK = "terminal_block_6.json"
    python scripts/capture_set.py --colours red,blue,yellow,green,orange,black --focus orange,black --count 15 --out frames/set_new
    python scripts/fit_wire_model.py frames/set_20261229 frames/set_20261229_lamp frames/set_20261230_third frames/set_new --out config/wire_model_6.json

The fit prints right / not sure / wrong per colour on layouts it wasn't fitted on. It won't save a model that gives more
wrong answers on the colours it already knew. Check it on a second, fresh set with `--score` before trusting it.

**Until a colour is taught, don't use wires of it.** Usually the checker says "not sure", but not always. Fitted without
one of the four colours and shown it, on real photos: a sure wrong answer on 0 of 265 red, 0 of 243 blue, 8 of 240 yellow,
2 of 251 green. Yellow wires recoloured to a yellowish orange passed as yellow on 33 of 48 simulated photos; a mid orange
on 1 of 48. A rule that refuses colours unlike any it knows was tried and dropped: the settings that caught most of these
also turned 240 to 340 of 1,324 right answers into "not sure".

With recoloured photos as stand-ins for training, orange, black or grey, each added alone, gave no wrong answers and
cost at most 18 more "not sure" of 1,740 on the known colours. Black and grey taught together were mostly "not sure" about each other, so
teach orange and black first. The stand-in black and grey have a brown tint, so only real photos settle those two.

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

On all 290 usable photos as taken (1,740 holes, layouts held out): 1,324 right / 416 not sure / 0 wrong before, 1,320 /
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
