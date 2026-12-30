# Third light: scored before any training (Dec 30, 2026)

Code at commit 1116bec, model `wire_model_two_lights.json` (fitted on the first light and the side lamp only).
Photos: `frames/set_20261230_third/` (kept local), 15 layouts not used before, 5 photos each, 450 hole checks,
labels checked by eye. Dimmer than the first light, similar paper colour, strong shadows on the other side.
"Could pass" = a sure answer that is wrong and is red, blue, yellow, black or "empty".

| | Could pass a wrong wire | All wrong | Not sure | Right |
|---|---|---|---|---|
| Old checker (fixed cutoffs, two witnesses) | 63 | 63 | 45 | 342 |
| Simple rule (cutoffs fitted on the two earlier sets) | 55 | 99 | 0 | 351 |
| Bayesian checker | 4 | 6 | 136 | 308 |

The 4: the green wire in hole 6 of layout 10, where no strip was traced beside a dark shadow. The 2 others: blue read as
green in layout 6. The errors come from 2 of 15 layouts, so the rates are rough.

    git checkout 1116bec
    $env:ASSEMVIO_BLOCK = "terminal_block_6.json"
    python scripts/fit_wire_model.py frames/set_20261230_third --score config/wire_model_6.json

## After one round of changes (same night)

A hole is called empty only where bare paper shows (`bayes.plug_area`, level from training plugs), and the model is
fitted on all three lights. These photos are now used up as a test. Trained on two lights, scored on the third:

| Scored on | Could pass a wrong wire | All wrong | Not sure | Right |
|---|---|---|---|---|
| Third light | 0 (was 4) | 2 (was 6) | 162 (was 136) | 286 of 450 |
| Side lamp | 0 | 0 | 98 (was 97) | 322 of 420 |
| First light | 1 (was 2) | 1 (was 2) | 260 (was 259) | 609 of 870 |
| All three known, layouts held out | 0 (was 4) | 0 (was 4) | 416 (was 389) | 1324 of 1740 |

"Was" is the same training without the bare-paper rule. The rule was written after seeing the third light's misses.

Light gate, checked and not added: refusing dim photos (paper gain) at the missed wire's level would also refuse 63 of the
71 other third-light photos and all 70 lamp photos. The share of shadowed paper does separate that layout (0.11, next
highest layout 0.05), but it is one example, and the cutoff could only be picked from it.
