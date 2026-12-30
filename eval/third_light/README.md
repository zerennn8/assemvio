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

## Why green was "not sure" (later on Dec 30, provisional)

The saved model gave its own average green wire only 92.5% in the "edge" measurement (blue 7.5%); "across" gave it 100%.
Of 195 green "not sure" answers (layouts held out, before the bare-paper rule), "across" was sure of green in 172 where
"edge" was not, nearly always torn with blue. Cause: "edge" used log G/B and log R/G. A green or blue wire is almost black in red, where a few
grey levels swing the log, so both classes were very wide in R/G (spread 0.80 and 0.69) and overlapped. "edge" now uses
G - B and R - G as shares of paper-white. The 95% bar and the "both must agree" rule are unchanged.

| Trained on the others, scored on | Could pass a wrong wire | All wrong | Not sure | Of those green |
|---|---|---|---|---|
| Third light | 0 (was 0) | 0 (was 2) | 144 (was 162) | 67 (was 65) |
| Side lamp | 0 (was 0) | 0 (was 0) | 94 (was 98) | 70 (was 70) |
| First light | 0 (was 1) | 0 (was 1) | 139 (was 260) | 19 (was 32) |
| All three known, layouts held out | 0 (was 0) | 0 (was 0) | 326 (was 416) | 152 (was 201) |

Provisional: these photos were already used for tuning, and this form was the best of five tried on them. It does not
fix green in a light the model has not seen: there nearly every green is still "not sure".
