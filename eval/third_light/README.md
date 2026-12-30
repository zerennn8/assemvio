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
