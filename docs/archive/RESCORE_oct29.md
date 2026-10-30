# Re-score, Oct 29 (cache replay, 0 SAM calls, 0 Spark calls)

Branch overnight, HEAD at fe824bd. Colour witness (colour.py) and cross-check (crosscheck.py) re-scored on every
frame with a cached SAM response. Scratch scripts are not in the repo.

## Scope
- 42 distinct frames (test_photos copies are byte-identical to frames/ and counted once).
- 16 have truth, 26 are scored for margins and agreement only.
- 3 frames have no SAM cache and were skipped: 20261028-223642, 20261028-223643, 03_overnight_static.
- missed = truth slot not seen. wrong = slot seen with another part. extra = slot seen, not in truth.
  A wire read in the wrong slot is one miss plus one extra.

## Result
| witness | missed | wrong | extra |
|---|---|---|---|
| colour | 2 | 0 | 2 |
| SAM | 0 | 0 | 0 |
| cross-check (merged) | 0 | 0 | 0 |

- Colour reads red in T2 on 144845 and 145611 (truth T3). Margin in T2 on 144845 is 2.08 mm: a confident
  misread, not a near miss. Its red blob sits at x ~ 71 mm, 4 to 6 mm from SAM's wire. The images show a
  red-brown smear left of the wire; not confirmed in the mask.
- The cross-check flags T2,T3 on both, so it goes to VERIFYING and never passes colour's wrong slot. On a still
  scene where colour stays wrong it stays VERIFYING until the recheck budget runs out.
- Colour's earlier sweep (0/0/0) was tuned on its own frames. On the 3 new frames it fails 2 of 3.

## Frames with truth (16)
Truth: r red, b blue. Errors: -T3 missed, +T2 extra. Margin is colour/SAM, "." = not assigned.

| frame | truth | col | SAM | x-chk | flags | margin mm col/SAM |
|---|---|---|---|---|---|---|
| 28-223633 | T2r T3b | ok | ok | ok | - | T2 1.95/1.92 T3 2.20/2.05 |
| 28-235720 s2 | T2r T3b | ok | ok | ok | - | T2 1.27/1.28 T3 0.82/1.02 |
| 29-140515 s1 | T2r | ok | ok | ok | - | T2 2.23/2.41 |
| 29-140517 s1 | T2r | ok | ok | ok | - | T2 2.32/2.44 |
| 29-140523 s1 | T2r | ok | ok | ok | - | T2 2.32/2.52 |
| 29-140527 s1 | T2r | ok | ok | ok | - | T2 2.18/2.38 |
| 29-140556 s1 | empty | ok | ok | ok | - | - |
| 29-140558 s1 | empty | ok | ok | ok | - | - |
| 29-140624 s1 | T2r | ok | ok | ok | - | T2 2.14/2.20 |
| 29-140626 s1 | T2r | ok | ok | ok | - | T2 1.92/2.00 |
| 29-144512 s1 | T2r | ok | ok | ok | - | T2 1.89/2.05 |
| 29-144703 s1 | T2r | ok | ok | ok | - | T2 0.18/1.83 |
| 29-144845 s2 | T3r T4b | -T3 +T2 | ok | ok | T2,T3 | T2 2.08/. T3 ./1.55 T4 1.96/1.78 |
| 29-144847 s2 | T3r T4b | ok | ok | ok | - | T3 0.41/1.01 T4 2.40/2.35 |
| 29-145116 s2 | T3r T4b | ok | ok | ok | - | T3 0.64/1.94 T4 1.50/2.06 |
| 29-145611 s2 | T3r T4b | -T3 +T2 | ok | ok | T2,T3 | T2 1.26/. T3 ./2.51 T4 0.41/2.04 |

## Frames without truth (26)
Colour and SAM agree on every one (no flags). Agreement is not truth.

| frame | truth | col | SAM | x-chk | flags | margin mm col/SAM |
|---|---|---|---|---|---|---|
| 28-235636 s1 | - | - | - | - | - | T2 1.44/2.47 |
| 28-235641 s1 | - | - | - | - | - | T2 1.34/2.49 |
| 28-235645 s1 | - | - | - | - | - | T2 1.54/1.72 |
| 28-235716 s2 | - | - | - | - | - | T2 1.29/1.26 T3 1.03/1.03 |
| 28-235744 s2 | - | - | - | - | - | T2 1.45/1.34 T3 1.79/1.78 |
| 28-235748 s2 | - | - | - | - | - | T2 1.44/1.40 T3 1.74/1.68 |
| 28-235802 s2 | - | - | - | - | - | T2 1.14/1.08 T3 1.56/1.49 |
| 28-235837 s2 | - | - | - | - | - | T2 1.16/1.34 T3 1.77/1.72 |
| 29-144545 s1 | - | - | - | - | - | T2 1.34/1.57 T3 2.22/2.48 |
| 29-144553 s1 | - | - | - | - | - | T3 2.53/1.93 |
| 29-144601 s1 | - | - | - | - | - | T2 1.22/1.58 T3 2.25/2.04 |
| 29-144603 s1 | - | - | - | - | - | T2 1.35/1.92 T3 2.39/2.47 |
| 29-144717 s1 | - | - | - | - | - | T2 0.80/2.51 |
| 29-144835 s1 | - | - | - | - | - | T3 0.98/1.23 |
| 29-145102 s1 | - | - | - | - | - | T3 2.03/2.25 |
| 29-145113 s2 | - | - | - | - | - | T3 0.49/2.06 T4 1.43/2.01 |
| 29-145450 s1 | - | - | - | - | - | T7 1.61/1.99 |
| 29-145501 s1 | - | - | - | - | - | T1 2.27/2.25 |
| 29-145511 s1 | - | - | - | - | - | T5 1.45/1.58 |
| 29-145522 s1 | - | - | - | - | - | T3 2.07/2.29 |
| 29-145525 s1 | - | - | - | - | - | T3 1.67/2.15 |
| 29-145537 s2 | - | - | - | - | - | T2 2.08/1.91 T3 1.38/2.31 |
| 29-145541 s2 | - | - | - | - | - | T2 1.51/2.07 T3 1.24/2.01 |
| 29-145553 s2 | - | - | - | - | - | T3 1.66/2.30 T7 1.34/1.83 |
| 29-145556 s2 | - | - | - | - | - | T3 2.22/2.48 T7 1.66/2.00 |
| 29-145613 s2 | - | - | - | - | - | T3 2.43/2.35 T4 1.37/2.49 |

## New frames
- test_photos/oct29_144703.jpg, oct29_144845.jpg, oct29_145611.jpg: 123 to 128 KB each, entries in truth.json.
- Truth by eye, sockets counted from the hole-1 end, 8 columns visible: 144703 red T2; 144845 and 145611
  red T3, blue T4. 145611 is motion-blurred, so least certain.
- Not downscaled. Full-size JPEG q90 gives the PNG's colour slots and ends within 0.5 mm. Every downscale
  (0.75, 0.667, 0.5; PNG and JPEG) moved the block pose, and 0.5 PNG (297 KB) changed colour on 145611.
- Tests: SAM's recorded ends land in the eyeballed holes; the cross-check flags T2,T3 on the two blurred frames;
  colour-alone-matches-truth on those two is expectedFailure (colour bug not fixed).

## Margin bias check (not triggered)
| witness | wires | median margin mm | min | signed offset median |
|---|---|---|---|---|
| colour | 60 | 1.55 | 0.18 | +0.52 |
| SAM | 60 | 2.00 | 1.01 | +0.25 |
| pooled | 120 | 1.86 | | |

- All medians are above 1.0 mm, so no systematic bias is reported. hole1_mm was not touched.
- Caveats: hole1_mm was fitted on many of these same frames, so margins are in-sample (SAM's min 1.01 is the
  fit's worst case by construction). The 60 wires are repeated stills of about a dozen placements.
