# Blur gate, Oct 29: not shipped

Asked: a threshold k on w / w_1x (w_1x = 1.30 px) that puts oct29_144845 and oct29_145611 (called blurred)
above every sharp truth frame. Rule: gap < 0.2 means no gate.

w = median 10-90% edge width over the 4 ArUco markers (`scripts/check_rig.edge_width`, 48 profiles each).
All 4 markers were found in every frame, so the Laplacian fallback never applies. It is listed anyway
(variance of the 8 px/mm warped board, block box + 5 mm).

| frame | w px | w / w_1x | Laplacian var |
|---|---|---|---|
| 01_baseline.png | 1.854 | 1.426 | |
| 02_block_moved.png | 1.948 | 1.498 | |
| 03_overnight_static.png | 2.041 | 1.570 | |
| 04_edge_shadow.png | 2.034 | 1.565 | |
| oct29_140515.png | 2.042 | 1.571 | 9.6 |
| oct29_140517.png | 2.069 | 1.592 | 10.6 |
| oct29_140527.png | 2.048 | 1.575 | 9.9 |
| oct29_140556.png | 1.983 | 1.525 | 9.6 |
| oct29_140558.png | 2.012 | 1.547 | 9.9 |
| oct29_140624.png | 1.993 | 1.533 | 11.4 |
| oct29_140626.png | 2.017 | 1.551 | 11.4 |
| oct29_144512.png | 2.157 | 1.659 | 3.0 |
| oct29_144703.jpg | 1.955 | 1.504 | 3.8 |
| **oct29_144845.jpg** | 1.927 | **1.482** | 3.7 |
| oct29_144847.png | 1.873 | 1.440 | 3.3 |
| oct29_145116.png | 2.160 | 1.662 | 2.8 |
| **oct29_145611.jpg** | 2.070 | **1.592** | 2.5 |

The two "blurred" frames sit inside the sharp range (1.426 to 1.662). The smallest blurred ratio is 1.482 and
the largest sharp one is 1.662, so the gap is 1.482 - 1.662 = **-0.180**. No k separates them. Gap < 0.2, so the
gate is not shipped. The Laplacian doesn't separate them either: 144845 reads 3.7, and the sharp 144847 and
145116 read 3.3 and 2.8.

Every frame measures w at about 1.4 to 1.7 times w_1x, so either w_1x = 1.30 came from a different setup or
the whole set is equally soft. fe824bd puts the 144845/145611 failure on colour reading red 2 mm inside
T2 (truth T3). This data doesn't show blur as the cause.
