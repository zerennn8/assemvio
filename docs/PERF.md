# Frame-loop timing (P4)

> **Historical record.** Written before Dec 22, 2026, when Assemvio still used hosted models that it no longer
> depends on. For how it works now, see the [README](../README.md).

Measured with `python scripts/perf_demo.py --seconds 60` (assemvio/perf.py). Real ViewGate and render() on a
replayed 1920x1080 photo (`test_photos/oct29_144847.png`) at 30 fps; fake SAM (0.5 s), fake Spark (0.8 s),
fake speak (50 ms per character), fake compiler that always fails (learn falls back to camera-only). No API
calls. Headless: no `imshow`, so `render` is `render()` only.

Items:
- **frame**: everything the loop does with one frame (gate, mentor, render, key handling), camera wait excluded.
  This is what decides whether the window freezes; it is the number the < 50 ms target is held to.
- **render**: `render()` alone.
- **sam / spark / speak**: one fake call each. **spark_ask**: `Mentor.ask` (Spark + speaking the answer).
  **learn_look / learn_finish**: Learner.start's look, Learner.finish (compile + merge + speak).

## Before (synchronous loop, Oct 30), first run

Linux container, Python 3.11. Keys are scripted on the clock but read one per frame, so with the loop this
slow they ran late and the L at 30 s never came within the 60 s (no learn rows).

| item | n | p50 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|
| frame | 139 | 28.1 | 1285.1 | 3786.6 |
| render | 139 | 1.0 | 1.5 | 30.3 |
| sam | 2 | 500.3 | 500.3 | 500.3 |
| spark | 2 | 800.2 | 800.3 | 800.3 |
| spark_ask | 2 | 2500.6 | 2500.6 | 2500.6 |
| speak | 44 | 1250.2 | 1292.8 | 1700.3 |

139 frames in 60 s instead of ~1800: every speak() and SAM call stops the camera loop.

**Correction:** that first run had two bugs in the perf driver, not in the demo: after the 2-step plan
finished, `mentor.start()` ran on every frame because `done` was never reset (hence the 44 speaks), and the
L key at 30 s collided with the `?` typed at 30 s. Fixed in P4-5 (L at 35 s, narration at 40 s). Rerun of
the same synchronous loop, the before-numbers to compare against:

| item | n | p50 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|
| frame | 557 | 22.2 | 32.1 | 3130.4 |
| learn_finish | 1 | 2800.7 | 2800.7 | 2800.7 |
| learn_look | 1 | 500.2 | 500.2 | 500.2 |
| render | 557 | 0.8 | 1.1 | 26.7 |
| sam | 11 | 500.2 | 500.4 | 500.4 |
| spark | 3 | 800.2 | 800.2 | 800.2 |
| spark_ask | 3 | 2500.5 | 2500.6 | 2500.6 |
| speak | 32 | 1000.3 | 1700.2 | 2800.2 |

557 frames in 60 s (~9 fps). Note the frame p95 (32 ms) is under 50 ms *even here*: a 3 s freeze is one
long frame among few, so p95 hides it. Frames delivered and the max are the honest freeze signals.

## After (P4-5: worker thread, `--async --sam-s 3`)

`python scripts/perf_demo.py --seconds 60 --async --sam-s 3`. SAM fake is now 3 s. Worker rows are timed per
job kind (`sam`, `spark`, `speak`, `learn` = Learner.start or finish); `spark_ask` is now only the submit.

| item | n | p50 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|
| frame | 1801 | 22.4 | 26.6 | 47.0 |
| learn | 1 | 3000.2 | 3000.2 | 3000.2 |
| render | 1801 | 0.8 | 0.9 | 24.6 |
| sam | 10 | 3000.1 | 3000.2 | 3000.2 |
| spark | 3 | 800.1 | 800.1 | 800.1 |
| spark_ask | 3 | 0.0 | 0.1 | 0.1 |
| speak | 16 | 1275.2 | 1700.1 | 1700.2 |

**Target met: frame p95 26.6 ms < 50 ms**, max 47.0 ms, 1801 frames in 60 s (the full 30 fps) while SAM
takes 3 s. Render alone stays ~1 ms.

Seen in this run, not tuned away:
- `learn` ran once (the look), not twice: the L look sat in the one queue behind a 3 s SAM job and speech,
  so it hadn't landed when the scripted narration was typed at 40 s; those keys went to the commands
  instead. On a real rig the worker types after seeing "Narration:" appear, but with one worker a learn look
  can wait up to one SAM call plus one sentence.
- Speech waits behind SAM on the same thread: the instruction after a check is heard up to 3 s late here.
- Headless: no `cv2.imshow`; a real window adds its own cost per frame. Not measured on Windows.

## After P4b (two lanes, coalesced speech; `--async --sam-s 3`, Oct 30)

`python scripts/perf_demo.py --seconds 60 --async --sam-s 3`. Perception lane: SAM, Spark, learn. Speech
lane: speak, one utterance at a time, queued lines coalesced (P4b-3). L now starts the narration at once
(P4b-1), so this run is the first where learn ran both its look and its finish. New rows `<kind>_wait`:
ms from submit to the job starting on its lane; `speak_wait` is the speech start latency.

| item | n | p50 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|
| frame | 1800 | 27.3 | 34.3 | 58.0 |
| learn | 2 | 1500.4 | 2850.3 | 3000.3 |
| learn_wait | 2 | 19.9 | 37.6 | 39.6 |
| render | 1800 | 1.1 | 1.5 | 27.0 |
| sam | 11 | 3000.2 | 3002.8 | 3003.0 |
| sam_wait | 11 | 0.2 | 0.6 | 0.9 |
| spark | 3 | 800.2 | 800.2 | 800.2 |
| spark_ask | 3 | 0.1 | 0.1 | 0.1 |
| spark_wait | 3 | 1.6 | 2.1 | 2.1 |
| speak | 18 | 1550.4 | 3000.3 | 3000.4 |
| speak_wait | 18 | 0.2 | 1373.2 | 1375.5 |

| measure | value |
|---|---:|
| frames delivered | 1800 in 60 s (30 fps) |
| frame p95 | 34.3 ms (< 50 ms) |
| frame max | 58.0 ms |
| speech start latency p95 (`speak_wait`) | 1373.2 ms |

- **Frame target still met** (p95 34.3 ms). The max went over 50 ms once (58.0 ms) and p95 rose from 26.6 ms;
  with two worker threads plus the loop on this container's CPU, that's within run-to-run noise, not tuned.
- **Speech start p95 is 1.37 s, and it isn't SAM.** Median `speak_wait` is 0.2 ms: a line never waits behind
  a 3 s SAM job any more. The tail is speech waiting for *speech*: one utterance at a time on the speech lane,
  so a line that arrives while another (~1.3 s fake) is being said waits for it to finish. Lines arriving in
  that wait are merged into the queued utterance instead of queueing separately.
- `speak_wait` counts from the coalesced job's submit, so a line that was queued earlier and then merged has
  waited longer than its row shows. It undercounts the oldest line's wait.
- Fake speak is 50 ms per character, so the longer coalesced utterances raise `speak` p95 (3.0 s).
- Headless Linux. Windows not measured.

## Zoom gate: apparent marker px/mm (zoom-gate, Nov 1)

`python scripts/zoom_report.py` measures every camera frame in `frames/` (debug drawings `*_ends`, `*_overlay`, `*_sam` are skipped; a frame without a board would be listed as such, none is). *apparent* = mean marker side in px / 30 mm, what the gate now reads. *corrected* = the same times `edge_w_1x` / measured edge width, what the gate used to read.

The old bar was 3.3 on *corrected*: correct frames read 2.77 to 3.41, so a correctly zoomed camera tripped it. On *apparent* the clusters are far apart:

| group | frames | apparent min | apparent max | corrected min | corrected max |
|---|---|---|---|---|---|
| zoomed out (builder: 12:01, 12:02) | 8 | 1.94 | 1.95 | 1.63 | 1.67 |
| correct (builder: 12:18) | 3 | 4.90 | 4.90 | 2.77 | 2.90 |
| all other frames | 74 | 1.95 | 4.92 | 1.63 | 3.41 |

Threshold = midpoint of 1.95 (max zoomed out) and 4.90 (min correct) = **3.425 px/mm**. `ASSEMVIO_MIN_PX_PER_MM` overrides it.

Note: the builder named 11:56 as correctly zoomed, but there is no 11:56 frame, and the 11:57 frame (`mentor_20261030-115702_step1.png`) reads 1.95, with the 12:00 frames: zoomed out too. All 14 frames saved between 11:57 and 12:02 are at 1.94 to 1.95.

All frames:

| frame | apparent | corrected | note |
|---|---|---|---|
| 20261028-223633.png | 4.77 | 3.34 |  |
| 20261028-223642.png | 4.77 | 3.27 |  |
| 20261028-223643.png | 4.77 | 3.26 |  |
| learn_20261030-121408.png | 4.91 | 2.85 |  |
| learn_20261030-121431.png | 4.90 | 2.85 |  |
| learn_20261030-121804.png | 4.90 | 2.90 | correct (builder) |
| learn_20261030-121816.png | 4.90 | 2.79 | correct (builder) |
| mentor_20261028-235636_step1.png | 4.91 | 3.19 |  |
| mentor_20261028-235641_step1.png | 4.92 | 3.19 |  |
| mentor_20261028-235645_step1.png | 4.92 | 3.24 |  |
| mentor_20261028-235716_step2.png | 4.91 | 3.25 |  |
| mentor_20261028-235720_step2.png | 4.91 | 3.28 |  |
| mentor_20261028-235744_step2.png | 4.91 | 3.18 |  |
| mentor_20261028-235748_step2.png | 4.91 | 3.23 |  |
| mentor_20261028-235802_step2.png | 4.91 | 3.28 |  |
| mentor_20261028-235837_step2.png | 4.91 | 3.22 |  |
| mentor_20261029-140515_step1.png | 4.91 | 3.13 |  |
| mentor_20261029-140517_step1.png | 4.91 | 3.08 |  |
| mentor_20261029-140523_step1.png | 4.91 | 3.14 |  |
| mentor_20261029-140527_step1.png | 4.91 | 3.11 |  |
| mentor_20261029-140556_step1.png | 4.92 | 3.22 |  |
| mentor_20261029-140558_step1.png | 4.91 | 3.17 |  |
| mentor_20261029-140624_step1.png | 4.92 | 3.20 |  |
| mentor_20261029-140626_step1.png | 4.92 | 3.17 |  |
| mentor_20261029-144512_step1.png | 4.90 | 2.95 |  |
| mentor_20261029-144545_step1.png | 4.91 | 3.15 |  |
| mentor_20261029-144553_step1.png | 4.91 | 2.89 |  |
| mentor_20261029-144601_step1.png | 4.91 | 2.98 |  |
| mentor_20261029-144603_step1.png | 4.91 | 2.91 |  |
| mentor_20261029-144703_step1.png | 4.91 | 3.23 |  |
| mentor_20261029-144717_step1.png | 4.91 | 3.06 |  |
| mentor_20261029-144835_step1.png | 4.91 | 3.37 |  |
| mentor_20261029-144845_step2.png | 4.91 | 3.29 |  |
| mentor_20261029-144847_step2.png | 4.91 | 3.41 |  |
| mentor_20261029-145102_step1.png | 4.91 | 2.91 |  |
| mentor_20261029-145113_step2.png | 4.90 | 2.87 |  |
| mentor_20261029-145116_step2.png | 4.91 | 2.95 |  |
| mentor_20261029-145450_step1.png | 4.91 | 2.97 |  |
| mentor_20261029-145501_step1.png | 4.91 | 2.98 |  |
| mentor_20261029-145511_step1.png | 4.90 | 2.92 |  |
| mentor_20261029-145522_step1.png | 4.91 | 2.97 |  |
| mentor_20261029-145525_step1.png | 4.90 | 2.95 |  |
| mentor_20261029-145537_step2.png | 4.91 | 3.05 |  |
| mentor_20261029-145541_step2.png | 4.91 | 3.11 |  |
| mentor_20261029-145553_step2.png | 4.91 | 3.01 |  |
| mentor_20261029-145556_step2.png | 4.91 | 2.92 |  |
| mentor_20261029-145611_step2.png | 4.92 | 3.04 |  |
| mentor_20261029-145613_step2.png | 4.91 | 2.99 |  |
| mentor_20261029-173920_step1.png | 4.90 | 2.65 |  |
| mentor_20261029-173935_step1.png | 4.91 | 2.58 |  |
| mentor_20261029-173950_step1.png | 4.90 | 2.63 |  |
| mentor_20261029-174010_step1.png | 4.90 | 2.70 |  |
| mentor_20261029-174030_step1.png | 4.90 | 2.79 |  |
| mentor_20261029-174050_step1.png | 4.90 | 2.78 |  |
| mentor_20261029-174052_step1.png | 4.91 | 2.77 |  |
| mentor_20261029-174109_step1.png | 4.91 | 2.87 |  |
| mentor_20261029-174126_step2.png | 4.91 | 2.82 |  |
| mentor_20261029-174251_step1.png | 4.90 | 2.48 |  |
| mentor_20261029-174325_step2.png | 4.90 | 2.75 |  |
| mentor_20261029-174407_step2.png | 4.90 | 2.90 |  |
| mentor_20261030-115702_step1.png | 1.95 | 1.63 |  |
| mentor_20261030-115731_step2.png | 1.95 | 1.66 |  |
| mentor_20261030-120039_step1.png | 1.95 | 1.72 |  |
| mentor_20261030-120041_step1.png | 1.95 | 1.71 |  |
| mentor_20261030-120056_step1.png | 1.95 | 1.65 |  |
| mentor_20261030-120058_step1.png | 1.95 | 1.65 |  |
| mentor_20261030-120111_step1.png | 1.94 | 1.66 | zoomed out (builder) |
| mentor_20261030-120114_step1.png | 1.94 | 1.66 | zoomed out (builder) |
| mentor_20261030-120127_step2.png | 1.95 | 1.66 | zoomed out (builder) |
| mentor_20261030-120129_step2.png | 1.95 | 1.67 | zoomed out (builder) |
| mentor_20261030-120145_step2.png | 1.95 | 1.64 | zoomed out (builder) |
| mentor_20261030-120148_step2.png | 1.94 | 1.63 | zoomed out (builder) |
| mentor_20261030-120202_step2.png | 1.95 | 1.66 | zoomed out (builder) |
| mentor_20261030-120206_step2.png | 1.95 | 1.64 | zoomed out (builder) |
| mentor_20261030-120439_step1.png | 4.90 | 3.07 |  |
| mentor_20261030-120514_step1.png | 4.90 | 2.87 |  |
| mentor_20261030-120516_step1.png | 4.91 | 3.18 |  |
| mentor_20261030-120537_step1.png | 4.91 | 3.17 |  |
| mentor_20261030-120552_step2.png | 4.91 | 3.07 |  |
| mentor_20261030-120554_step2.png | 4.91 | 3.07 |  |
| mentor_20261030-120604_step2.png | 4.91 | 3.16 |  |
| mentor_20261030-120606_step2.png | 4.91 | 2.97 |  |
| mentor_20261030-120627_step2.png | 4.91 | 3.09 |  |
| mentor_20261030-121342_step1.png | 4.91 | 2.87 |  |
| mentor_20261030-121845_step1.png | 4.90 | 2.77 | correct (builder) |
