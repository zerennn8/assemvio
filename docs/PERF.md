# Frame-loop timing (P4)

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
