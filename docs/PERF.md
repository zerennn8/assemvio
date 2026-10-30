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

## Before (synchronous loop, Oct 30)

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
