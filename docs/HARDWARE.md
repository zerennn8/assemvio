# Hardware: camera rig

Measured Oct 28, 2026 on the paper board (`config/board_paper.json`), lamp on, Logi Sync app closed
(its background services still running).

## Camera

- Camera index 1, DirectShow. Asked for MJPG 1920x1080; the driver delivers **YUY2 1920x1080**.
- Overhead, board seen upside down (the homography doesn't care).
- UVC settings live in `config/camera.json` (untracked, per machine). `open_camera` applies them and
  warns on any read-back mismatch; none at this calibration.

## Logi MeetUp: stop RightSight resetting the zoom

The camera is a Logi MeetUp. Its RightSight auto-framing resets the zoom, which undoes the chosen zoom
mid-session. Closing the Logi Sync app is not enough; its background services keep running. Disable them
for the event from an **admin** PowerShell:

```powershell
foreach ($s in 'LogiSyncHandler','LogiSyncMiddleware','LogiSyncProxy') {
    Stop-Service -Name $s -Force
    Set-Service  -Name $s -StartupType Disabled
}
```

**Restore after the event** (check each service's original startup type first with
`Get-Service LogiSync* | Select Name, StartType` and put it back if it differs from Automatic):

```powershell
foreach ($s in 'LogiSyncHandler','LogiSyncMiddleware','LogiSyncProxy') {
    Set-Service   -Name $s -StartupType Automatic
    Start-Service -Name $s
}
```

## Height

The camera was lowered from roughly 61 cm to roughly 30 cm. Measured from the markers at zoom 100:

$$h = \frac{1080}{1.70\,\rho_{100}} = \frac{1080}{1.70 \times 1.983} \approx 320\ \text{mm}$$

The 1.70 is the vertical field of view per unit height assumed by that formula, not measured here.
No height is hardcoded anywhere; every number below comes from the markers.

## Zoom sweep (camera's own CAP_PROP_ZOOM, 3 s settle, median of 15 frames)

`edge_w_1x` = 1.299 px (zoom 100, `camera_settings.py baseline-w`). rho_eff = rho × edge_w_1x / w.

| zoom | rho (px/mm) | w (px) | rho_eff (px/mm) | markers | min marker margin (px) |
|-----:|------------:|-------:|----------------:|:-------:|-----------------------:|
|  100 | 1.983 | 1.308 | 1.969 | 4/4 | 365 |
|  150 | 2.973 | 1.461 | 2.643 | 4/4 | 278 |
|  200 | 3.963 | 1.596 | 3.225 | 4/4 | 190 |
|  250 | 4.955 | 1.815 | 3.550 | 4/4 | 104 |

Re-measured at 250 under the saved settings: w 1.898, rho_eff **3.392**. Run-to-run spread in w is about 5%.

Digital zoom here is not free and not useless: from 100 to 250, rho grows 2.5x and w grows 1.4x, so rho_eff
grows 1.8x. The sensor has more detail than the 1080-row output carries.

**Chosen zoom: 250.** Rule: lowest zoom whose rho_eff is within 5% of the best, with all 4 markers and
margin. Only 250 is within 5% of its own 3.55. The margin shrinks by about 87 px per 50 zoom steps, so 300
would leave the markers about 17 px from the frame edge.

**Rig check (`check_rig.py`), Oct 28.** rho_eff 3.4 to 3.55 was below the earlier 4.0, so `MIN_RHO_EFF`
in `assemvio/vision/rig.py` is **3.3** (builder's call). This is still the bar `check_rig.py` holds the rig to.
It is **superseded as the live zoom gate** (see below): the edge-width-corrected value reads about 3.3 when the
zoom is right, so it left no headroom.

## Zoom gate (`ViewGate`, `assemvio/mentor.py`)

- **What it measures:** apparent marker px per board mm, `marker_px_per_mm(gray, markers, board)`: the mean
  marker side in px over `marker_size_mm`. The gate calls it **without** `baseline_w`, so no edge-width
  correction. `scripts/zoom_report.py` prints both the raw and the corrected value.
- **Data behind it** (Oct 30, `frames/`, table in `docs/PERF.md`): zoomed-out frames read about **1.95 px/mm**
  and correctly zoomed ones about **4.9 px/mm**.
- **Threshold, as defined in code:**

  ```python
  MIN_PX_PER_MM = 3.425   # (1.95 + 4.90) / 2
  MIN_PX_ENV = "ASSEMVIO_MIN_PX_PER_MM"
  ```

- **Override:** set `ASSEMVIO_MIN_PX_PER_MM` to a number. If it is unset or not a number, `MIN_PX_PER_MM` is used.
  A `min_px_per_mm` passed to `ViewGate(...)` wins over both.
- **When tripped:** the view is not ready with reason `"Camera zoomed out: fix zoom"`. The gate checks this
  first, since no wait will fix it. A "check" asked for while zoomed out is refused, not queued. The status bar
  shows `zoom <px/mm>`, and every change of the gate's state is logged with the px/mm.
- **Auto re-apply** (`assemvio/zoomfix.py`, `ZoomRecovery`): told every frame whether the gate is tripped,
  it re-applies `camera.json`'s zoom at most once every `REAPPLY_S = 5.0` s. After `MAX_FAILED = 3`
  re-applies that did not clear the gate, it stops and says `"Camera zoomed out: check Logi auto-framing"`
  (at most every `SAY_S = 10.0` s). Once the gate clears, the counters reset.

## Camera dropouts

- `camera.LiveCamera` treats 3 failed reads in a row, or one read over 5 s, as a lost camera. It reopens the same
  index every 2 s with `open_camera`, so size, exposure and saved zoom are applied again.
- The window stays up: `q` and typing work, `n` and `L` do nothing. A check asked for before the dropout is dropped
  and the worker is told to press `n` again.
- It reopens by index. If Windows gives that index to another camera, that one is opened; the marker gate then
  refuses every check, but the right camera needs a restart.
- `check_rig.py --live` still stops when the camera does.

## Light and color

- Frame brightness at zoom 250: 108 (mean grey, whole frame). Sharpness (Laplacian variance): 24.
- Paper gains to (190, 190, 190), BGR: **0.837, 0.929, 1.557**. The paper reads cyan: red is about 60% of
  blue. The same with `auto_wb` 1 or 0, so the lamp or the driver's white balance sets it, not the flag.
- **Light limit** (`normalize.MAX_GAIN = 2.5`): if any channel needs a higher gain, the colour witness abstains and
  the window says "Light too dim". It was 2.2, which the cyan lamp's red channel alone passed (2.22-2.42) on four
  labelled photos. With the test photos darkened in software, a further photo starts to misread at 2.7.
- **Known misread, any light:** the brown shadow beside a black shroud can join the red wire's blob and move its end
  one terminal over (`oct29_144845`, `oct29_145611`). The shape check disagrees there, so the step ends "not sure", not PASS.
- Marker blacks look grey in the frame; contrast is enough for detection and the edge metric.

## A new webcam

`config/camera.json` belongs to one camera. For a new one, put the board in view with hands out, then (N from
`--list`; 100 is no zoom on Logitech cameras):

```
python scripts/check_rig.py --list
python scripts/camera_settings.py save --cam N --zoom 100 --lock-focus
python scripts/camera_settings.py baseline-w --cam N
python scripts/check_rig.py --live --cam N
```

`--lock-focus` stops an autofocus lens from hunting when a hand comes in; a fixed-focus camera just says there is
nothing to lock. Tested with a simulated camera only (Dec 22), not yet on a real webcam.

## Re-run

```
python scripts/camera_settings.py baseline-w --cam 1
python scripts/camera_settings.py save --cam 1 --zoom 250
python scripts/check_rig.py --live --cam 1
```
