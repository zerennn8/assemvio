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

**Gate.** rho_eff 3.4 to 3.55 was below the earlier 4.0, so the default `MIN_RHO_EFF` is now **3.3**
(builder's call). The margin is thin: the 3.39 re-measure clears it by 3%.

**Zoom gate threshold from data.** When RightSight reset the zoom, the board read about **1.95 px/mm**
(zoomed out); at the correct zoom it reads about **4.9 px/mm**. The two cluster far apart, so a gate threshold
anywhere well between them separates "zoom was reset" from "zoom is right". Where exactly to set it is the
builder's call.

## Light and color

- Frame brightness at zoom 250: 108 (mean grey, whole frame). Sharpness (Laplacian variance): 24.
- Paper gains to (190, 190, 190), BGR: **0.837, 0.929, 1.557**. The paper reads cyan: red is about 60% of
  blue. The same with `auto_wb` 1 or 0, so the lamp or the driver's white balance sets it, not the flag.
- Marker blacks look grey in the frame; contrast is enough for detection and the edge metric.

## Re-run

```
python scripts/camera_settings.py baseline-w --cam 1
python scripts/camera_settings.py save --cam 1 --zoom 250
python scripts/check_rig.py --live --cam 1
```
