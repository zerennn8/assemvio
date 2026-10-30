"""Check the camera rig from the printed board.

    python scripts/check_rig.py frame.png [config/board_paper.json]   # one saved frame
    python scripts/check_rig.py --list                                # delivered resolution of cameras 0-4
    python scripts/check_rig.py --live [--cam N] [--zoom N] [--baseline-w PX] [--min-rho-eff R] [--min-rows N] [--config PATH]   # live overlay, 's' saves to frames/, 'q' quits

rho is the camera's pixels per board mm measured along the printed ruler. A digital zoom raises rho without
adding detail, so the only gate is rho_eff = rho * edge_w_1x / w, with w the 10-90% edge width across the markers
and edge_w_1x the same width at zoom 100 (camera_settings.py baseline-w). It fails (exit 1) if rho_eff is below
--min-rho-eff (default MIN_RHO_EFF, 3.3), there is no baseline, the config has no ruler, or any of the board's markers isn't found in the frame. The ruler's ends and length come
from the config, so a different ruler needs no code change. Live mode and file mode share one rho
computation (rig_report -> _fit). The overlay shows the raw warped board beside the paper-normalized one.
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/check_rig.py` finds the package
from assemvio.redact import redact  # noqa: E402
from assemvio.board import Board  # noqa: E402
from assemvio.camera import CAMERA_CONFIG, DEFAULT_SIZE, MIN_ROWS, RigError, ZOOM_SETTLE_S, _size_arg, list_cameras, load_camera_json, open_camera, set_zoom  # noqa: E402
from assemvio.vision.rig import DEFAULT_CONFIG, MIN_RHO_EFF, NO_BASELINE, rho_ok, rig_report, run_live  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser(prog="check_rig.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("frame", nargs="?", help="saved frame (file mode)")
    ap.add_argument("config_pos", nargs="?", metavar="config", help="board config (file mode)")
    ap.add_argument("--config", help="board config (default config/board_paper.json)")
    ap.add_argument("--live", action="store_true", help="live camera overlay")
    ap.add_argument("--list", action="store_true", help="list cameras 0-4 and their delivered resolution")
    ap.add_argument("--cam", type=int, default=0, help="camera index for --live")
    ap.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH",
                    help="resolution to request (default 1920x1080); 4K only if you say 3840x2160")
    ap.add_argument("--zoom", type=int, help="set the camera's own zoom (CAP_PROP_ZOOM) after open; never a crop")
    ap.add_argument("--baseline-w", type=float,
                    help="edge width in px at zoom 100 (default: edge_w_1x from config/camera.json)")
    ap.add_argument("--min-rho-eff", type=float, default=MIN_RHO_EFF, metavar="R",
                    help=f"fail below this effective px per board mm (default {MIN_RHO_EFF:g})")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS,
                    help="fewest frame rows --live accepts (default 1080); rho decides pass/fail")
    args = ap.parse_args(argv[1:])
    if args.live + args.list + (args.frame is not None) != 1:
        ap.error("give exactly one of: a frame file, --live, --list")

    if args.list:
        list_cameras(size=args.size)
        return 0
    cam_json = load_camera_json(CAMERA_CONFIG)
    baseline = args.baseline_w if args.baseline_w is not None else cam_json.get("edge_w_1x")
    try:
        board = Board.load(args.config or args.config_pos or DEFAULT_CONFIG)
        if args.live:
            cap = open_camera(args.cam, min_rows=args.min_rows, size=args.size)
            if args.zoom is not None:
                set_zoom(cap, args.zoom)
            zoom_changed = args.zoom is not None or (cam_json.get("zoom_explicit") and "zoom" in cam_json.get("props", {}))
            try:
                return run_live(cap, board, baseline_w=baseline, settle_s=ZOOM_SETTLE_S if zoom_changed else 0.0,
                                min_rho_eff=args.min_rho_eff)
            finally:
                cap.release()
                cv2.destroyAllWindows()
        image = cv2.imread(args.frame, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"can't read {args.frame}")
            return 1
        r = rig_report(image, board, baseline_w=baseline)
        if r["error"]:
            raise RigError(r["error"])
        w = f"{r['w']:.2f} px" if r["w"] is not None else "n/a"
        if r["rho_eff"] is None:
            print(f"rho = {r['rho']:.3f} px/mm  w = {w}  rho_eff n/a  FAIL: "
                  + (NO_BASELINE if not baseline else "no marker edge measured"))
            return 1
        ok = rho_ok(r, args.min_rho_eff)
        print(f"rho = {r['rho']:.3f} px/mm  w = {w}  rho_eff = {r['rho_eff']:.3f} px/mm  "
              f"{'PASS' if ok else 'FAIL'} (need rho_eff >= {args.min_rho_eff:g})")
        return 0 if ok else 1
    except RigError as e:
        print(redact(f"FAIL: {e}"))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
