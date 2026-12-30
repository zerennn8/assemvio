"""Save and re-apply the camera's UVC settings, so every capture run sees the same image.

    python scripts/camera_settings.py save [--cam 1] [--size 1920x1080] [--zoom N] [--lock-focus] [--out config/camera.json]
    python scripts/camera_settings.py baseline-w [--cam 1] [--size 1920x1080] [--config config/board_paper.json]

`save` opens the camera (DSHOW), reads every property below as the driver has it now (set them first in
the camera's own app, or Windows' camera settings) and writes config/camera.json. Capture code calls
apply_settings() right after opening: it sets each saved value, reads it back, and warns if the driver
didn't take it (UVC drivers silently ignore values they dislike, and auto modes override manual ones).

Zoom is the exception: it is stored and re-applied only when it was set with --zoom ("zoom_explicit"). A
zoom merely read back at save time (often 100 = 1x) would otherwise reset a zoom set elsewhere on every open.
Zoom here is always the camera's own CAP_PROP_ZOOM, never a software crop.

--lock-focus is for autofocus webcams: with the board in view and no hands, it lets autofocus settle, turns it
off, and stores that focus so every open re-applies it. Run it again if the camera or the board changes height.
"""
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `python scripts/camera_settings.py` finds the package
from assemvio.camera import CAMERA_CONFIG, DEFAULT_SIZE, measure_baseline_w, save  # noqa: E402


def main(argv):
    from assemvio.camera import _size_arg
    ap = argparse.ArgumentParser(prog="camera_settings.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("save", help="read the camera's properties into config/camera.json")
    sp.add_argument("--cam", type=int, default=1)
    sp.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH")
    sp.add_argument("--zoom", type=int, help="set CAP_PROP_ZOOM, store it, and re-apply it on every open")
    sp.add_argument("--lock-focus", action="store_true",
                    help="let autofocus settle on the board, then turn it off and re-apply that focus on every open")
    sp.add_argument("--out", default=str(CAMERA_CONFIG))
    bp = sub.add_parser("baseline-w", help="measure the marker edge width at zoom 100 into camera.json (edge_w_1x)")
    bp.add_argument("--cam", type=int, default=1)
    bp.add_argument("--size", type=_size_arg, default=DEFAULT_SIZE, metavar="WxH")
    bp.add_argument("--config", help="board config (default config/board_paper.json)")
    args = ap.parse_args(argv[1:])
    if args.cmd == "save":
        save(index=args.cam, size=args.size, path=args.out, zoom=args.zoom, focus_lock=args.lock_focus)
        return 0
    from assemvio.board import Board
    from scripts import check_rig
    board = Board.load(args.config or check_rig.DEFAULT_CONFIG)
    cap = check_rig.open_camera(args.cam, size=args.size)   # the saved exposure etc. apply, as in a real run
    try:
        measure_baseline_w(cap, board)
    except check_rig.RigError as e:
        print(f"FAIL: {e}")
        return 1
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
