"""One photo -> warped, paper-normalized board -> block pose -> plugged wires by terminal (shape.py), and the
debug drawings (used by scripts/perceive_photo.py and the mentor)."""
from pathlib import Path
import cv2
import numpy as np
from assemvio import hardware
from assemvio.block import Block, BlockUnsure, find_block
from assemvio.normalize import normalize_paper, warp_board
from assemvio.observe import Observation, Seen
from assemvio.shape import BOUNDARY, BOUNDARY_3, find_wires
from assemvio.camera import RigError
from assemvio.vision.rig import _fit, _gray

ROOT = Path(__file__).resolve().parents[2]


# Warped-board resolution both checks read. Camera 1 at zoom 250 gives rho ~5 px/mm (docs/HARDWARE.md); 6 keeps
# all of it without inventing much. 170 mm -> 1020 px.
SEG_PX_PER_MM = 6
REACH_MM = 15.0       # a wire end this far in front still counts: seen up to 9.1 mm (builder, Oct 29)
TRUTH = ROOT / "test_photos" / "truth.json"
PALETTE = [(0, 200, 255), (255, 0, 200), (0, 255, 0), (255, 128, 0), (128, 0, 255), (0, 128, 255)]
END_DOT, OTHER_DOT = (255, 0, 255), (160, 160, 160)   # debug image: the end that picks the terminal / the far end


def perceive(image, board, px_per_mm=SEG_PX_PER_MM, block=None, info=None, min_markers=None):
    """(Observation, rows, normalized board, block pose). rows: shape.find_wires' dicts, one per plugged lead.
    info: a dict to fill with what else this frame knew ("gains": the paper-normalization gains).
    min_markers: see rig._fit; None wants every marker."""
    block = block or Block.load()
    found, H_board2img = _fit(_gray(image), board, min_markers)
    norm, gains, why = normalize_paper(warp_board(image, H_board2img, board, px_per_mm), px_per_mm)
    if norm is None:
        raise RigError(f"paper normalization skipped this photo: {why}")
    if info is not None:
        info["gains"] = gains
    print("paper gains (BGR) " + " ".join(f"{g:.3f}" for g in gains))
    pose = find_block(norm, px_per_mm, board, block)
    if pose is None:
        raise RigError("terminal block not found (no green blob of its size)")
    print(pose)
    if not pose.ok:
        raise BlockUnsure(str(pose))   # don't assign wires to holes we can't number
    rows, occupied, scores = find_wires(norm, pose, block, px_per_mm, REACH_MM,
                                            BOUNDARY if set(board.markers) <= set(found) else BOUNDARY_3), {}, {}
    for r in rows:
        slot = r["terminal"]
        if slot and (slot not in scores or r["score"] > scores[slot]):    # two strips at one hole: higher score
            across = r["other_mm"][0] - r["end_mm"][0], r["other_mm"][1] - r["end_mm"][1]
            occupied[slot] = Seen(r["part"], float(np.degrees(np.arctan2(across[1], across[0])) % 180))
            scores[slot] = r["score"]
    return Observation(occupied, set(), scores), rows, norm, pose


def save_overlay(image, rows, px_per_mm, path):
    """The image with each traced strip drawn and labelled "part score". PNG at `path`."""
    out = image.copy()
    for i, r in enumerate(rows):
        color = PALETTE[i % len(PALETTE)]
        pts = np.round(r["path_mm"] * px_per_mm).astype(np.int32)
        cv2.polylines(out, [pts], False, color, 2, cv2.LINE_AA)
        cv2.putText(out, f"{r['part']} {r['score']:.2f}", (int(pts[-1][0]) + 6, int(pts[-1][1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)
    return path


def _draw_block(image, pose, block, px_per_mm, reach_mm=REACH_MM, bands=False):
    """The block's front edge (black), reach line (red) and hole lanes T1..Tn from the edge out to the reach
    line, in the block's own frame: they move and turn with it."""
    out = image.copy()
    p = lambda v: tuple(int(c) for c in np.round(np.asarray(v) * px_per_mm))
    half = block.pitch_mm / 2
    if bands:
        band = out.copy()
        for i, _ in enumerate(hardware.TERMINALS, 1):
            c = pose.hole_center(i, block)
            lane = [c - half * pose.u, c + half * pose.u, c + half * pose.u + reach_mm * pose.n,
                    c - half * pose.u + reach_mm * pose.n]
            cv2.fillPoly(band, [np.array([p(v) for v in lane], np.int32)], (255, 230, 200) if i % 2 else (200, 255, 230))
        out = cv2.addWeighted(band, 0.45, out, 0.55, 0)
    end = pose.p0 + pose.length_mm * pose.u
    cv2.line(out, p(pose.p0), p(end), (0, 0, 0), 1)                                          # front edge
    cv2.line(out, p(pose.p0 + reach_mm * pose.n), p(end + reach_mm * pose.n), (0, 0, 200), 1)  # reach limit
    for i, name in enumerate(hardware.TERMINALS, 1):
        c = pose.hole_center(i, block)
        cv2.line(out, p(c), p(c + 2 * pose.n), (0, 100, 0), 1)
        cv2.putText(out, name, p(c + (reach_mm + 3.5) * pose.n - 1.5 * pose.u), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 100, 0), 1, cv2.LINE_AA)
    return out


def answer_crop(norm, pose, block, px_per_mm, reach_mm=REACH_MM, margin_mm=10.0):
    """The normalized board around the block (its depth behind the front edge, the reach band in front, plus
    margin_mm), with the hole lanes and T1..Tn labels drawn: what the model sees in ANSWER mode."""
    drawn = _draw_block(norm, pose, block, px_per_mm, reach_mm, bands=True)
    corners = [pose.p0 - pose.depth_mm * pose.n, pose.p0 + pose.length_mm * pose.u - pose.depth_mm * pose.n,
               pose.p0 + reach_mm * pose.n, pose.p0 + pose.length_mm * pose.u + reach_mm * pose.n]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    h, w = drawn.shape[:2]
    x0, x1 = (int(np.clip(round(v * px_per_mm), 0, w)) for v in (min(xs) - margin_mm, max(xs) + margin_mm))
    y0, y1 = (int(np.clip(round(v * px_per_mm), 0, h)) for v in (min(ys) - margin_mm, max(ys) + margin_mm))
    return drawn[y0:y1, x0:x1].copy()


def draw_terminal_debug(image, pose, block, rows, px_per_mm, reach_mm=REACH_MM):
    """Hole lanes from the block's front edge out to the reach line, front edge and reach line, T1..Tn labels,
    and each wire's ends: END_DOT on the end that picks the terminal (with its terminal and distance),
    OTHER_DOT on the far end."""
    out = _draw_block(image, pose, block, px_per_mm, reach_mm, bands=True)
    p = lambda x, y: (round(x * px_per_mm), round(y * px_per_mm))
    for r in rows:
        if r["end_mm"] is None:
            continue
        cv2.circle(out, p(*r["other_mm"]), 4, OTHER_DOT, -1)
        ex, ey = p(*r["end_mm"])
        label = f"{r['terminal'] or 'none'} {r['dist_mm']:.1f}mm {r['part']}"
        cv2.putText(out, label, (ex + 9, ey + 4 + 14 * rows.index(r)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(out, (ex, ey), 5, END_DOT, -1)     # last, so nothing covers it
    return out
