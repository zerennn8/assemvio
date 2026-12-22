"""Per-frame colour normalization from a patch of blank paper on the board.

Lamp, white balance and exposure drift, and the HSV colour thresholds (wire colours) and the shape check both see the
drift. The board has a blank paper patch at a fixed spot; scaling each channel so that patch reads
(190, 190, 190) puts every frame on the same colour footing. 190, not 255, keeps headroom so bright parts
(white labels, glare) don't clip when the gains are above 1.
"""
import cv2
import numpy as np

PAPER_PATCH_MM = (120, 40, 130, 50)   # x0, y0, x1, y1 in board mm: clear of the markers, battery park and ruler
PAPER_TARGET = 190.0
# A hand, a wire or a shadow edge over the patch shows up as spread. Sensor noise on paper is a few levels.
# Design call (yours to tune on real frames): 12 levels of per-channel standard deviation.
MAX_PATCH_STD = 12.0
# A hand covering the whole patch is uniform (low std) but dark. Paper under any usable light reads well above
# this, so a lower mean means "not paper"; it also caps the gain at 190/60 = 3.2. Also your call to tune.
MIN_PAPER_MEAN = 60.0


# Above this gain the paper reads under 190/2.5 = 76 in some channel and colour starts to guess. It was 2.2 (Oct
# 30), which silenced colour on four labelled photos: under the cyan lamp red alone needs 2.22-2.42 while blue
# and green need ~1.3-1.7. Measured Dec 22 by darkening the test photos with added sensor noise: up to 2.6 the only
# misread is one that already happens at 2.16 (a shadow beside a shroud, docs/HARDWARE.md); another photo starts
# misreading at 2.7. Simulated dimming, one rig: re-check on real dim frames before raising it.
MAX_GAIN = 2.5


def too_dim(gains):
    """True if any channel needed a gain above MAX_GAIN to bring the paper to its target."""
    return gains is not None and float(np.max(gains)) > MAX_GAIN


def warp_board(frame, H_board2img, board, px_per_mm):
    """The frame resampled to a top-down view of the board, px_per_mm pixels per mm. H_board2img maps board mm -> image px."""
    S = np.diag([px_per_mm, px_per_mm, 1.0])
    return cv2.warpPerspective(frame, S @ np.linalg.inv(H_board2img),
                               (round(board.width_mm * px_per_mm), round(board.height_mm * px_per_mm)))


def paper_gains(warped, px_per_mm, patch_mm=PAPER_PATCH_MM, target=PAPER_TARGET, max_std=MAX_PATCH_STD):
    """(gains, None) with gains = target / channel mean of the paper patch, or (None, why) to skip the frame."""
    x0, y0, x1, y1 = (round(v * px_per_mm) for v in patch_mm)
    crop = warped[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < (y1 - y0) or crop.shape[1] < (x1 - x0):
        return None, "paper patch is outside the image"
    flat = crop.reshape(-1, 1 if crop.ndim == 2 else crop.shape[2]).astype(np.float64)
    mean, std = flat.mean(0), flat.std(0)
    if std.max() > max_std:
        return None, f"paper patch occluded (std {std.max():.0f} > {max_std:g})"
    if mean.min() < MIN_PAPER_MEAN:
        return None, f"paper patch occluded (too dark: {mean.min():.0f} < {MIN_PAPER_MEAN:g})"
    return target / mean, None


def apply_gains(warped, gains):
    scaled = warped.astype(np.float64) * (gains if warped.ndim == 3 else gains[0])
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def normalize_paper(warped, px_per_mm, **kw):
    """(normalized image, gains, None), or (None, None, why) when the patch can't be trusted this frame."""
    gains, why = paper_gains(warped, px_per_mm, **kw)
    if gains is None:
        return None, None, why
    return apply_gains(warped, gains), gains, None


class PaperNormalizer:
    """normalize_paper with memory. A frame whose patch is occluded (high std) or too dark is normalized with
    the last good gains instead of being dropped: the light doesn't change in the second a hand is over the
    patch. Until one good frame has been seen, such a frame is still skipped (None, None, why)."""
    def __init__(self):
        self.gains = None

    def __call__(self, warped, px_per_mm, **kw):
        """(image, gains, why): why None for fresh gains, "reused last gains (...)" when the last good ones stood in."""
        gains, why = paper_gains(warped, px_per_mm, **kw)
        if gains is not None:
            self.gains = gains
            return apply_gains(warped, gains), gains, None
        if self.gains is None:
            return None, None, why
        return apply_gains(warped, self.gains), self.gains, f"reused last gains ({why})"
