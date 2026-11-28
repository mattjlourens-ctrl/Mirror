"""Thin metal rims capped at one, measured width.

A polished wire photographs as a bright core between dark edge lines, over a
soft shadow. The silhouette that keeps such a rim closed takes in part of that
shadow, unevenly: where the wire crosses a temple, a lens groove or a nose-pad
arm, the traced rim swells to twice its width, and elsewhere it thins.

Here the metal parts (appearance._metal_regions: thin, light, neutral, banded)
lose whatever lies further than half of a constant width (times CAP) from their
centre line. Nothing is added, so thin stretches stay as traced and a rim can't
break: a stroke of that radius around the centre line always remains.

- width: the median width of the traced metal (after faint-edge trimming it matches
  the photographed wire; the defects are local swellings, which a median ignores),
  never under MIN_WIDTH_PX so the rim survives meshing. The photo's high-contrast
  core can't measure it: a polished wire's bright centre is as light as a white
  backdrop, leaving only its dark edge lines;
- centre line: Zhang-Suen thinning of the traced metal region;
- junctions with non-metal material (an acetate brow, end pieces) keep their
  traced pixels within JUNCTION_PX, so a rim stays attached where it meets them;
  and only metal pixels are ever removed, never acetate.

Acetate, and frames without metal, are untouched. The caller checks the result is
still a sound frame.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from image_to_3d.appearance import _metal_regions

MIN_METAL_PX = 200       # less metal than this isn't worth redrawing
MIN_WIDTH_PX = 2.5       # a rim narrower than this can break when traced and meshed
JUNCTION_PX = 3
CAP = 1.25               # removed beyond CAP * width / 2 from the centre line


@dataclass(frozen=True)
class MetalRims:
    mask: np.ndarray
    evidence: dict


def _median_width(region):
    if region.sum() < 20:
        return None
    distance = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & region & (distance > 0.5)
    return float(2 * np.median(distance[ridge])) if ridge.any() else None


def regularize_metal_rims(image, mask):
    """MetalRims with metal parts capped at a constant width, or None if nothing changes."""
    try:
        from cv2 import ximgproc
    except ImportError:
        return None
    frame = mask > 0
    if not frame.any():
        return None
    xs = np.nonzero(frame)[1]
    rgb = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2RGB)
    metal = (_metal_regions(rgb, frame, xs.max() + 1 - xs.min()) > 0.5) & frame
    if metal.sum() < MIN_METAL_PX:
        return None

    traced = _median_width(metal)
    if traced is None:
        return None
    width = max(MIN_WIDTH_PX, traced)

    skeleton = ximgproc.thinning(metal.astype(np.uint8) * 255) > 0
    from_centre = cv2.distanceTransform((~skeleton).astype(np.uint8), cv2.DIST_L2, 5)
    other = frame & ~cv2.dilate(metal.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    near_other = cv2.dilate(other.astype(np.uint8), np.ones((2 * JUNCTION_PX + 1,) * 2, np.uint8)) > 0
    excess = metal & ~near_other & (from_centre > CAP * width / 2)

    redrawn = mask.copy()
    redrawn[excess] = 0
    if not excess.any():
        return None
    return MetalRims(redrawn, {"metal_px": int(metal.sum()), "width_px": round(width, 2),
                               "changed_px": int((redrawn != mask).sum())})
