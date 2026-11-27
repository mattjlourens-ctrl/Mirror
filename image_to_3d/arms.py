"""Separate photographed temple arms from the front frame in an angled photo.

(The procedural temples of the model are built in temples.py.)

In a three-quarter view the temples run away from the hinges towards the
camera. Traced as part of the silhouette they stretch its bounding box, and an
arm that passes in front of a lens cuts that lens's opening in two, so the
analysis can't find a lens pair. This repair:

1. measures how far every frame pixel is from the large openings (lenses or
   pieces of lenses);
2. removes thin, elongated parts beyond the front region: temple arms. Rims,
   bridge, brow and end pieces all lie close to an opening;
3. fits each removed arm's axis where it meets the front region, and merges two
   openings only when what separates them is a thin band lying on that axis
   (the same arm, seen in front of the lens), and their convex hull adds almost
   no other material.

Nothing is invented: a merged lens is the region the two visible pieces and the
arm between them already outline. If no arm is found, or the separator isn't
the arm, the repair proposes nothing.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from image_to_3d.mesh import mask_to_polygons, working_to_image

MIN_PIECE_FRACTION = 0.02     # of the largest opening: smaller gaps aren't lens pieces
FRONT_REACH = 0.4             # of the lens size (sqrt of the largest opening's area)
MIN_ARM_ELONGATION = 3.0      # length / thickness
MIN_ARM_LENGTH = 0.6          # of the lens size
MAX_ARM_THICKNESS = 0.25      # of the lens size
ARM_FIT_REACH = 0.8           # lens sizes beyond the front region used to fit the arm's axis
AXIS_SLACK_PX = 3.0
MAX_ARM_TURN = 20.0           # degrees between an arm and its part seen in front of a lens
STUB_CLEARANCE_PX = 4.0       # an arm stub is removed only this far from the merged lens
MAX_OTHER_MATERIAL = 0.05     # of the merged hull: frame material that isn't the arm


@dataclass(frozen=True)
class TempleSeparation:
    mask: object
    evidence: dict


def _openings(mask):
    """Opening rasters (image pixels) of the traced silhouette, largest first."""
    polygons = mask_to_polygons(mask) if mask.any() else []
    scale, offset = working_to_image(mask)
    pieces = []
    for polygon in polygons:
        for ring in polygon.interiors:
            opening = affinity.affine_transform(Polygon(ring), [scale[0], 0, 0, scale[1], offset[0], offset[1]])
            raster = np.zeros(mask.shape, np.uint8)
            cv2.fillPoly(raster, [np.round(np.asarray(opening.exterior.coords)).astype(np.int32)], 1)
            pieces.append(raster > 0)
    pieces.sort(key=lambda piece: -piece.sum())
    if not pieces:
        return []
    return [piece for piece in pieces if piece.sum() >= MIN_PIECE_FRACTION * pieces[0].sum()]


def _arms(mask, reach, front, size):
    """[(pixels, thickness, axis point, axis direction)] for each temple-like part beyond the front."""
    far = ((mask > 0) & (reach > front)).astype(np.uint8)
    count, labels = cv2.connectedComponents(far, connectivity=8)
    arms = []
    for label in range(1, count):
        part = labels == label
        thickness = 2 * float(np.percentile(
            cv2.distanceTransform(np.pad(part, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1][part], 95))
        points = np.column_stack(np.nonzero(part)[::-1]).astype(np.float32)
        (_, _), (w, h), _ = cv2.minAreaRect(points)
        length = max(w, h)
        if (thickness > MAX_ARM_THICKNESS * size or length < MIN_ARM_LENGTH * size
                or length < MIN_ARM_ELONGATION * max(thickness, 1.0)):
            continue
        near = part & (reach <= front + ARM_FIT_REACH * size)
        fit = np.column_stack(np.nonzero(near)[::-1]).astype(np.float32)
        if len(fit) < 10:
            continue
        vx, vy, x0, y0 = cv2.fitLine(fit, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        arms.append((part, thickness, np.array((x0, y0)), np.array((vx, vy))))
    return arms


def _on_axis(shape, arm):
    _, thickness, point, direction = arm
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    offset = np.abs((xs - point[0]) * direction[1] - (ys - point[1]) * direction[0])
    return offset <= thickness / 2 + AXIS_SLACK_PX


def separate_temples(mask):
    """TempleSeparation with arms removed and arm-split lenses merged, or None."""
    pieces = _openings(mask)
    if len(pieces) < 2:
        return None
    size = float(np.sqrt(pieces[0].sum()))
    union = np.zeros(mask.shape, bool)
    for piece in pieces:
        union |= piece
    reach = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 3)
    front = FRONT_REACH * size
    arms = _arms(mask, reach, front, size)
    if not arms:
        return None

    result = mask.copy()
    for part, *_ in arms:
        result[part] = 0
    merged = []
    used = set()
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if i in used or j in used:
                continue
            both = (pieces[i] | pieces[j]).astype(np.uint8)
            hull = np.zeros(mask.shape, np.uint8)
            cv2.fillPoly(hull, [cv2.convexHull(cv2.findNonZero(both))], 1)
            separator = (hull > 0) & ~(both > 0) & (result > 0)
            if not separator.any():
                continue
            band = _band(separator, arms, mask.shape)
            if band is None:
                continue
            axis, record = band
            other = separator & ~axis
            if other.sum() <= MAX_OTHER_MATERIAL * hull.sum() and _splits(pieces[i], pieces[j], axis):
                result[separator] = 0
                result[_stub(hull > 0, axis, record.pop("arm"), result)] = 0
                used |= {i, j}
                merged.append({"pieces_px": [int(pieces[i].sum()), int(pieces[j].sum())],
                               "separator_px": int(separator.sum()),
                               "other_material": round(float(other.sum() / hull.sum()), 4), **record})
    from image_to_3d.segmentation import clean_mask
    result = clean_mask(_largest(result))
    evidence = {"arms": [{"pixels": int(part.sum()), "thickness_px": round(thickness, 1),
                          "direction": [round(float(v), 3) for v in direction]}
                         for part, thickness, _, direction in arms],
                "merged_lenses": merged, "lens_size_px": round(size, 1)}
    return TempleSeparation(result, evidence)


def _band(separator, arms, shape):
    """(axis raster, evidence) when the separator is an arm seen in front of a lens, else None.

    The separator must be a thin, straight band, as thick as one of the arms,
    pointing the same way (arms bend, so within MAX_ARM_TURN) and lined up with
    where that arm was cut off.
    """
    points = np.column_stack(np.nonzero(separator)[::-1]).astype(np.float32)
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    thickness = 2 * float(np.percentile(
        cv2.distanceTransform(np.pad(separator, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1][separator], 95))
    if max(w, h) < MIN_ARM_ELONGATION * max(thickness, 1.0):
        return None
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction, point = np.array((vx, vy)), np.array((x0, y0))
    for part, arm_thickness, _, arm_direction in arms:
        turn = np.degrees(np.arccos(min(1.0, abs(float(direction @ arm_direction)))))
        if turn > MAX_ARM_TURN or not 0.5 <= thickness / arm_thickness <= 1.6:
            continue
        # The arm's end nearest the separator must lie on the band's line.
        ys, xs = np.nonzero(part)
        ends = np.column_stack((xs, ys)).astype(np.float32)
        nearest = ends[np.argmin(np.linalg.norm(ends - point, axis=1))]
        offset = abs((nearest[0] - point[0]) * direction[1] - (nearest[1] - point[1]) * direction[0])
        if offset > arm_thickness:
            continue
        axis = _on_axis(shape, (None, thickness, point, direction))
        return axis, {"band_thickness_px": round(thickness, 1), "turn_deg": round(turn, 1),
                      "end_offset_px": round(float(offset), 1), "arm": part}
    return None


def _stub(lens, axis, arm, mask):
    """The arm between the merged lens and where the arm was cut off.

    Only on the arm's side of the lens (the hinge end, across the lens, stays)
    and only further than STUB_CLEARANCE_PX from the lens, so the rim it
    crosses stays whole.
    """
    clearance = cv2.distanceTransform((~lens).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(lens)
    centre = np.array((xs.mean(), ys.mean()))
    ays, axs = np.nonzero(arm)
    towards = np.array((axs.mean(), ays.mean())) - centre
    grid_y, grid_x = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    arm_side = (grid_x - centre[0]) * towards[0] + (grid_y - centre[1]) * towards[1] > 0
    return (mask > 0) & axis & arm_side & (clearance > STUB_CLEARANCE_PX)


def _splits(first, second, axis):
    """The two pieces lie on opposite sides of the arm's band."""
    count, labels = cv2.connectedComponents((~axis).astype(np.uint8), connectivity=4)
    sides = lambda piece: set(np.unique(labels[piece & ~axis])) - {0}
    a, b = sides(first), sides(second)
    return bool(a) and bool(b) and not (a & b)


def _largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 2:
        return mask
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = np.zeros_like(mask)
    for label in range(1, count):  # drop only crumbs the arm removal cut loose
        if label == main or stats[label, cv2.CC_STAT_AREA] > 0.05 * stats[main, cv2.CC_STAT_AREA]:
            keep[labels == label] = 255
    return keep
