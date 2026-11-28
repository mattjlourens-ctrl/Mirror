"""Estimate the viewing pose of a glasses photo and rectify it to a front view.

Model
-----
The frame front is treated as a plane that is bilaterally symmetric. A camera
looking at it after a roll (in-plane rotation) and a yaw (about the vertical
axis) sees it through the homography

    x_img = X cos(yaw) / (1 + X sin(yaw) / f),    y_img = Y / (1 + X sin(yaw) / f)

relative to the frame centre. Undoing it needs two numbers:

    q = tan(yaw) * W / f   -- the perspective term, from how much bigger the near
                              lens looks than the far one
    c = cos(yaw)           -- the horizontal foreshortening

Mirror symmetry of the two lens openings pins down q. A camera that is also a
little above or below the frame (a typical three-quarter packshot) tilts the line
between the lenses while vertical edges stay vertical: that is a vertical shear,
not a roll, and rotating it level would tilt the end pieces. So roll, shear and q
are fitted together: a bounded grid over q from two starts (the tilt explained as
roll, or as shear), then a bounded Nelder-Mead refinement of all three,
maximising mirrored-lens overlap. It does NOT pin down c: a frame twice as wide
seen more obliquely produces the same outline. So c comes from a stated prior,
a focal length of FOCAL_PRIOR frame widths (typical of product photography),
and its plausible range is reported, not hidden. The model's width is fixed by
GlassesParameters.frame_width anyway, so c only affects the frame's height
relative to its width.

Rectification warps the mask and the photo with the same homography, so the
texture stays registered to the rectified outline. That registration is only as
good as the planar model: the real front curves, so alignment after
rectification is approximate, and the report says so.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import minimize
from shapely import affinity

from image_to_3d.analysis import LensPair
from image_to_3d.segmentation import clean_mask

MAX_Q = 0.9                 # |tan(yaw)| * W / f; beyond this the far lens is barely visible
Q_GRID = 37
MIN_Q = 0.03                # smaller corrections aren't worth resampling the photo for
MIN_SYMMETRY_GAIN = 0.02
MIN_RECTIFIED_SYMMETRY = 0.7
FRONTAL_SYMMETRY = 0.9      # with lenses this alike, the photo is treated as frontal
FRONTAL_AREA_RATIO = 0.9
MIN_ROLL_DEGREES = 1.0
MAX_ROLL_DEGREES = 15.0
MAX_SHEAR = 0.3             # vertical shear dy/dx from camera elevation combined with yaw
FOCAL_PRIOR = 1.5           # focal length / frame width assumed for the width correction
FOCAL_RANGE = (1.0, 3.0)
MAX_YAW_FOR_STRETCH = 35.0  # degrees: the width correction is clamped to this yaw
MAX_OUTPUT_PIXELS = 25_000_000
MARGIN_PX = 8


@dataclass(frozen=True)
class PoseEstimate:
    roll_degrees: float
    q: float                      # perspective term (0 = no yaw)
    yaw_degrees: float            # under the FOCAL_PRIOR; sign: positive = right side nearer
    yaw_range_degrees: tuple      # over FOCAL_RANGE
    horizontal_stretch: float     # 1 / cos(yaw used), applied after the perspective
    symmetry_before: float
    symmetry_after: float
    rectify: bool
    note: str
    shear: float = 0.0            # vertical shear removed, dy/dx

    def summary(self):
        return {"rectified": self.rectify, "roll_deg": round(self.roll_degrees, 2),
                "shear": round(self.shear, 4),
                "yaw_deg": round(self.yaw_degrees, 1),
                "yaw_range_deg": [round(value, 1) for value in self.yaw_range_degrees],
                "width_stretch": round(self.horizontal_stretch, 3),
                "lens_symmetry": [round(self.symmetry_before, 3), round(self.symmetry_after, 3)],
                "note": self.note}


FRONTAL = PoseEstimate(0.0, 0.0, 0.0, (0.0, 0.0), 1.0, 1.0, 1.0, False, "frontal")


class _Frame:
    """Coordinates centred on the lens pair, rolled level, scaled by the frame width."""

    def __init__(self, pair, bounds):
        self.u0 = pair.axis_x
        self.v0 = (pair.left.centroid.y + pair.right.centroid.y) / 2
        self.width = bounds[2] - bounds[0]
        dx = pair.right.centroid.x - pair.left.centroid.x
        dy = pair.right.centroid.y - pair.left.centroid.y
        self.roll = math.degrees(math.atan2(dy, dx))

    def homography(self, roll, q, stretch=1.0, scale=1.0, shear=0.0):
        """3x3 matrix from image pixels to rectified, unshifted pixels."""
        to_centre = np.array(((1, 0, -self.u0), (0, 1, -self.v0), (0, 0, 1)), float)
        angle = math.radians(-roll)
        rotate = np.array(((math.cos(angle), -math.sin(angle), 0),
                           (math.sin(angle), math.cos(angle), 0), (0, 0, 1)))
        unshear = np.array(((1, 0, 0), (-shear, 1, 0), (0, 0, 1)), float)
        perspective = np.array(((1, 0, 0), (0, 1, 0), (-q / self.width, 0, 1)))
        resize = np.diag((stretch * scale, scale, 1.0))
        return resize @ perspective @ unshear @ rotate @ to_centre


def _apply(matrix, points):
    points = np.asarray(points, float)
    homogeneous = np.hstack((points, np.ones((len(points), 1)))) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def _transform_polygon(polygon, matrix):
    exterior = _apply(matrix, np.asarray(polygon.exterior.coords))
    return type(polygon)(exterior)


def _symmetry(pair, frame, roll, q, shear=0.0):
    if abs(roll) > MAX_ROLL_DEGREES or abs(q) > MAX_Q or abs(shear) > MAX_SHEAR:
        return 0.0
    matrix = frame.homography(roll, q, shear=shear)
    left = _transform_polygon(pair.left, matrix)
    right = _transform_polygon(pair.right, matrix)
    if not (left.is_valid and right.is_valid):
        return 0.0
    return LensPair(*sorted((left, right), key=lambda p: p.centroid.x)).mirror_iou()


def _best_q(pair, frame, roll, shear):
    grid = np.linspace(-MAX_Q, MAX_Q, Q_GRID)
    scores = [_symmetry(pair, frame, roll, q, shear) for q in grid]
    best = int(np.argmax(scores))
    return scores[best], float(grid[best])


def estimate_pose(analysis):
    """Roll, shear and yaw from the lens pair of an accepted silhouette analysis."""
    pair = analysis.pair
    if pair is None:
        return FRONTAL
    frame = _Frame(pair, analysis.bounds)
    tilt = frame.roll if MIN_ROLL_DEGREES <= abs(frame.roll) <= MAX_ROLL_DEGREES else 0.0
    before = pair.mirror_iou()
    if abs(frame.roll) > MAX_ROLL_DEGREES:
        return PoseEstimate(frame.roll, 0.0, 0.0, (0.0, 0.0), 1.0, before, before, False,
                            "roll too large to correct confidently; kept as photographed")
    if tilt == 0.0 and before >= FRONTAL_SYMMETRY and pair.area_ratio >= FRONTAL_AREA_RATIO:
        return PoseEstimate(0.0, 0.0, 0.0, (0.0, 0.0), 1.0, before, before, False, "frontal")

    # Two explanations of the tilt between the lenses; keep the better start.
    starts = [(tilt, 0.0)]
    if tilt:
        starts.append((0.0, math.tan(math.radians(tilt))))
    best = max(((*_best_q(pair, frame, roll, shear), roll, shear) for roll, shear in starts),
               key=lambda item: item[0])
    _, q0, roll0, shear0 = best
    refined = minimize(lambda v: -_symmetry(pair, frame, v[0], v[1], v[2]), (roll0, q0, shear0),
                       method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 300,
                                "initial_simplex": [(roll0, q0, shear0), (roll0 + 2.0, q0, shear0),
                                                    (roll0, q0 + 0.05, shear0),
                                                    (roll0, q0, shear0 + 0.03)]})
    roll, q, shear = (float(value) for value in refined.x)
    after = _symmetry(pair, frame, roll, q, shear)
    if after < best[0]:
        after, q, roll, shear = best
    levelled = _symmetry(pair, frame, tilt, 0.0)

    if after - max(levelled, before) < MIN_SYMMETRY_GAIN and abs(q) < MIN_Q:
        if levelled - before >= MIN_SYMMETRY_GAIN:
            roll, q, shear, after = tilt, 0.0, 0.0, levelled
        else:
            return PoseEstimate(0.0, 0.0, 0.0, (0.0, 0.0), 1.0, before, before, False,
                                "no consistent pose correction found; treated as frontal")
    if after < MIN_RECTIFIED_SYMMETRY:
        return PoseEstimate(roll, q, 0.0, (0.0, 0.0), 1.0, before, after, False,
                            "pose ambiguous: the lenses don't match under any plausible yaw; "
                            "kept as photographed", shear)

    yaw = math.degrees(math.atan(q * FOCAL_PRIOR))
    yaw_range = tuple(sorted(math.degrees(math.atan(q * focal)) for focal in FOCAL_RANGE))
    used = min(abs(yaw), MAX_YAW_FOR_STRETCH)
    stretch = 1.0 / math.cos(math.radians(used))
    note = ("rectified from lens symmetry; frame width vs. yaw is ambiguous in one photo, so the "
            f"width correction assumes a focal length of {FOCAL_PRIOR} frame widths")
    if abs(yaw) > MAX_YAW_FOR_STRETCH:
        note += f"; width correction clamped at {MAX_YAW_FOR_STRETCH:.0f} degrees"
    return PoseEstimate(roll, q, yaw, yaw_range, stretch, before, after, True, note, shear)


def rectify(image, mask, analysis, pose):
    """(image, mask, homography) warped to the front view described by `pose`, or None.

    The homography maps photo pixels to rectified pixels.

    Output resolution is chosen so no part of the frame is downsampled, which
    keeps thin rims intact; then the mask is re-cleaned.
    """
    frame = _Frame(analysis.pair, analysis.bounds)
    left, top, right, bottom = analysis.bounds
    corners = np.array(((left, top), (right, top), (right, bottom), (left, bottom)), float)
    centred = _apply(frame.homography(pose.roll_degrees, 0.0, shear=pose.shear), corners)
    denominators = 1 - pose.q * centred[:, 0] / frame.width
    if denominators.min() <= 0.2:
        return None
    # Smallest local scale is 1/denominator^2 (x) and 1/denominator (y) at the largest one.
    scale = max(1.0, denominators.max() ** 2)
    matrix = frame.homography(pose.roll_degrees, pose.q, pose.horizontal_stretch, scale, pose.shear)

    warped_box = _apply(matrix, corners)
    x0, y0 = warped_box.min(axis=0) - MARGIN_PX
    x1, y1 = warped_box.max(axis=0) + MARGIN_PX
    width, height = int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0))
    if width * height > MAX_OUTPUT_PIXELS:
        shrink = math.sqrt(MAX_OUTPUT_PIXELS / (width * height))
        matrix = np.diag((shrink, shrink, 1.0)) @ matrix
        x0, y0, width, height = x0 * shrink, y0 * shrink, int(width * shrink), int(height * shrink)
    matrix = np.array(((1, 0, -x0), (0, 1, -y0), (0, 0, 1)), float) @ matrix

    warped_mask = cv2.warpPerspective(mask, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_mask = clean_mask(np.where(warped_mask > 127, 255, 0).astype(np.uint8))
    warped_image = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
    return warped_image, warped_mask, matrix


TRIM_TOLERANCE = 0.02       # of the frame width: slack when comparing with the mirror image
MIN_TRIM_FRACTION = 0.005   # of the silhouette, before trimming is worth doing
MAX_TRIM_FRACTION = 0.3     # of the silhouette: more than this isn't a stray part
MIN_TRIM_SYMMETRY = 0.75
FRONT_REACH = 2.0           # rim widths from a lens: the front frame doesn't extend further
STRAY_REACH = 1.25          # rim widths: one-sided material this far from a lens is stray
MAX_ARM_THICKNESS = 1.5     # rim widths: a detached arm is no thicker than about one rim
MIN_ARM_ELONGATION = 3.0    # length / thickness of a part to count as an arm
MAX_ARM_MIRRORED = 0.5      # share of a closer arm its mirror image may cover


def _rim_width(mask, lenses):
    """Median distance from the lens outlines to the background outside the frame."""
    background = (mask == 0) & (lenses == 0)
    count, labels = cv2.connectedComponents(background.astype(np.uint8), connectivity=4)
    edge_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    outside = np.isin(labels, edge_labels[edge_labels > 0]) & background
    distance = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 3)
    contours, _ = cv2.findContours(lenses, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.vstack([contour.reshape(-1, 2) for contour in contours])
    return float(np.median(distance[points[:, 1], points[:, 0]]))


def _arm_parts(mask, reach, middle, rim, beyond):
    """(part, ...) of thin, elongated material more than `beyond` rim widths from a lens."""
    far = ((mask > 0) & (reach > beyond * rim) & middle).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
    for label in range(1, count):
        part = labels == label
        thickness = 2 * cv2.distanceTransform(np.pad(part, 1).astype(np.uint8), cv2.DIST_L2, 3).max()
        length = max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT])
        if thickness <= MAX_ARM_THICKNESS * rim and length >= MIN_ARM_ELONGATION * thickness:
            yield part


def _detached_arms(mask, lenses, pair, rim, mirrored_mask):
    """Temple-like parts beyond the lenses, between the end zones.

    In a three-quarter view the far temple runs behind the top of the frame,
    often across the mirror axis, so part of it is its own mirror image. Two
    tests, both for thin elongated parts:
      - beyond FRONT_REACH rim widths from a lens: no front material is there;
      - beyond STRAY_REACH rim widths and mostly not mirrored: a diagonal arm.
        A thick brow is horizontal, so its mirror image covers it and it stays.
    """
    reach = cv2.distanceTransform((lenses == 0).astype(np.uint8), cv2.DIST_L2, 3)
    columns = np.arange(mask.shape[1])[None, :]
    middle = (columns >= pair.left.bounds[0]) & (columns <= pair.right.bounds[2])
    arms = np.zeros(mask.shape, bool)
    for part in _arm_parts(mask, reach, middle, rim, FRONT_REACH):
        arms |= part
    mirrored = mirrored_mask > 0
    for part in _arm_parts(mask, reach, middle, rim, STRAY_REACH):
        if (part & mirrored).sum() < MAX_ARM_MIRRORED * part.sum():
            arms |= part
    return arms


MAX_APPENDAGE_FRACTION = 0.05  # of the frame: larger necked parts are left alone


def _necked_appendages(mask, reach, middle, rim):
    """Small parts joined to the frame only by a narrow neck, beyond a rim, between the ends.

    What's left of a temple where it passes behind the rim hangs on by a
    narrow neck, often a wedge whose tip meets the rim. Eroding by half a rim
    width removes that tip (an opening wouldn't: the disk still fits where the
    wedge widens into the rim) while every rim keeps half its width, so those
    parts come away from the frame and can be recognised.
    """
    diameter = max(5, round(rim / 2)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    eroded = cv2.erode(mask, disk)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(eroded, connectivity=8)
    if count <= 2:
        return np.zeros(mask.shape, bool)
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = cv2.dilate((labels == main).astype(np.uint8), disk) > 0
    found = np.zeros(mask.shape, bool)
    for label in range(1, count):
        if label == main or stats[label, cv2.CC_STAT_AREA] > MAX_APPENDAGE_FRACTION * stats[main, cv2.CC_STAT_AREA]:
            continue
        x, y = np.round(centroids[label]).astype(int)
        if middle[0, min(x, mask.shape[1] - 1)] and reach[min(y, mask.shape[0] - 1), x] > rim:
            found |= (cv2.dilate((labels == label).astype(np.uint8), disk) > 0) & ~keep
    return found & (mask > 0)


def _drop_cut_loose(trimmed, removed):
    """Remove pieces that trimming separated from the frame (they touch the cut)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(trimmed, connectivity=8)
    if count <= 2:
        return trimmed
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    near_cut = cv2.dilate(removed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    result = trimmed.copy()
    for label in range(1, count):
        if label != main and (near_cut & (labels == label)).any():
            result[labels == label] = 0
    return result


RIM_PROTECTION = 1.25       # rim widths around each lens kept by the protected retry


def trim_unsupported_ends(mask, analysis, protect_rims=False):
    """Remove material that one side of the frame has and the mirrored side doesn't.

    Targets what only one side shows: temples seen in a three-quarter view (the
    near one sticking out, the far one running along behind the top rim), a tag
    or a finger over an end piece or lens. Two rules, against the mirror image
    about the lens pair's axis:
      - material with no mirrored counterpart within a tolerance band goes,
        after an opening that discards slivers thinner than the band, so an
        imperfectly rectified rim is never shaved;
      - material lying deep inside where the other lens, mirrored, is open goes.
    Only applied when the pose is already frontal (lenses match when mirrored),
    and never to more than MAX_TRIM_FRACTION of the frame. With protect_rims,
    nothing within RIM_PROTECTION rim widths of a lens goes: a retry for frames
    whose imperfect mirror match would otherwise cut a rim open. Returns the
    trimmed mask, or None when nothing should change.
    """
    pair = analysis.pair
    if pair is None or pair.mirror_iou() < MIN_TRIM_SYMMETRY:
        return None
    axis = pair.axis_x
    height, width = mask.shape
    flip = np.array(((-1, 0, 2 * axis), (0, 1, 0)), np.float32)

    def mirrored(image):
        return cv2.warpAffine(image, flip, (width, height), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    frame_width = analysis.bounds[2] - analysis.bounds[0]
    diameter = max(3, round(TRIM_TOLERANCE * frame_width)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    openings = np.zeros_like(mask)
    for lens in (pair.left, pair.right):
        cv2.fillPoly(openings, [np.round(np.asarray(lens.exterior.coords)).astype(np.int32)], 255)
    rim = _rim_width(mask, openings)
    # Arms first: a far temple can run across the axis and so "support" itself,
    # and whatever it supports, in the mirror test below.
    arms = _detached_arms(mask, openings, pair, rim, mirrored(mask))
    base = np.where(arms, 0, mask).astype(np.uint8)

    support = cv2.dilate(mirrored(base), disk) > 0
    one_sided = ((base > 0) & ~support).astype(np.uint8)
    one_sided = cv2.morphologyEx(one_sided, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ((diameter // 2) | 1,) * 2)) > 0
    # Grow back to the material it came from, so the cut follows the part's own edge.
    one_sided = (cv2.dilate(one_sided.astype(np.uint8), disk) > 0) & (base > 0) & ~support

    # The rim band (within one rim width of the outside) is never opened up: a
    # small misregistration of the mirrored lens must not eat into the rim.
    rim_band = cv2.distanceTransform(np.pad(mask > 0, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    reach = cv2.distanceTransform((openings == 0).astype(np.uint8), cv2.DIST_L2, 3)
    open_elsewhere = (cv2.erode(mirrored(openings), disk) > 0) & ~((reach > rim) & (rim_band <= rim))
    # Between the end zones, the front is rims, brow and bridge: all near a lens
    # and mirrored. One-sided material well beyond a rim (the base of a far
    # temple) goes even when it is too thin to survive the sliver filter above.
    columns = np.arange(width)[None, :]
    middle = (columns >= pair.left.bounds[0]) & (columns <= pair.right.bounds[2])
    stray = (base > 0) & ~support & middle & (reach > STRAY_REACH * rim)
    unsupported = arms | one_sided | stray | ((mask > 0) & open_elsewhere)
    if protect_rims:
        unsupported &= reach > RIM_PROTECTION * rim

    total = np.count_nonzero(mask)
    if unsupported.sum() < MIN_TRIM_FRACTION * total or unsupported.sum() > MAX_TRIM_FRACTION * total:
        return None
    trimmed = mask.copy()
    trimmed[unsupported] = 0
    trimmed = _drop_cut_loose(trimmed, unsupported)
    appendages = _necked_appendages(trimmed, reach, middle, rim)
    trimmed[appendages] = 0
    return clean_mask(_drop_cut_loose(trimmed, appendages))
