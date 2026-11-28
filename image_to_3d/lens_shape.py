"""Smooth, parametric lens openings fitted to the traced ones.

A traced opening follows every pixel defect: a notch where a temple or nose pad
crossed the lens, a straight chord where a shadow or reflection was cut off, a
stair-stepped corner. Each opening is described instead by a closed curve in
polar form about its centre,

    r(theta) = a0 + sum_k (a_k cos k*theta + b_k sin k*theta),   k = 1..HARMONICS

which represents circles, ovals, rounded rectangles, browline (flat-topped) and
cat-eye shapes alike; nothing assumes a particular style.

The fit uses both lenses. Real frames are mirror images, so a shared curve is
fitted first to both openings together (the right one mirrored, each scaled by
its own size), with a robust (Tukey) loss: where one lens is damaged and the
other isn't, the damage is an outlier. Each lens then keeps its own shape: a
second robust fit adds a per-lens correction, limited to lower harmonics and
damped by a ridge penalty, so a genuine asymmetry the opening shows along a long
stretch survives, while a local defect (weight zero under the Tukey loss) is
replaced by the shared curve. Openings that are far from star-shaped about their
centre (outline doubling back over more than MAX_BACKTRACK_DEGREES) are left as
traced.

The mask is then changed only where the fitted curve and the trace disagree by
more than DEFECT_PX (or DEFECT_FRACTION of the lens size), and only where the
photo agrees: a region is removed from the frame only if its colour is closer to
that lens's interior than to the rim around it, and added only if it is closer to
the rim. A rim that is really there (thin wire, say, whose mirror image the
rectification couldn't match exactly) therefore stays, whatever the curve says.
That check needs lens and rim to differ (clear lenses on a light backdrop); a
tinted lens shows whatever is behind it, often as dark as the frame, so when the
two are closer than COLOUR_SEPARATION the mirrored geometry decides alone.
The caller checks that the result is still a sound frame before using it.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

HARMONICS = 16              # enough for the corners of rounded rectangles
CORRECTION_HARMONICS = 16   # per-lens: its own shape where the evidence supports it
CORRECTION_RIDGE = 0.002    # damping of the per-lens correction, per harmonic^2
DEFECT_PX = 1.5             # smaller differences from the trace are left as traced
DEFECT_FRACTION = 0.012     # ... or this share of the lens size, whichever is larger
SAMPLES = 720
TUKEY_C = 2.5               # outlier cut-off, in robust residual scales
MIN_SCALE_FRACTION = 0.006  # floor on the residual scale, of the lens radius (pixel noise)
IRLS_ITERATIONS = 12
MAX_AREA_CHANGE = 0.12      # of the opening's area; more means the fit isn't describing it
MAX_BACKTRACK_DEGREES = 60  # total angle the outline may run backwards (a notch, a crossing arm)
DRAW_SUBPIXEL_BITS = 4
COLOUR_SEPARATION = 40.0    # 8-bit Lab distance between lens and rim for colour to be a witness


@dataclass(frozen=True)
class LensFit:
    mask: np.ndarray        # 255 = frame, with the fitted openings
    evidence: dict


def _design(theta, harmonics):
    columns = [np.ones_like(theta)]
    for k in range(1, harmonics + 1):
        columns += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(columns)


def _ridge(harmonics, strength):
    weights = [0.0] + [strength * k * k for k in range(1, harmonics + 1) for _ in (0, 1)]
    return np.diag(weights)


def _robust_fit(theta, values, harmonics, scale_floor, ridge=None, weights=None):
    """Fourier coefficients and final weights of an iteratively reweighted Tukey fit."""
    design = _design(theta, harmonics)
    weights = np.ones(len(values)) if weights is None else np.maximum(weights, 0.05)
    coefficients = np.zeros(design.shape[1])
    penalty = ridge if ridge is not None else np.zeros((design.shape[1],) * 2)
    for _ in range(IRLS_ITERATIONS):
        weighted = design * weights[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + penalty * weights.sum() + 1e-9 * np.eye(design.shape[1]),
                                       weighted.T @ values)
        residual = values - design @ coefficients
        scale = max(1.4826 * np.median(np.abs(residual)), scale_floor)
        u = residual / (TUKEY_C * scale)
        weights = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        if weights.sum() < 0.3 * len(values):
            break
    return coefficients, weights


def _polar(opening):
    """(centre, theta, r) of an opening's outline, densely resampled, or None if not star-shaped."""
    ring = np.asarray(opening.exterior.coords)[:-1]
    closed = np.vstack((ring, ring[:1]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    samples = np.linspace(0, distance[-1], SAMPLES, endpoint=False)
    points = np.column_stack([np.interp(samples, distance, closed[:, axis]) for axis in (0, 1)])
    centre = np.array(opening.centroid.coords[0])
    offset = points - centre
    theta = np.arctan2(offset[:, 1], offset[:, 0])
    steps = np.angle(np.exp(1j * np.diff(np.r_[theta, theta[:1]])))
    direction = np.sign(np.median(steps))
    # A notch or a crossing arm makes the outline double back; the robust fit
    # treats those stretches as outliers. A lens shape itself never does.
    if np.degrees(np.abs(steps[steps * direction < 0]).sum()) > MAX_BACKTRACK_DEGREES:
        return None
    return centre, theta, np.hypot(offset[:, 0], offset[:, 1])


def _curve(centre, coefficients, harmonics, mirror=False):
    theta = np.linspace(-math.pi, math.pi, SAMPLES, endpoint=False)
    radius = _design(np.pi - theta if mirror else theta, harmonics) @ coefficients
    return centre + np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))


def _lab(image):
    return cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)


def _reference_colours(lab, mask, opening_mask):
    """Median Lab of a lens's interior and of the rim just around it."""
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior = cv2.erode(opening_mask.astype(np.uint8), ring) > 0
    rim = (cv2.dilate(opening_mask.astype(np.uint8), ring) > 0) & ~opening_mask & (mask > 0)
    if interior.sum() < 20 or rim.sum() < 20:
        return None
    return np.median(lab[interior], axis=0), np.median(lab[rim], axis=0)


def _supported(lab, region, towards, away):
    """Pixels of `region` whose colour is nearer `towards` than `away`."""
    return region & (np.linalg.norm(lab - towards, axis=2) < np.linalg.norm(lab - away, axis=2))


def fit_lens_openings(mask, pair, image):
    """LensFit with defects in both openings repaired, or None if nothing could or needed to be.

    `pair` is the analysis' LensPair (image pixels, Y down); `image` the BGR photo
    the mask belongs to.
    """
    lenses = [_polar(opening) for opening in (pair.left, pair.right)]
    if any(lens is None for lens in lenses):
        return None
    sizes = [math.sqrt(opening.area / math.pi) for opening in (pair.left, pair.right)]

    # Shared shape: the left lens as it is, the right mirrored (theta -> pi - theta),
    # each radius in units of its own lens size.
    theta = np.r_[lenses[0][1], np.pi - lenses[1][1]]
    radius = np.r_[lenses[0][2] / sizes[0], lenses[1][2] / sizes[1]]
    shared, shared_weights = _robust_fit(theta, radius, HARMONICS, MIN_SCALE_FRACTION)

    curves, evidence = [], {}
    split = len(lenses[0][1])
    for index, ((centre, lens_theta, lens_r), size, name) in enumerate(zip(lenses, sizes, ("left", "right"))):
        mirror = index == 1
        base_theta = np.pi - lens_theta if mirror else lens_theta
        base = size * (_design(base_theta, HARMONICS) @ shared)
        # Start from what the shared fit found: points its mirror partner contradicts
        # begin as doubtful, and win their weight back only if this lens agrees with them.
        start = shared_weights[:split] if index == 0 else shared_weights[split:]
        correction, weights = _robust_fit(lens_theta, lens_r - base, CORRECTION_HARMONICS,
                                          MIN_SCALE_FRACTION * size,
                                          _ridge(CORRECTION_HARMONICS, CORRECTION_RIDGE), start)
        grid = np.linspace(-math.pi, math.pi, SAMPLES, endpoint=False)
        grid_base = size * (_design(np.pi - grid if mirror else grid, HARMONICS) @ shared)
        fitted_r = grid_base + _design(grid, CORRECTION_HARMONICS) @ correction
        if fitted_r.min() <= 0.2 * size:
            return None
        curve = centre + np.column_stack((fitted_r * np.cos(grid), fitted_r * np.sin(grid)))
        fitted_area = 0.5 * abs(np.dot(curve[:, 0], np.roll(curve[:, 1], 1)) - np.dot(curve[:, 1], np.roll(curve[:, 0], 1)))
        opening = pair.left if index == 0 else pair.right
        change = abs(fitted_area - opening.area) / opening.area
        residual = lens_r - (base + _design(lens_theta, CORRECTION_HARMONICS) @ correction)
        evidence[name] = {"area_change": round(float(change), 4),
                          "outlier_share": round(float(np.mean(weights == 0)), 3),
                          "rms_px": round(float(np.sqrt(np.mean(residual[weights > 0] ** 2))), 3),
                          "max_deviation_px": round(float(np.abs(residual).max()), 2)}
        if change > MAX_AREA_CHANGE:
            return None
        curves.append((curve, max(DEFECT_PX, DEFECT_FRACTION * size)))

    redrawn = mask.copy()
    changed = 0
    lab = _lab(image)
    for opening, (curve, tolerance) in zip((pair.left, pair.right), curves):
        old = np.zeros(mask.shape, np.uint8)
        ring = np.asarray(opening.exterior.coords)
        cv2.fillPoly(old, [np.round(ring * (1 << DRAW_SUBPIXEL_BITS)).astype(np.int32)], 255,
                     lineType=cv2.LINE_8, shift=DRAW_SUBPIXEL_BITS)
        new = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(new, [np.round(curve * (1 << DRAW_SUBPIXEL_BITS)).astype(np.int32)], 255,
                     lineType=cv2.LINE_AA, shift=DRAW_SUBPIXEL_BITS)
        new = new >= 128
        old = old > 0
        # Only differences wider than the tolerance are defects; thinner slivers are
        # where the trace is right and the curve is a pixel off, so the trace stays.
        radius = int(math.ceil(tolerance))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        def wide(region):
            return cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
        references = _reference_colours(lab, mask, old & (mask == 0))
        if references is None:
            continue
        lens_colour, rim_colour = references
        fill = wide(old & ~new) & (mask == 0)   # the trace bit into the frame
        cut = wide(new & ~old) & (mask > 0)     # material intruded into the lens
        if np.linalg.norm(lens_colour - rim_colour) >= COLOUR_SEPARATION:
            # Restore only what looks like the rim; remove only what looks like the lens.
            fill = wide(_supported(lab, fill, rim_colour, lens_colour))
            cut = wide(_supported(lab, cut, lens_colour, rim_colour))
        redrawn[fill] = 255
        redrawn[cut] = 0
        changed += int(fill.sum() + cut.sum())
    evidence["shared_outlier_share"] = round(float(np.mean(shared_weights == 0)), 3)
    evidence["changed_px"] = changed
    if not changed:
        return None
    return LensFit(redrawn, evidence)
