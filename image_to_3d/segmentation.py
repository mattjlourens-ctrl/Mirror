"""Load a product image and separate the glasses from its background.

Two deterministic methods:
  - segment_glasses: alpha, or "darker than white" (the original method; best
    for clean white or transparent packshots).
  - BackgroundEvidence: a smooth colour model of the backdrop fitted to the image
    border, for light-grey, off-white and gradient backdrops and soft shadows.
Plus two narrowly-scoped repairs used by the recovery pipeline:
carve_tinted_lenses and close_rim_gaps.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from image_to_3d.errors import (BackgroundSegmentationError, ImageLoadError,
                                InsufficientFrameEvidenceError, SegmentationError)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"

# Whatever the background is, it makes up most of the image edge.
MIN_BORDER_BACKGROUND_FRACTION = 0.5
# Specks and pinholes are small relative to the frame itself.
MIN_FEATURE_FRACTION = 0.002
MAX_INTRUSION_FRACTION = 0.2


@dataclass(frozen=True)
class SegmentationConfig:
    white_threshold: int = 240  # a pixel with every channel at or above this is background
    alpha_threshold: int = 200  # a pixel with alpha below this is background (tinted lenses)
    # Lower the white threshold to halfway between the frame and white, which is
    # where a real edge lies; faint drop shadows then fall on the background side.
    adaptive_white: bool = False

    def validate(self):
        for threshold in (self.white_threshold, self.alpha_threshold):
            if not 0 < threshold <= 255:
                raise ValueError("segmentation thresholds must be in 1..255")


def _looks_complete(data):
    """OpenCV decodes cut-off files into partly blank images, so look for the end marker.

    It isn't always last: cameras may append metadata after a JPEG's.
    """
    return (b"IEND" if data.startswith(PNG_SIGNATURE) else b"\xff\xd9") in data


def load_image(path):
    """Read a PNG or JPEG into an 8-bit BGR or BGRA array."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ImageLoadError(f"Image not found: {path}") from None
    except OSError as error:
        raise ImageLoadError(f"Could not read {path}: {error}") from error

    if not data:
        raise ImageLoadError(f"Image file is empty: {path}")
    if not data.startswith((PNG_SIGNATURE, JPEG_SIGNATURE)):
        raise ImageLoadError(f"Not a PNG or JPEG image: {path}")
    if not _looks_complete(data):
        raise ImageLoadError(f"Image file is truncated: {path}")

    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ImageLoadError(f"Could not decode {path}: {error}") from error
    if image is None or image.size == 0:
        raise ImageLoadError(f"Could not decode {path}")

    if image.dtype == np.uint16:
        image = (image / 257).round().astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _border(array):
    return np.concatenate((array[0], array[-1], array[:, 0], array[:, -1]))


def _foreground_from_white(bgr, config):
    darkest_channel = bgr.min(axis=2)
    foreground = darkest_channel < config.white_threshold
    if (~_border(foreground)).mean() < MIN_BORDER_BACKGROUND_FRACTION:
        raise SegmentationError("The image background is not white or transparent; "
                                "this version cannot isolate glasses from it")
    if config.adaptive_white and foreground.any():
        midpoint = (np.median(darkest_channel[foreground]) + 255) / 2
        foreground = darkest_channel < min(midpoint, config.white_threshold)
    return foreground


def _remove_specks(mask):
    """Drop connected regions far smaller than the largest one."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    if count <= 1:
        return mask
    keep = areas >= areas[1:].max() * MIN_FEATURE_FRACTION
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _fill_pinholes(mask):
    """Fill tiny enclosed gaps such as highlights, leaving lens openings alone."""
    limit = np.count_nonzero(mask) * MIN_FEATURE_FRACTION
    _, labels, stats, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
    pinhole = stats[:, cv2.CC_STAT_AREA] < limit
    pinhole[np.unique(_border(labels))] = False
    filled = mask.copy()
    filled[pinhole[labels]] = 255
    return filled


def segment_glasses(image, config=SegmentationConfig()):
    """Return a uint8 mask (255 = glasses, 0 = background) the size of the image.

    Enclosed background, such as clear lens openings, stays 0.
    """
    config.validate()
    opaque = image[..., 3] >= config.alpha_threshold if image.shape[2] == 4 else None
    if opaque is not None and (~_border(opaque)).mean() >= MIN_BORDER_BACKGROUND_FRACTION:
        foreground = opaque
    else:
        # No alpha, or a white image with only incidental transparency (rounded
        # corners). Colours under transparent pixels are meaningless, so ignore them.
        white_on = image[..., :3] if opaque is None else np.where(opaque[..., None],
                                                                  image[..., :3], 255)
        foreground = _foreground_from_white(white_on, config)
    if not foreground.any():
        raise SegmentationError("No glasses found: the image has no foreground pixels")

    mask = foreground.astype(np.uint8) * 255
    return _fill_pinholes(_remove_specks(mask))


def remove_opening_intrusions(mask, width_fraction):
    """Open up strips that poke into lens openings, such as temples seen through a lens.

    Each opening is morphologically closed on its own with a disk this fraction of
    the frame's width across. Closing only fills gaps bounded by that opening on
    both sides, so strips narrower than the disk go, while rims survive however
    thin they are: the far side of a rim isn't part of the opening.
    """
    if not 0 <= width_fraction <= MAX_INTRUSION_FRACTION:
        raise ValueError(f"opening cleanup must be in 0..{MAX_INTRUSION_FRACTION}")
    columns = np.flatnonzero(mask.any(axis=0))
    diameter = round(width_fraction * (columns[-1] - columns[0] + 1)) if len(columns) else 0
    if diameter < 2:
        return mask.copy()
    diameter |= 1  # an even kernel has no centre pixel, so closing would shift the shape

    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
    # Label 0 is the frame itself; labels on the image edge are the outside.
    openings = set(range(1, len(stats))) - set(np.unique(_border(labels)).tolist())
    cleaned = mask.copy()
    for label in sorted(openings):
        left, top, width, height, _ = stats[label]
        # Padded so the closing never meets the edge of its working window.
        window = np.pad(labels[top:top + height, left:left + width] == label, diameter)
        closed = cv2.morphologyEx(window.astype(np.uint8), cv2.MORPH_CLOSE, disk)
        y_min, x_min = top - diameter, left - diameter
        ys, xs = np.nonzero(closed)
        cleaned[ys + y_min, xs + x_min] = 0
    return cleaned


def clean_mask(mask):
    """Remove specks and fill pinholes, as segment_glasses does."""
    return _fill_pinholes(_remove_specks(mask))


# ---- Backdrop colour model ---------------------------------------------------------

# The model is fitted at no more than this many pixels; the mask is scaled back up.
BACKGROUND_WORKING_PIXELS = 6_000_000
BORDER_BAND_FRACTION = 0.01
MIN_BORDER_INLIER_FRACTION = 0.6  # of the image border that must match the backdrop
MAX_BACKGROUND_NOISE = 8.0        # Lab units; above this the backdrop is textured
MIN_NOISE_FLOOR = 1.0
FOREGROUND_NOISE_MULTIPLE = 6.0
MIN_FOREGROUND_FLOOR = 6.0
MIN_FOREGROUND_FRACTION = 0.0005  # of the image
CONTRAST_PERCENTILE = 95


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def _design(xs, ys, width, height):
    """Quadratic surface terms in normalised coordinates."""
    x = 2.0 * xs / max(width - 1, 1) - 1.0
    y = 2.0 * ys / max(height - 1, 1) - 1.0
    return np.stack((np.ones_like(x), x, y, x * x, y * y, x * y), axis=-1)


class BackgroundEvidence:
    """Distance of every pixel from a backdrop modelled on the image border.

    The backdrop is a quadratic surface per Lab channel, fitted robustly to a
    band around the image edge, so moderate gradients and vignetting are part of
    the background. Computed once per image; thresholding it at different
    levels (`mask`) is cheap, which is what the recovery pipeline does.

    Raises BackgroundSegmentationError when the border is not a plain backdrop,
    and InsufficientFrameEvidenceError when nothing stands out from it.
    """

    def __init__(self, image):
        bgr = image[..., :3]
        if image.shape[2] == 4:  # transparent pixels show the backdrop, whatever their colour
            transparent = image[..., 3] < 128
            if transparent.any():
                bgr = bgr.copy()
                bgr[transparent] = 255
        self.shape = image.shape[:2]
        height, width = self.shape
        factor = min(1.0, (BACKGROUND_WORKING_PIXELS / (height * width)) ** 0.5)
        self.factor = factor
        if factor < 1.0:
            bgr = cv2.resize(bgr, (max(1, round(width * factor)), max(1, round(height * factor))),
                             interpolation=cv2.INTER_AREA)
        lab = _lab(bgr)
        h, w = lab.shape[:2]

        band = max(2, round(BORDER_BAND_FRACTION * min(h, w)))
        border = np.zeros((h, w), bool)
        border[:band] = border[-band:] = True
        border[:, :band] = border[:, -band:] = True
        ys, xs = np.nonzero(border)
        step = max(1, len(ys) // 20000)  # a bounded sample; deterministic
        ys, xs = ys[::step], xs[::step]
        design = _design(xs.astype(np.float64), ys.astype(np.float64), w, h)
        samples = lab[ys, xs].astype(np.float64)

        inliers = np.ones(len(samples), bool)
        for _ in range(4):
            coeffs, *_ = np.linalg.lstsq(design[inliers], samples[inliers], rcond=None)
            residual = np.linalg.norm(samples - design @ coeffs, axis=1)
            spread = 1.4826 * np.median(np.abs(residual[inliers] - np.median(residual[inliers])))
            limit = max(3.0 * spread + np.median(residual[inliers]), 2.5)
            inliers = residual < limit
            if inliers.mean() < MIN_BORDER_INLIER_FRACTION:
                break
        self.border_inlier_fraction = float(inliers.mean())
        self.noise = float(max(MIN_NOISE_FLOOR, 1.4826 * np.median(residual[inliers])
                                if inliers.any() else np.inf))
        self.background_lab = tuple(float(v) for v in np.median(samples[inliers], axis=0)) \
            if inliers.any() else (0.0, 0.0, 0.0)
        if self.border_inlier_fraction < MIN_BORDER_INLIER_FRACTION:
            raise BackgroundSegmentationError(
                "The image border is not a plain backdrop "
                f"({self.border_inlier_fraction:.0%} of it matches one)")
        if self.noise > MAX_BACKGROUND_NOISE:
            raise BackgroundSegmentationError(
                f"The backdrop is too textured to separate (noise {self.noise:.1f})")

        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        modelled = (_design(gx, gy, w, h).astype(np.float32) @ coeffs.astype(np.float32))
        self.distance = np.linalg.norm(lab - modelled, axis=2)
        self.floor = max(FOREGROUND_NOISE_MULTIPLE * self.noise, MIN_FOREGROUND_FLOOR)
        core = self.distance[self.distance > self.floor]
        if core.size < MIN_FOREGROUND_FRACTION * h * w:
            raise InsufficientFrameEvidenceError("Nothing in the image stands out from the backdrop")
        self.contrast = float(np.percentile(core, CONTRAST_PERCENTILE))

    def mask(self, fraction):
        """Foreground where the distance passes `fraction` of the frame's contrast.

        Hysteresis keeps thin rims: pixels at half the threshold count when they
        touch a confident pixel (anti-aliased edges), but nothing grows further,
        so a faint shadow attached to the frame doesn't come along.
        """
        threshold = max(self.floor, fraction * self.contrast)
        strong = (self.distance > threshold).astype(np.uint8)
        weak = self.distance > max(self.floor, 0.5 * threshold)
        grown = cv2.dilate(strong, np.ones((3, 3), np.uint8)) > 0
        mask = ((strong > 0) | (weak & grown)).astype(np.uint8) * 255
        if self.factor < 1.0:
            mask = cv2.resize(mask, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        if not mask.any():
            raise InsufficientFrameEvidenceError("Nothing in the image stands out from the backdrop")
        return clean_mask(mask)


# ---- Edge refinement -------------------------------------------------------------

FAINT_EDGE_CONTRAST = 0.35  # of the frame's contrast: fainter outline pixels may be shadow
FAINT_EDGE_LOCAL = 0.4      # ...when also fainter than this share of the frame beside them
FAINT_EDGE_REACH_PX = 7     # "beside": within this window
FAINT_EDGE_BAND_PX = 4      # only this far in from the outline


def trim_faint_edges(mask, evidence):
    """The mask without the faint band a low threshold picks up beside thin rims, or None.

    A threshold low enough to keep a thin, light rim closed also takes in its
    soft shadow and anti-aliasing, which can double the rim's width. Outline
    pixels are dropped when they are faint both against the frame's overall
    contrast and against the frame material right beside them, and connect to
    the backdrop (a shadow does; a highlight inside a rim doesn't). The mask's
    skeleton always stays, so no rim breaks and no opening merges with another.
    Returns None when nothing would change or the skeleton can't be computed.
    """
    if not hasattr(cv2, "ximgproc"):
        return None
    distance = evidence.distance
    if distance.shape != mask.shape:
        distance = cv2.resize(distance, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
    solid = mask > 0
    local = cv2.dilate(distance, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (FAINT_EDGE_REACH_PX, FAINT_EDGE_REACH_PX)))
    depth = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 3)
    faint = (solid & (depth <= FAINT_EDGE_BAND_PX)
             & (distance < FAINT_EDGE_CONTRAST * evidence.contrast)
             & (distance < FAINT_EDGE_LOCAL * local))
    skeleton = cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN) > 0
    faint &= ~(cv2.dilate(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # Only faint regions that touch the backdrop.
    count, labels = cv2.connectedComponents(faint.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    outside = cv2.dilate((~solid).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    touching = np.unique(labels[faint & outside])
    remove = np.isin(labels, touching[touching > 0])
    if not remove.any():
        return None
    return clean_mask(np.where(solid & ~remove, 255, 0).astype(np.uint8))


# ---- Repairs ------------------------------------------------------------------------

LENS_EDGE_INSET_PX = 6
MIN_LENS_COLOUR_DISTANCE = 10.0  # Lab units between the rim and a tinted lens
MIN_CARVED_LENS_FRACTION = 0.03  # of the silhouette's bounding box


def _fill_holes(region):
    """Fill enclosed holes in a boolean region."""
    region = region.astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(region)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled > 0


def carve_tinted_lenses(image, mask):
    """Open up two tinted lenses that segmentation merged into the frame, or None.

    Evidence required: inside the silhouette, at least LENS_EDGE_INSET_PX from its
    outer edge, two large regions whose colour differs clearly from the rim's
    (sampled just inside the outer edge), each wholly surrounded by frame. No
    such pair, no carving: an opening is never invented from shape alone.
    """
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[top:bottom, left:right] > 0
    lab = _lab(np.ascontiguousarray(image[top:bottom, left:right, :3]))
    inside = cv2.distanceTransform(np.pad(crop, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]

    rim = crop & (inside >= 2) & (inside <= LENS_EDGE_INSET_PX)
    if rim.sum() < 50:
        return None
    rim_colour = np.median(lab[rim], axis=0)
    rim_spread = np.linalg.norm(lab[rim] - rim_colour, axis=1)
    spread = 1.4826 * np.median(rim_spread)
    differs = np.linalg.norm(lab - rim_colour, axis=2) > max(MIN_LENS_COLOUR_DISTANCE, 4 * spread)
    candidate = (crop & (inside > LENS_EDGE_INSET_PX) & differs).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=4)
    min_area = MIN_CARVED_LENS_FRACTION * crop.size
    regions = sorted((label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= min_area),
                     key=lambda label: -stats[label, cv2.CC_STAT_AREA])[:2]
    if len(regions) != 2:
        return None
    carved = crop.copy()
    for label in regions:
        lens = _fill_holes(labels == label)
        # Must be enclosed by frame: a ring around it lies on the silhouette.
        ring = cv2.dilate(lens.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not crop[ring].all():
            return None
        carved &= ~lens
    result = np.zeros_like(mask)
    result[top:bottom, left:right] = carved.astype(np.uint8) * 255
    return result


# ---- Dark lenses fused into the frame ------------------------------------------------

DARK_LENS_INSET_PX = 3           # interior = at least this far inside the silhouette
DARK_LENS_MIN_FRACTION = 0.03    # of the silhouette's bounding box, per lens
DARK_LENS_MIN_SPLIT = 5.0        # Lab L units between the rim and lens classes
DARK_LENS_MIN_SEPARATION = 0.45  # Otsu's between-class / total variance
DARK_LENS_EDGE_SUPPORT = 0.6     # share of a lens outline that must lie on a visible edge
DARK_LENS_EDGE_REACH_PX = 2
DARK_LENS_MIN_RIM_PX = 2.0       # median rim width around an accepted lens
CANNY_THRESHOLDS = (20, 50)      # on L scaled to 0..255, after edge-preserving smoothing
MAX_HULL_GROWTH = 1.3            # convex completion may add at most this factor of area
MAX_HULL_OUTSIDE = 0.02          # share of the completed lens allowed outside the interior


@dataclass(frozen=True)
class DarkLensCandidate:
    source: str          # "lighter", "darker" or "edges"
    mask: np.ndarray     # the silhouette with the two lenses opened up
    evidence: dict       # per-lens measurements, for logs and diagnostics


def _lens_regions(region, min_area, kernel=5):
    """Large, hole-filled connected regions of a boolean map, biggest first."""
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=4)
    order = sorted((label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= min_area),
                   key=lambda label: -stats[label, cv2.CC_STAT_AREA])
    return [_fill_holes(labels == label) for label in order[:4]]


def _side_by_side(regions):
    """The two largest regions that sit next to each other horizontally, left first."""
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            a, b = regions[i], regions[j]
            ax, bx = np.flatnonzero(a.any(axis=0)), np.flatnonzero(b.any(axis=0))
            overlap = min(ax[-1], bx[-1]) - max(ax[0], bx[0])
            if overlap <= 0.2 * min(len(ax), len(bx)):
                return (a, b) if ax.mean() < bx.mean() else (b, a)
    return None


def _convex_completion(lens, interior):
    """The lens's convex hull, when it stays inside the rim; otherwise the lens.

    Lens outlines are close to convex. Something seen through a dark lens (a
    temple behind it, a reflection) can notch the region found by lightness;
    the hull restores the outline up to the rim, but only when it doesn't cross
    the rim and grows the region modestly.
    """
    contours, _ = cv2.findContours(lens.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = np.zeros(lens.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(contours)), 1)
    hull = hull > 0
    if hull.sum() > MAX_HULL_GROWTH * lens.sum() or (hull & ~interior).sum() > MAX_HULL_OUTSIDE * hull.sum():
        return lens
    return hull & interior


def _lens_evidence(lens, silhouette, edges):
    """Measurements that make a region credible as a lens: enclosure, rim, edges."""
    ring = cv2.dilate(lens.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    contours, _ = cv2.findContours(lens.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = np.vstack([contour.reshape(-1, 2) for contour in contours])
    reach = cv2.dilate(edges, np.ones((2 * DARK_LENS_EDGE_REACH_PX + 1,) * 2, np.uint8)) > 0
    # Rim width: how far the silhouette's edge is beyond the lens outline.
    rim = cv2.distanceTransform(np.pad(silhouette & ~lens, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    band = ring & ~lens
    return {"enclosed": bool(silhouette[ring].all()),
            "edge_support": float(reach[outline[:, 1], outline[:, 0]].mean()),
            "rim_px": float(2 * np.median(rim[band])) if band.any() else 0.0,
            "area_px": int(lens.sum())}


def find_dark_lenses(image, mask):
    """Candidate silhouettes with tinted lenses opened up, for lenses as dark as the frame.

    When lenses are dark, segmentation merges them into the frame and the
    silhouette has no openings. Two independent sources propose lens regions
    inside the silhouette:
      - lightness: an Otsu split of the interior's lightness, when it is clearly
        two-class; lenses may be lighter or darker than the rim, both are tried;
      - edges: regions enclosed by Canny edges of the (edge-preserving smoothed)
        lightness, for lenses close in tone to the rim but bounded by a visible
        inner rim edge or highlight.
    A proposed lens is kept only when it is enclosed by frame material, has a rim
    around it, and most of its outline lies on a visible edge. Each source gives
    at most one candidate (its best side-by-side pair); the caller checks those
    with analyze_silhouette like any other candidate. Nothing is proposed from
    shape alone, so a frame whose lens boundary is invisible yields no candidate.
    """
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return []
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    silhouette = mask[top:bottom, left:right] > 0
    lightness = _lab(np.ascontiguousarray(image[top:bottom, left:right, :3]))[..., 0]
    smooth = cv2.bilateralFilter(lightness, 7, 8, 5)
    scaled = np.clip(smooth * 2.55, 0, 255).astype(np.uint8)
    inside = cv2.distanceTransform(np.pad(silhouette, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    interior = silhouette & (inside > DARK_LENS_INSET_PX)
    if interior.sum() < 100:
        return []
    edges = cv2.Canny(scaled, *CANNY_THRESHOLDS)
    edges[~silhouette] = 0
    min_area = DARK_LENS_MIN_FRACTION * silhouette.size

    proposals = []
    values = scaled[interior].reshape(-1, 1)
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low, high = values[values <= threshold], values[values > threshold]
    if len(low) and len(high):
        total = values.astype(np.float64).var()
        weight = len(low) / len(values)
        between = weight * (1 - weight) * (high.mean() - low.mean()) ** 2
        split = (high.mean() - low.mean()) / 2.55
        if split >= DARK_LENS_MIN_SPLIT and total > 0 and between / total >= DARK_LENS_MIN_SEPARATION:
            proposals.append(("lighter", interior & (scaled > threshold)))
            proposals.append(("darker", interior & (scaled <= threshold)))
    open_space = cv2.dilate(edges, np.ones((3, 3), np.uint8)) == 0
    proposals.append(("edges", interior & open_space))

    candidates = []
    for source, region in proposals:
        pair = _side_by_side(_lens_regions(region, min_area))
        if pair is None:
            continue
        if source == "edges":  # give back the band the dilated edges took
            pair = tuple((cv2.dilate(lens.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & silhouette
                         for lens in pair)
        pair = tuple(_convex_completion(lens, interior) for lens in pair)
        evidence = [_lens_evidence(lens, silhouette, edges) for lens in pair]
        if not all(item["enclosed"] and item["edge_support"] >= DARK_LENS_EDGE_SUPPORT
                   and item["rim_px"] >= DARK_LENS_MIN_RIM_PX for item in evidence):
            candidates.append(DarkLensCandidate(source, None, {"rejected": evidence}))
            continue
        carved = silhouette.copy()
        for lens in pair:
            carved &= ~lens
        result = np.zeros_like(mask)
        result[top:bottom, left:right] = carved.astype(np.uint8) * 255
        candidates.append(DarkLensCandidate(source, clean_mask(result), {"lenses": evidence}))
    return candidates


RIM_GAP_FRACTION = 0.015  # of the silhouette's width


def close_rim_gaps(mask, fraction=RIM_GAP_FRACTION):
    """Bridge small breaks in a rim (glare, a thin wire) with a small closing.

    The disk is far smaller than a lens opening, so openings survive; it can only
    join material that already nearly meets.
    """
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        return mask.copy()
    diameter = max(3, round(fraction * (columns[-1] - columns[0] + 1))) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    padded = np.pad(mask, diameter)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disk)[diameter:-diameter, diameter:-diameter]
    return clean_mask(closed)
