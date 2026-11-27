"""Judge whether a traced silhouette is a plausible pair of glasses.

Every check is plain geometry on the mask and its traced polygons. The
recovery pipeline uses the verdict to choose between segmentation candidates,
so a candidate is never accepted just because it produced a non-empty mesh.

Problems are "fatal" (the candidate can't be used) or "warning" (usable, but a
cleaner candidate is preferred). Fatal problems carry a category naming the
error to raise if no candidate survives.
"""
from dataclasses import dataclass, field

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

from image_to_3d.mesh import mask_to_polygons, working_to_image

# Thresholds, as fractions of the silhouette's bounding box unless stated.
MIN_OPENING_FRACTION = 0.002      # smaller enclosed gaps are ignored entirely
MIN_LENS_AREA_FRACTION = 0.025
MIN_LENS_WIDTH_FRACTION = 0.15
MAX_LENS_X_OVERLAP = 0.2          # of the narrower lens
MAX_LENS_Y_OFFSET = 0.3           # of the mean lens height
MIN_LENS_AREA_RATIO = 0.3         # smaller / larger; yaw shrinks the far lens
MIN_LENS_SPAN = 0.45              # outer edge to outer edge of the pair, of the width
MIN_ASPECT, MAX_ASPECT = 1.4, 5.5
EXTRA_OPENING_RATIO = 0.2         # of the smaller lens: larger extra gaps are suspicious
SHADOW_OFFSET = 0.25              # of the lens height, below the line through the lens centres
EXTRA_PART_RATIO = 0.05           # of the main part: larger separate parts are suspicious
END_ASYMMETRY = 0.06              # difference between the end pieces, of the width
MAX_EDGE_CONTACTS = 2             # image edges the silhouette may touch
EDGE_CONTACT_FRACTION = 0.02      # of an image edge, to count as touching it
MAX_IMAGE_COVERAGE = 0.6          # silhouette area / image area
MAX_BORDER_SHARE = 0.35           # of the image border the silhouette may cover when touching 3+ edges

BACKGROUND = "background"
EVIDENCE = "evidence"
OPENINGS = "openings"


@dataclass(frozen=True)
class Problem:
    code: str
    message: str
    fatal: bool
    category: str = EVIDENCE  # for fatal problems: which error to raise


@dataclass(frozen=True, eq=False)
class LensPair:
    left: Polygon    # image pixels, Y down
    right: Polygon

    @property
    def axis_x(self):
        return (self.left.centroid.x + self.right.centroid.x) / 2

    @property
    def area_ratio(self):
        small, large = sorted((self.left.area, self.right.area))
        return small / large

    def mirror_iou(self):
        """IoU of the left opening mirrored about the pair's axis with the right one."""
        mirrored = affinity.scale(self.left, xfact=-1, yfact=1, origin=(self.axis_x, 0))
        union = mirrored.union(self.right).area
        return float(mirrored.intersection(self.right).area / union) if union else 0.0


@dataclass(frozen=True, eq=False)
class SilhouetteAnalysis:
    polygons: list           # working-pixel polygons from mask_to_polygons
    openings: int            # all enclosed gaps in the polygons
    pair: LensPair | None
    aspect: float
    symmetry: float          # mirror IoU of the lens pair, 0 without one
    end_asymmetry: float
    bounds: tuple            # silhouette (left, top, right, bottom) in image pixels
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not any(problem.fatal for problem in self.problems)

    @property
    def warnings(self):
        return [problem for problem in self.problems if not problem.fatal]

    @property
    def clean(self):
        return self.ok and not self.warnings

    @property
    def fatal(self):
        return next((problem for problem in self.problems if problem.fatal), None)

    @property
    def score(self):
        """Higher is better; only comparable among candidates for one photo."""
        if not self.ok:
            return -1.0
        ratio = self.pair.area_ratio
        return round(1.0 + 0.6 * self.symmetry + 0.2 * ratio - 0.25 * len(self.warnings), 6)

    def summary(self):
        return {"ok": self.ok, "score": self.score, "openings": self.openings,
                "symmetry": round(self.symmetry, 3), "aspect": round(self.aspect, 3),
                "problems": [problem.code for problem in self.problems]}


def _to_image(polygon, scale, offset):
    return affinity.affine_transform(polygon, [scale[0], 0, 0, scale[1], offset[0], offset[1]])


def _edge_contacts(mask):
    """How many image edges the silhouette touches over a meaningful length."""
    edges = (mask[0], mask[-1], mask[:, 0], mask[:, -1])
    return sum(np.count_nonzero(edge) > EDGE_CONTACT_FRACTION * len(edge) for edge in edges)


def _find_pair(openings, width, height):
    """The best side-by-side pair of lens-sized openings, or None."""
    box_area = width * height
    lenses = [opening for opening in openings
              if opening.area >= MIN_LENS_AREA_FRACTION * box_area
              and (opening.bounds[2] - opening.bounds[0]) >= MIN_LENS_WIDTH_FRACTION * width]
    lenses = sorted(lenses, key=lambda opening: -opening.area)[:4]
    best = None
    for i in range(len(lenses)):
        for j in range(i + 1, len(lenses)):
            left, right = sorted((lenses[i], lenses[j]), key=lambda opening: opening.centroid.x)
            lw = left.bounds[2] - left.bounds[0]
            rw = right.bounds[2] - right.bounds[0]
            overlap = left.bounds[2] - right.bounds[0]
            if overlap > MAX_LENS_X_OVERLAP * min(lw, rw):
                continue
            mean_height = ((left.bounds[3] - left.bounds[1]) + (right.bounds[3] - right.bounds[1])) / 2
            if abs(left.centroid.y - right.centroid.y) > MAX_LENS_Y_OFFSET * mean_height:
                continue
            if min(left.area, right.area) / max(left.area, right.area) < MIN_LENS_AREA_RATIO:
                continue
            key = min(left.area, right.area)
            if best is None or key > best[0]:
                best = (key, LensPair(left, right))
    return best[1] if best else None


def analyze_silhouette(mask, polygons=None):
    """Check a cleaned mask (255 = frame) the way a person would glance at it."""
    problems = []
    if polygons is None:
        polygons = mask_to_polygons(mask) if mask.any() else []
    if not polygons:
        return SilhouetteAnalysis([], 0, None, 0.0, 0.0, 0.0, (0, 0, 0, 0),
                                  [Problem("no_foreground", "Nothing was separated from the background",
                                           True, EVIDENCE)])

    scale, offset = working_to_image(mask)
    parts = [_to_image(polygon, scale, offset) for polygon in polygons]
    left, top, right, bottom = MultiPolygon(parts).bounds
    width, height = right - left, bottom - top
    aspect = width / height if height else 0.0
    box_area = width * height
    openings = [Polygon(ring) for part in parts for ring in part.interiors]
    openings = [opening for opening in openings if opening.area >= MIN_OPENING_FRACTION * box_area]

    image_area = mask.shape[0] * mask.shape[1]
    contacts = _edge_contacts(mask)
    # Leaked background reaches the image edge and spreads along it; a tightly
    # cropped packshot of sunglasses (lenses still merged into the frame) can
    # cover most of the image and touch every edge without that.
    covers = np.count_nonzero(mask) > MAX_IMAGE_COVERAGE * image_area
    # A tightly cropped product shot touches three or four edges, but only in short
    # runs (end pieces, top of the brow); leaked background floods along them.
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    floods = np.count_nonzero(border) > MAX_BORDER_SHARE * border.size
    if floods and (contacts > MAX_EDGE_CONTACTS or covers):
        problems.append(Problem("background_leak", "The separated region runs into the image edges",
                                True, BACKGROUND))
    elif contacts:
        problems.append(Problem("touches_edge", "The glasses touch the edge of the photo", False))

    pair = _find_pair(openings, width, height)
    symmetry = end_asymmetry = 0.0
    if pair is None:
        if openings or MIN_ASPECT <= aspect <= MAX_ASPECT:
            problems.append(Problem("openings_unresolved",
                                    f"Two lens openings could not be found ({len(openings)} found)",
                                    True, OPENINGS))
        else:
            problems.append(Problem("not_a_frame", "The shape has no lens openings and "
                                    "doesn't have the proportions of glasses", True, EVIDENCE))
    else:
        symmetry = pair.mirror_iou()
        span = pair.right.bounds[2] - pair.left.bounds[0]
        if span < MIN_LENS_SPAN * width:
            problems.append(Problem("lenses_too_small", "The lens openings are a small part of the shape",
                                    True, EVIDENCE))
        if not MIN_ASPECT <= aspect <= MAX_ASPECT:
            problems.append(Problem("implausible_proportions",
                                    f"Width / height {aspect:.2f} is outside {MIN_ASPECT}..{MAX_ASPECT}",
                                    True, EVIDENCE))
        smaller = min(pair.left.area, pair.right.area)
        extra = [opening for opening in openings
                 if opening is not pair.left and opening is not pair.right
                 and opening.area > EXTRA_OPENING_RATIO * smaller]
        lens_line = (pair.left.centroid.y + pair.right.centroid.y) / 2
        lens_height = ((pair.left.bounds[3] - pair.left.bounds[1])
                       + (pair.right.bounds[3] - pair.right.bounds[1])) / 2
        below = [opening for opening in extra
                 if opening.centroid.y > lens_line + SHADOW_OFFSET * lens_height]
        if below:
            # A large gap under the lens line is what a cast shadow joined to the
            # bottom of the frame encloses; real frames don't have one.
            problems.append(Problem("shadow_attached",
                                    "A shadow under the frame couldn't be separated from it",
                                    True, BACKGROUND))
        elif extra:
            problems.append(Problem("unexpected_opening",
                                    f"{len(extra)} extra enclosed gap(s) beside the lenses", False))
        same_part = any(Polygon(part.exterior).contains(pair.left.representative_point())
                        and Polygon(part.exterior).contains(pair.right.representative_point())
                        for part in parts)
        if not same_part:
            problems.append(Problem("frame_discontinuous", "The lenses are not joined by a bridge",
                                    False))
        end_left = pair.left.bounds[0] - left
        end_right = right - pair.right.bounds[2]
        end_asymmetry = abs(end_left - end_right) / width
        if end_asymmetry > END_ASYMMETRY:
            problems.append(Problem("ends_asymmetric", "The two end pieces differ in size", False))

    main = max(part.area for part in parts)
    if any(part.area > EXTRA_PART_RATIO * main for part in parts if part.area < main):
        problems.append(Problem("disconnected_parts", "Separate pieces beside the frame", False))

    return SilhouetteAnalysis(polygons=polygons,
                              openings=sum(len(polygon.interiors) for polygon in polygons),
                              pair=pair, aspect=aspect, symmetry=symmetry,
                              end_asymmetry=end_asymmetry, bounds=(left, top, right, bottom),
                              problems=problems)
