"""Thin metal rims, a metal bridge and nose pads as manufactured parts.

A 1 mm wire traced from a photo and extruded is the photo's pixels in 3D: its
width follows every shadow, crossing temple and nose-pad arm (up to twice the
wire's width), its edges are stair-stepped and the bridge breaks into pieces
wherever the backdrop showed through. Here, when the front has metal parts
(appearance._metal_regions), they are rebuilt as a manufacturer would make them:

- rims: each lens opening is fitted as a robust polar Fourier curve (lens_shape)
  and walked round; where the frame outward of it is thinner than WIRE_FRACTION
  of the frame width it is wire (where it is thicker, a brow or an end piece).
  Short thick stretches between wire, where a temple or a pad arm crossed, are
  bridged; a wire stretch that shows little metal in the photo stays as traced
  (thin acetate rims are not wire). Each rim is a tube of one constant section,
  swept along the opening offset by half the wire width, so the lens shape is the
  one photographed. Where the photo shows the rim's silver line along the brow's
  edge too, the rim is one closed loop (as browline rims are made) and the brow
  steps back behind it; otherwise its ends run END_TUCK_CM into the brow;
- wire width: the median width of the photo's metal parts, which ignores the
  local swellings (clamped to [MIN_WIRE_CM, MAX_WIRE_CM]); depth WIRE_DEPTH_CM,
  as an eyewire holding a lens in its groove;
- bridge: when the brows don't meet, an arch symmetric about the frame's centre
  (y = a + b x^2) fitted to the top of the photographed bridge, in the same wire,
  its ends inside the brows;
- nose pads: clear pads on short metal arms from the nasal side of each rim.

The acetate front keeps only the frame's broad parts: thin parts that the wire
replaces (and any stubs hanging off them) are removed by a morphological opening,
and its outline is smoothed by EDGE_SMOOTHING_CM; otherwise the brow keeps its
traced outline. Frames whose metal can't be rebuilt this
way (no lens openings, too little acetate left, end pieces of metal) return None
and keep the traced front. Deterministic: no randomness, no learned models.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
import trimesh

from image_to_3d.appearance import _metal_regions
from image_to_3d.curvature import wrap_offset
from image_to_3d.hinges import (PAD_ARM_LENGTH_CM, PAD_NASAL_SHIFT_CM, PAD_SIZE_CM, PAD_TILT_DEGREES,
                                PAD_HEIGHT_BELOW_CENTER, estimate_hinge_anchor)
from image_to_3d.lens_shape import HARMONICS, MIN_SCALE_FRACTION, SAMPLES, _design, _polar, _robust_fit
from image_to_3d.mesh import scale_polygons_to_cm, working_to_cm, working_to_image
from image_to_3d.metal_rims import _median_width
from image_to_3d.sweep import UP, flatten_cubics, section_ring, sweep_section

LEFT_RIM = "left_rim"
RIGHT_RIM = "right_rim"
WIRE_BRIDGE = "wire_bridge"
LEFT_PAD_ARM = "left_pad_arm"
RIGHT_PAD_ARM = "right_pad_arm"
LEFT_NOSE_PAD = "left_nose_pad"     # the same names as assembly's optional pads
RIGHT_NOSE_PAD = "right_nose_pad"
WIRE_NAMES = (LEFT_RIM, RIGHT_RIM, WIRE_BRIDGE, LEFT_PAD_ARM, RIGHT_PAD_ARM)

WIRE_FRACTION = 0.02        # of the frame width: thinner material outward of a lens is wire
GAP_MERGE_CM = 1.0          # thick stretches shorter than this between wire are crossings
MIN_RUN_CM = 1.0            # wire stretches shorter than this aren't rims
MIN_RUN_METAL = 0.3         # share of a stretch's length the photo must show as metal
END_TUCK_CM = 0.2           # rims run this far into the brow
STEP_CM = 0.02              # sampling along openings
TUBE_STEP_CM = 0.08         # rings along a tube: on a 1 cm radius a chord sags 8 microns
OPENING_SMOOTHING_CM = 0.06
MAX_PROBE_CM = 0.6
MIN_WIRE_CM, MAX_WIRE_CM, DEFAULT_WIRE_CM = 0.06, 0.18, 0.1
WIRE_DEPTH_CM = 0.15
BRIDGE_WIDTH_FACTOR = 1.2   # a bridge wire is a little heavier than the rims
OPENING_RADIUS_FRACTION = 0.0105  # morphological opening radius, of the frame width
MIN_STRAY_AREA_CM2 = 0.01   # smaller thin pieces (rounded-off brow corners) stay acetate
MIN_ACETATE_SHARE = 0.3     # of the front's area, or the front stays as traced
PAD_ARM_RADIUS_FACTOR = 0.4 # of the wire width
WIRE_LIGHTNESS = 84.0       # L* of the silver base colour (see wire_color)
SECTION_POINTS = 12
SECTION_SQUARENESS = 0.8    # superellipse exponent: 1 round, smaller squarer (an eyewire is a rounded oblong)


@dataclass(frozen=True)
class WireParts:
    acetate_cm: list        # Polygons (cm) of the acetate front, without the wire
    parts: dict             # {name: mesh in cm}
    contacts: list          # (name, name) pairs that must touch
    color: tuple            # sRGB of the silver
    width_cm: float
    evidence: dict = field(default_factory=dict)
    # Photo pixels (image-sized bool) the acetate texture must not use: wire seen
    # next to the acetate, which would otherwise paint grey slivers on the brow.
    untrusted_px: np.ndarray = None


def wire_color(metal_rgb):
    """sRGB silver: the photo's metal hue at a fixed lightness.

    A polished wire photographs as the studio it reflects (a white sweep, near
    L* 90 in its core). As a base colour that reads as white paint; polished steel
    and nickel reflect about 60-65 % of light (L* 84 is 64 %), so the lightness is
    set there and only the photographed hue (warm, cool or neutral) is kept.
    """
    lab = cv2.cvtColor(np.uint8([[np.round(metal_rgb)]]), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[0, 0, 0] = WIRE_LIGHTNESS * 255 / 100
    return tuple(int(v) for v in cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0])


def _gaussian(values, sigma, periodic):
    reach = max(1, int(math.ceil(3 * sigma)))
    kernel = cv2.getGaussianKernel(2 * reach + 1, sigma).ravel()
    if periodic:
        padded = np.concatenate((values[-reach:], values, values[:reach]))
    else:
        padded = np.concatenate((np.repeat(values[:1], reach, 0), values, np.repeat(values[-1:], reach, 0)))
    return np.stack([np.convolve(padded[:, axis], kernel, "valid") for axis in range(values.shape[1])], axis=1)


def _resample(points, step, closed):
    if closed:
        points = np.vstack((points, points[:1]))
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    count = max(2, int(round(distance[-1] / step)) + (0 if closed else 1))
    samples = np.linspace(0, distance[-1], count, endpoint=not closed)
    return np.stack([np.interp(samples, distance, points[:, axis]) for axis in range(points.shape[1])], axis=1)


def _smooth_ring(opening):
    """Counter-clockwise (interior on the left), evenly spaced points of an opening's curve.

    The opening as a robust polar Fourier curve (lens_shape: 16 harmonics, Tukey
    loss), so a notch or bulge left where a temple or pad arm crossed the rim is
    an outlier, not part of the lens. Openings that aren't star-shaped about their
    centre keep their traced outline, lightly smoothed.
    """
    polar = _polar(opening)
    if polar is not None:
        centre, theta, radius = polar
        size = math.sqrt(opening.area / math.pi)
        coefficients, _ = _robust_fit(theta, radius, HARMONICS, MIN_SCALE_FRACTION * size)
        grid = np.linspace(-math.pi, math.pi, SAMPLES, endpoint=False)
        fitted = _design(grid, HARMONICS) @ coefficients
        if fitted.min() > 0.2 * size:
            points = centre + np.column_stack((fitted * np.cos(grid), fitted * np.sin(grid)))
            return _resample(points, STEP_CM, closed=True)
    points = np.asarray(opening.exterior.coords)[:-1]
    if not opening.exterior.is_ccw:
        points = points[::-1]
    points = _resample(points, STEP_CM, closed=True)
    return _gaussian(points, OPENING_SMOOTHING_CM / STEP_CM, periodic=True)


def _normals(points, closed):
    """Unit in-plane normals to the right of travel: out of a CCW opening, into its rim."""
    tangents = (np.roll(points, -1, 0) - np.roll(points, 1, 0)) if closed else np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    return np.column_stack((tangents[:, 1], -tangents[:, 0]))


def _runs(flags):
    """(start, length) of each run of True in a circular array."""
    if flags.all():
        return [(0, len(flags))]
    if not flags.any():
        return []
    shift = int(np.argmin(flags))
    rolled = np.roll(flags, -shift)
    edges = np.flatnonzero(np.diff(np.r_[0, rolled.astype(np.int8), 0]))
    return [((start + shift) % len(flags), end - start) for start, end in zip(edges[::2], edges[1::2])]


def _outward_thickness(material, points, normals):
    """Material depth (cm) outward from each opening point, along its normal.

    Counted from the first sample in material: a smoothed opening can lie a hair
    inside the lens, where the first samples are not yet frame.
    """
    step = STEP_CM / 2
    steps = np.arange(-2 * step, MAX_PROBE_CM, step)
    probes = points[:, None] + normals[:, None] * steps[None, :, None]
    inside = shapely.contains_xy(material, probes[..., 0], probes[..., 1])
    first_in = np.argmax(inside, axis=1)
    after = np.arange(len(steps))[None, :] >= first_in[:, None]
    leaves = after & ~inside
    first_out = np.where(leaves.any(axis=1), np.argmax(leaves, axis=1), len(steps))
    return np.where(inside.any(axis=1), (first_out - first_in) * step, 0.0)


def _tube(points_2d, half_width, half_depth, frame_width, curvature, closed):
    """A constant rounded-rectangle section swept along a front-view curve.

    The section's width lies in the front view (normal to the curve), its depth
    along Z; the centre sits half_depth behind the frame's front surface.
    """
    z = wrap_offset(points_2d[:, 0], frame_width, curvature) - half_depth
    path = np.column_stack((points_2d, z))
    tangents = (np.roll(path, -1, 0) - np.roll(path, 1, 0)) if closed else np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    across = np.column_stack((-tangents[:, 1], tangents[:, 0], np.zeros(len(path))))
    across -= tangents * (across * tangents).sum(1, keepdims=True)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    depth = np.cross(tangents, across)
    angles = np.linspace(0, 2 * np.pi, SECTION_POINTS, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    ring = np.stack((half_width * np.sign(cos) * np.abs(cos) ** SECTION_SQUARENESS,
                     half_depth * np.sign(sin) * np.abs(sin) ** SECTION_SQUARENESS), axis=1)
    count = len(ring)
    rings = path[:, None] + ring[None, :, 0, None] * across[:, None] + ring[None, :, 1, None] * depth[:, None]
    vertices = rings.reshape(-1, 3)
    levels = len(path) if closed else len(path) - 1
    faces = []
    for level in range(levels):
        nxt = (level + 1) % len(path)
        for i in range(count):
            a, b = level * count + i, level * count + (i + 1) % count
            c, d = nxt * count + i, nxt * count + (i + 1) % count
            faces += [(a, c, b), (b, c, d)]
    if not closed:
        start, end = len(vertices), len(vertices) + 1
        vertices = np.vstack((vertices, path[0], path[-1]))
        last = (len(path) - 1) * count
        for i in range(count):
            faces.append((start, i, (i + 1) % count))
            faces.append((end, last + (i + 1) % count, last + i))
    tube = trimesh.Trimesh(vertices, np.array(faces), process=False)
    if tube.volume < 0:
        tube.invert()
    return tube


def _pad_parts(rim_point_2d, side, frame_width, curvature, arm_radius):
    """(arm, pad): a metal arm from the rim's centre line back to a clear pad by the nose."""
    x, y = rim_point_2d
    front = float(wrap_offset(x, frame_width, curvature))
    start = np.array((x, y, front - WIRE_DEPTH_CM / 2))
    centre = np.array((x - side * PAD_NASAL_SHIFT_CM, y, front - WIRE_DEPTH_CM - PAD_ARM_LENGTH_CM))
    control = np.array((start, start + (0, 0, -0.2), centre + (side * 0.1, 0.0, 0.15), centre))
    path = flatten_cubics([control], 0.002)
    path = _resample(path, TUBE_STEP_CM, closed=False)
    arm = sweep_section(path, section_ring(arm_radius, arm_radius))
    pad = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    pad.apply_scale(PAD_SIZE_CM)
    pad.apply_transform(trimesh.transformations.rotation_matrix(math.radians(side * PAD_TILT_DEGREES), UP))
    pad.apply_translation(centre)
    return arm, pad


def _bridge_curve(bridge, acetate, openings, half_width):
    """Front-view points of an arch y = a + b x^2 along the top of the photographed bridge, or None."""
    left, right = openings
    x_left, x_right = left.bounds[2], right.bounds[0]
    if x_right - x_left < 4 * half_width or bridge.is_empty or bridge.area < 1e-3:
        return None
    y_min, y_max = min(left.bounds[1], right.bounds[1]), max(left.bounds[3], right.bounds[3]) + 1.0
    columns, tops = [], []
    # The middle of the span: next to the brows, their light bevels would pull the arch.
    middle = BRIDGE_FIT_SPAN * min(abs(x_left), abs(x_right))
    for x in np.linspace(-middle, middle, 41):
        line = shapely.LineString([(x, y_min), (x, y_max)]).intersection(bridge)
        segments = [part for part in getattr(line, "geoms", [line]) if part.length > 0]
        if segments:
            top = max(segments, key=lambda part: part.bounds[3])
            columns.append(x)
            tops.append((top.bounds[1] + top.bounds[3]) / 2)
    if len(columns) < 5:
        return None
    columns, tops = np.array(columns), np.array(tops)
    design = np.column_stack((np.ones_like(columns), columns ** 2))
    (a, b), *_ = np.linalg.lstsq(design, tops, rcond=None)
    span = max(abs(columns.min()), abs(columns.max()))
    # Ends inside the brows: carry on until within acetate, END_TUCK_CM past its edge.
    reach = span
    limit = max(abs(x_left), abs(x_right)) + END_TUCK_CM
    while reach < limit and not all(acetate.contains(Point(side * reach, a + b * reach ** 2)) for side in (-1, 1)):
        reach += STEP_CM
    if not all(acetate.contains(Point(side * reach, a + b * reach ** 2)) for side in (-1, 1)):
        return None
    reach += END_TUCK_CM
    xs = np.linspace(-reach, reach, max(3, int(round(2 * reach / TUBE_STEP_CM)) + 1))
    return np.column_stack((xs, a + b * xs ** 2)), {"arch_height_cm": round(float(-b * span ** 2), 3),
                                                    "bridge_y_cm": round(float(a), 3)}


def build_wire_parts(image, mask, polygons, params):
    """WireParts for a front with metal rims, or None (the traced front is kept).

    image, mask -- the photo (BGR) and the silhouette the polygons were traced from
    polygons    -- mask_to_polygons(mask), working pixels
    params      -- GlassesParameters
    """
    frame = mask > 0
    if not frame.any() or not polygons:
        return None
    xs = np.nonzero(frame)[1]
    rgb = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2RGB)
    metal = (_metal_regions(rgb, frame, xs.max() + 1 - xs.min()) > 0.5) & frame
    if not metal.any():
        return None

    frame_width, curvature = params.frame_width, params.frame_curvature
    polygons_cm = scale_polygons_to_cm(polygons, frame_width)
    material = unary_union(polygons_cm)
    openings = sorted(sorted((Polygon(ring) for polygon in polygons_cm for ring in polygon.interiors),
                             key=lambda opening: -opening.area)[:2], key=lambda opening: opening.centroid.x)
    if len(openings) != 2:
        return None
    image_scale, image_offset = working_to_image(mask)
    cm_per_working, working_center = working_to_cm(polygons, frame_width)
    cm_per_px = cm_per_working / float(np.mean(image_scale))

    def to_px(points_cm):
        working = points_cm * (1.0, -1.0) / cm_per_working + working_center
        return working * image_scale + image_offset

    def image_to_cm(pixels):
        working = (pixels - image_offset) / image_scale
        return (working - working_center) * cm_per_working * (1.0, -1.0)

    traced = _median_width(metal)
    width = DEFAULT_WIRE_CM if traced is None else float(np.clip(traced * cm_per_px, MIN_WIRE_CM, MAX_WIRE_CM))
    half_width, half_depth = width / 2, max(WIRE_DEPTH_CM, width) / 2
    near_metal = cv2.dilate(metal.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def metal_share(points_cm):
        pixels = np.round(to_px(points_cm)).astype(int)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, mask.shape[1] - 1)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, mask.shape[0] - 1)
        return float(near_metal[pixels[:, 1], pixels[:, 0]].mean())

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    light_px = frame & (cv2.blur(lab[..., 0] * 100 / 255, (3, 3)) > BRIDGE_MIN_LIGHTNESS) \
        & (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 12)
    light_px = cv2.dilate(light_px.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def light_share(points_cm):
        pixels = np.round(to_px(points_cm)).astype(int)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, mask.shape[1] - 1)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, mask.shape[0] - 1)
        return float(light_px[pixels[:, 1], pixels[:, 0]].mean())

    limit = WIRE_FRACTION * frame_width
    rims, evidence, wire_paths, rim_paths, loops = {}, {"width_mm": round(10 * width, 2)}, [], {}, []
    for name, opening in zip((LEFT_RIM, RIGHT_RIM), openings):
        ring = _smooth_ring(opening)
        normals = _normals(ring, closed=True)
        thin = _outward_thickness(material, ring, normals) < limit
        for start, length in _runs(~thin):
            if length * STEP_CM < GAP_MERGE_CM and not (~thin).all():
                thin[(start + np.arange(length)) % len(thin)] = True
        runs = [run for run in _runs(thin) if run[1] * STEP_CM >= MIN_RUN_CM]
        pieces, shares = [], []
        # A rim that runs on under the brow shows there as a silver line along the
        # brow's edge: then it is one closed loop, as browline rims are made.
        covered = np.zeros(len(ring), bool)
        for start, length in runs:
            covered[(start + np.arange(length)) % len(ring)] = True
        rest = ~covered
        looped = (runs and rest.any()
                  and metal_share(ring[covered] + normals[covered] * half_width) >= MIN_RUN_METAL
                  and light_share(ring[rest] + normals[rest] * half_width) >= CLOSE_LOOP_LIGHT)
        if looped:
            runs = [(0, len(ring))]
            loops.append(ring)
            evidence[f"{name}_loop_light_share"] = round(light_share(ring[rest] + normals[rest] * half_width), 2)
        for start, length in runs:
            closed = length == len(ring)
            tuck = 0 if closed else int(round(END_TUCK_CM / STEP_CM))
            index = (start - tuck + np.arange(length + 2 * tuck)) % len(ring)
            centre = ring[index] + normals[index] * half_width
            share = metal_share(ring[index[tuck:len(index) - tuck]] + normals[index[tuck:len(index) - tuck]] * half_width)
            shares.append(round(share, 2))
            if share < MIN_RUN_METAL and not looped:
                continue
            centre = _gaussian(_resample(centre, TUBE_STEP_CM, closed), 0.5, closed)
            pieces.append(_tube(centre, half_width, half_depth, frame_width, curvature, closed))
            wire_paths.append(centre)
            rim_paths.setdefault(name, []).append(centre)
        evidence[name] = {"runs_cm": [round(length * STEP_CM, 2) for _, length in runs], "metal_share": shares}
        if pieces:
            rims[name] = trimesh.util.concatenate(pieces)
    if not rims:
        return None

    # The acetate front: the frame without its thin parts (opening = erode, then dilate).
    radius = OPENING_RADIUS_FRACTION * frame_width
    broad = material.buffer(-radius, join_style="round").buffer(radius, join_style="round")
    thin_parts = material.difference(broad)
    wire_reach = unary_union([shapely.LineString(path).buffer(half_width + 0.05) for path in wire_paths])
    replaced = [part for part in getattr(thin_parts, "geoms", [thin_parts])
                if part.area >= MIN_STRAY_AREA_CM2 and part.intersects(wire_reach)]
    acetate = material.difference(unary_union(replaced)) if replaced else material
    for ring in loops:  # the brow's edge steps back behind the looped rim
        acetate = acetate.difference(Polygon(ring).buffer(LOOP_CLEARANCE * width))

    parts, contacts = dict(rims), [("front_frame", name) for name in rims]
    # The bridge: frame between the lenses that photographs light and neutral is
    # metal (acetate is dark, or coloured). Its traced shape is a broken double wire
    # and nose-pad arm roots; it is replaced by one arch when the brows then stand
    # apart and the arch's ends reach into both of them.
    light = _light_metal_cm(rgb, frame, to_px, image_to_cm, openings, cm_per_px)
    without = _polygons(acetate.difference(light.buffer(cm_per_px)))
    without = unary_union([polygon for polygon in without if polygon.area >= MIN_STRAY_AREA_CM2]) \
        if without else acetate
    bridge = None
    if not light.is_empty and not any(polygon.bounds[0] < 0 < polygon.bounds[2] for polygon in _polygons(without)):
        bridge = _bridge_curve(light, without, openings, half_width)
    if bridge is not None:
        curve, evidence["bridge"] = bridge
        parts[WIRE_BRIDGE] = _tube(curve, BRIDGE_WIDTH_FACTOR * half_width, half_depth, frame_width,
                                   curvature, closed=False)
        contacts.append(("front_frame", WIRE_BRIDGE))
        acetate = without
    else:
        evidence["bridge"] = "traced"

    # Edges left by pixel-traced subtractions are stair-stepped; spurs and notches
    # narrower than 2 * EDGE_SMOOTHING_CM go (open, then close).
    acetate = acetate.buffer(-EDGE_SMOOTHING_CM).buffer(2 * EDGE_SMOOTHING_CM).buffer(-EDGE_SMOOTHING_CM)
    acetate = acetate.simplify(OUTLINE_TOLERANCE_CM, preserve_topology=True)  # buffers add many vertices
    acetate_polygons = [polygon for polygon in _polygons(acetate) if polygon.area >= MIN_STRAY_AREA_CM2]
    if sum(polygon.area for polygon in acetate_polygons) < MIN_ACETATE_SHARE * material.area:
        return None
    for side in (-1, 1):  # hinges mount on acetate end pieces
        if not MultiPolygon(acetate_polygons).buffer(1e-3).contains(Point(estimate_hinge_anchor(polygons_cm, side, params.hinge))):
            return None

    for side, rim, arm_name, pad_name, opening in ((-1, LEFT_RIM, LEFT_PAD_ARM, LEFT_NOSE_PAD, openings[0]),
                                                   (1, RIGHT_RIM, RIGHT_PAD_ARM, RIGHT_NOSE_PAD, openings[1])):
        if rim not in rims:
            continue
        # On the nasal side of the rim, PAD_HEIGHT_BELOW_CENTER of the lens height below its centre.
        _, y_min, _, y_max = opening.bounds
        target_y = opening.centroid.y - PAD_HEIGHT_BELOW_CENTER * (y_max - y_min)
        points = np.vstack([path for path in rim_paths[rim]])
        level = points[np.abs(points[:, 1] - target_y) < 0.1]
        if not len(level):
            continue
        point = level[np.argmin(np.abs(level[:, 0]))]
        arm, pad = _pad_parts(point, side, frame_width, curvature, PAD_ARM_RADIUS_FACTOR * width)
        parts[arm_name], parts[pad_name] = arm, pad
        contacts += [(rim, arm_name), (arm_name, pad_name)]

    zone = np.zeros(mask.shape, np.uint8)
    reach_px = max(1, int(math.ceil(WIRE_TEXTURE_REACH * width / cm_per_px)))
    curves = wire_paths + ([curve] if bridge is not None else [])
    for path in curves:
        cv2.polylines(zone, [np.round(to_px(path)).astype(np.int32)], False, 1, 2 * reach_px + 1)
    return WireParts(acetate_cm=acetate_polygons, parts=parts, contacts=contacts,
                     color=wire_color(np.median(rgb[metal], axis=0)), width_cm=width, evidence=evidence,
                     untrusted_px=(zone > 0) & light_px)


CLOSE_LOOP_LIGHT = 0.4      # share of a brow edge that must show the rim's silver line
EDGE_SMOOTHING_CM = 0.04
OUTLINE_TOLERANCE_CM = 0.003
WIRE_TEXTURE_REACH = 1.5    # of the wire width: light photo pixels this near a wire are wire, not acetate
LOOP_CLEARANCE = 0.9        # of the wire width: the brow edge behind a looped rim
BRIDGE_FIT_SPAN = 0.7       # share of the half-gap between the lenses the arch is fitted over
BRIDGE_MIN_LIGHTNESS = 45   # L*: polished metal photographs light; black acetate doesn't
BRIDGE_MIN_PIXELS = 15


def _light_metal_cm(rgb, frame, to_px, image_to_cm, openings, cm_per_px):
    """The light, neutral frame between the two lens openings, as cm polygons (may be empty)."""
    x_left = to_px(np.array([[openings[0].bounds[2], 0.0]]))[0, 0]
    x_right = to_px(np.array([[openings[1].bounds[0], 0.0]]))[0, 0]
    zone = np.zeros(frame.shape, bool)
    zone[:, int(math.ceil(x_left)):int(math.floor(x_right)) + 1] = True
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = cv2.blur(lab[..., 0] * 100 / 255, (3, 3))
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    light = (frame & zone & (lightness > BRIDGE_MIN_LIGHTNESS) & (chroma < 12)).astype(np.uint8)
    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < BRIDGE_MIN_PIXELS or len(contour) < 3:
            continue
        polygon = Polygon(image_to_cm(contour.reshape(-1, 2).astype(np.float64))).buffer(0)
        polygons += _polygons(polygon)
    if not polygons:
        return Polygon()
    return unary_union(polygons).buffer(cm_per_px / 2)


def _polygons(geometry):
    if geometry.is_empty:
        return []
    return [part for part in getattr(geometry, "geoms", [geometry]) if isinstance(part, Polygon)]
