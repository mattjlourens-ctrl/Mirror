"""Measure how closely a generated model looks like its product photo.

    uv run python -m tools.visual_fidelity photo.jpg out_dir/ [--no-render]

A valid GLB is not enough; this compares the model with the photo it came from.
The model is rendered by the website's own three.js scene (tools/render_glb), with an
orthographic camera registered to the rectified photo: the generator's own
cm <-> pixel mapping places every rendered pixel on the photo pixel it was built
from, so differences are model defects, not camera perspective. The registered
render is also warped back into the original (angled) photo with the inverse
rectification homography.

Metrics (metrics.json):
  silhouette   precision / recall / F1 of the rendered front against the photo's frame
               pixels (distance from the backdrop above 35% of the frame's contrast,
               which leaves out shadows), each within 1.5 px
  lenses       IoU of each rendered lens opening with the photo's
  thickness    median local width (mm) of the brow (above the lens centres) and the
               lower rim, rendered vs photo
  colour       median CIE76 dE between render and photo for dark (acetate) and light,
               low-chroma (metal) frame pixels, plus the median L* of each
  symmetry     mirror symmetry of the lens openings (render and traced mask)
  smoothness   outline roughness (RMS px from a smoothed outline) and share of sharp
               turns, from the traced outline the front frame is built from
  mesh         triangle counts, degenerate triangles, smallest angles, watertightness
  components   hinge-to-frame gap and temple direction
  performance  generation seconds per stage, render frame time and triangle count

Writes comparison images next to metrics.json. Nothing here changes the model.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.mesh import mask_to_polygons
from image_to_3d.pipeline import convert_image_to_glasses
from image_to_3d.segmentation import BackgroundEvidence, load_image

RENDERER = Path(__file__).resolve().parent / "render_glb" / "render.mjs"
CORE_CONTRAST = 0.35       # of the frame's contrast: photo pixels that are frame, not shadow
TOLERANCE_PX = 1.5
SKIN_RGB = (198, 160, 140)  # backdrop for posed renders
MODEL_VIEWS = {"front": {"yaw": 0, "occluder": False}, "three_quarter": {"yaw": -35, "occluder": False},
               "side": {"yaw": -88, "occluder": False}}
AR_VIEWS = {"ar_straight": {"yaw": 0}, "ar_left": {"yaw": -18}, "ar_right": {"yaw": 18},
            "ar_down": {"pitch": 12}}


# ---- photo evidence -------------------------------------------------------------

def frame_evidence(image, mask):
    """Photo pixels that are frame material (not shadow), near the traced silhouette."""
    evidence = BackgroundEvidence(image)
    core = evidence.distance > max(evidence.floor, CORE_CONTRAST * evidence.contrast)
    if core.shape != mask.shape:
        core = cv2.resize(core.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    near = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    return core & near


def _openings(mask):
    """The two largest enclosed openings, left first, as boolean images."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))).tolist())
    inner = [i for i in range(1, count) if i not in edge]
    inner = sorted(inner, key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    inner = sorted(inner, key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    return [labels == i for i in inner]


def _closed_evidence(core):
    """Close hairline breaks so the photo's openings are enclosed."""
    return cv2.morphologyEx(core.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _width(region):
    """Median local width (px) of a boolean region: twice the distance on its ridge."""
    if region.sum() < 20:
        return None
    distance = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & region & (distance > 0.5)
    return float(2 * np.median(distance[ridge])) if ridge.any() else None


def _bands(lenses, shape):
    """Per lens: (brow, lower) masks spanning the lens's columns, split at its centre."""
    rows = np.arange(shape[0])[:, None]
    cols = np.arange(shape[1])[None, :]
    bands = []
    for lens in lenses:
        ys, xs = np.nonzero(lens)
        inside = (cols >= np.percentile(xs, 20)) & (cols <= np.percentile(xs, 80))
        bands.append((inside & (rows < ys.mean()), inside & (rows > ys.mean())))
    return bands


def _lab(rgb):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return lab


# ---- geometry ---------------------------------------------------------------------

def _resampled(ring, step=1.0):
    points = np.asarray(ring.coords)[:-1]
    closed = np.vstack((points, points[:1]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    samples = np.arange(0, distance[-1], step)
    return np.stack([np.interp(samples, distance, closed[:, axis]) for axis in range(2)], axis=1)


def outline_smoothness(mask):
    """(RMS px from a smoothed outline, share of sharp turns) over all traced rings."""
    deviations, sharp, total = [], 0, 0
    for polygon in mask_to_polygons(mask):
        for ring in (polygon.exterior, *polygon.interiors):
            points = _resampled(ring)
            if len(points) < 24:
                continue
            kernel = cv2.getGaussianKernel(25, 4.0).ravel()
            padded = np.vstack((points[-12:], points, points[:12]))
            smooth = np.stack([np.convolve(padded[:, a], kernel, "valid") for a in range(2)], axis=1)
            deviations.append(np.linalg.norm(points - smooth, axis=1))
            ahead = np.roll(points, -3, axis=0) - points
            behind = points - np.roll(points, 3, axis=0)
            cos = (ahead * behind).sum(1) / (np.linalg.norm(ahead, axis=1) * np.linalg.norm(behind, axis=1) + 1e-9)
            sharp += int((cos < np.cos(np.radians(35))).sum())
            total += len(points)
    every = np.concatenate(deviations)
    return float(np.sqrt((every ** 2).mean())), sharp / max(total, 1)


def mesh_quality(model):
    out = {}
    for name, mesh in model.components.items():
        triangles = mesh.vertices[mesh.faces]
        a, b, c = (np.linalg.norm(triangles[:, i] - triangles[:, j], axis=1) for i, j in ((1, 2), (0, 2), (0, 1)))
        with np.errstate(invalid="ignore", divide="ignore"):
            angles = np.degrees(np.stack([np.arccos(np.clip((b**2 + c**2 - a**2) / (2*b*c), -1, 1)),
                                          np.arccos(np.clip((a**2 + c**2 - b**2) / (2*a*c), -1, 1))], axis=1))
        out[name] = {"triangles": int(len(mesh.faces)), "degenerate": int((mesh.area_faces < 1e-8).sum()),
                     "min_angle_p1": round(float(np.nanpercentile(angles.min(axis=1), 1)), 2),
                     "watertight": bool(mesh.is_watertight)}
    return out


def component_alignment(model):
    from scipy.spatial import cKDTree
    parts = model.components
    front = cKDTree(parts["front_frame"].vertices)
    out = {}
    for side in ("left", "right"):
        hinge, temple = parts.get(f"{side}_hinge"), parts.get(f"{side}_temple")
        if hinge is not None:
            out[f"{side}_hinge_gap_mm"] = round(10 * float(front.query(hinge.vertices)[0].min()), 2)
            out[f"{side}_hinge_size_mm"] = [round(10 * v, 1) for v in hinge.extents]
        if temple is not None:
            v = temple.vertices
            start, end = v[v[:, 2].argmax()], v[v[:, 2].argmin()]
            outward = np.sign(start[0]) * (end[0] - start[0])
            out[f"{side}_temple_splay_deg"] = round(float(np.degrees(np.arctan2(outward, start[2] - end[2]))), 1)
            out[f"{side}_temple_size_mm"] = [round(10 * float(e), 1) for e in temple.extents]
    return out


def projected_silhouette(result):
    """The front frame's front-facing triangles rasterised into the (rectified) photo.

    Uses the generator's own cm -> pixel mapping, so no browser is needed; this is
    the geometric part of the registered comparison.
    """
    from image_to_3d.assembly import FRONT_FRAME
    from image_to_3d.wire_parts import LEFT_RIM, RIGHT_RIM, WIRE_BRIDGE
    # The front's flat face, and the front half of each wire tube (a tube's outline
    # is where its normal turns sideways). Each part is drawn on its own and the
    # parts combined: one fillPoly call fills by the even-odd rule, so where parts
    # overlap (a rim's end in the brow) they would cancel.
    parts = [(result.model.components[FRONT_FRAME], 0.5)]
    parts += [(result.model.components[name], 0.0) for name in (LEFT_RIM, RIGHT_RIM, WIRE_BRIDGE)
              if name in result.model.components]
    # fillPoly also paints every pixel its outline touches, which adds about a pixel
    # to each thin rim. Rasterise 8x finer and keep pixels more than half covered.
    supersample, shift = 8, 4
    height, width = result.mask.shape
    fine = np.zeros((height * supersample, width * supersample), np.uint8)
    for mesh, facing_z in parts:
        facing = mesh.face_normals[:, 2] > facing_z
        corners = mesh.vertices[mesh.faces[facing]][..., :2].reshape(-1, 2)
        pixels = result.appearance.mapping.cm_to_image(corners).reshape(-1, 3, 2)
        layer = np.zeros_like(fine)
        cv2.fillPoly(layer, list(np.round(((pixels + 0.5) * supersample - 0.5) * (1 << shift)).astype(np.int32)),
                     255, lineType=cv2.LINE_8, shift=shift)
        fine |= layer
    return cv2.resize(fine, (width, height), interpolation=cv2.INTER_AREA) > 127


def geometry_fidelity(result):
    """Silhouette, lens and thickness metrics of the projected model against the photo."""
    image = result.image[..., :3]
    core = frame_evidence(image, result.mask)
    projected = projected_silhouette(result)
    rgba = np.zeros((*projected.shape, 4), np.uint8)
    rgba[..., 3] = projected * 255
    rgba[..., :3] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = result.mask.shape
    bounds = _bounds(result.appearance.mapping, width, height)
    metrics = compare(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), result.mask, core, rgba,
                      abs(bounds[1] - bounds[0]) / width)
    metrics.pop("colour", None)  # the projected "render" carries the photo's own colours
    return metrics


# ---- rendering --------------------------------------------------------------------

def _bounds(mapping, width, height):
    """Model-cm coordinates of the image's left/right/bottom/top pixel edges."""
    origin = mapping.cm_to_image(np.array([[0.0, 0.0]]))[0]
    unit_x = mapping.cm_to_image(np.array([[1.0, 0.0]]))[0] - origin
    unit_y = mapping.cm_to_image(np.array([[0.0, 1.0]]))[0] - origin
    to_cm = np.linalg.inv(np.column_stack((unit_x, unit_y)))
    left, top = to_cm @ (np.array((-0.5, -0.5)) - origin)
    right, bottom = to_cm @ (np.array((width - 0.5, height - 0.5)) - origin)
    return [float(left), float(right), float(bottom), float(top)]


def render(glb, out_prefix, registered=None, posed=None):
    job = {"glb": str(Path(glb).resolve()), "out": str(out_prefix)}
    if registered:
        job["registered"] = registered
    if posed:
        job["posed"] = posed
    job_path = Path(f"{out_prefix}-job.json")
    job_path.write_text(json.dumps(job))
    run = subprocess.run(["node", str(RENDERER), str(job_path)], capture_output=True, text=True, timeout=300)
    if run.returncode:
        raise RuntimeError(f"render failed: {run.stderr.strip()[-500:]}")
    lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def _rgba(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)


def _over(rgba, background):
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * alpha + np.asarray(background, np.float32) * (1 - alpha)).astype(np.uint8)


# ---- comparison -------------------------------------------------------------------

def lens_edge_support(photo_rgb, openings):
    """Share of the model's lens outline lying within TOLERANCE_PX of an edge in the photo.

    Works for clear and tinted lenses alike (a tinted lens isn't background, so
    opening IoU against the photo can't judge it): wherever the photo shows the
    lens meeting its rim there is an edge, and an outline that cuts a corner or
    follows a shadow runs where there is none.
    """
    grey = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    median = float(np.median(grey))
    edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 0.33 * median * 0.5, 0.66 * median) > 0
    to_edge = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)
    support = {}
    for side, opening in zip(("left", "right"), openings):
        outline = opening & ~cv2.erode(opening.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        support[side] = round(float((to_edge[outline] <= TOLERANCE_PX).mean()), 3)
    return support


def lower_rim_profile(frame, lens):
    """(widths px, gaps) of the frame just below a lens, column by column over its middle 60 %.

    Width is the run of frame pixels met first going down from the lens's lower edge;
    a column where the lens's edge has no frame directly below it is a gap (a break
    in the rim). Uniform wire gives nearly equal widths and no gaps.
    """
    ys, xs = np.nonzero(lens)
    widths, gaps = [], 0
    for x in range(int(np.percentile(xs, 20)), int(np.percentile(xs, 80)) + 1):
        rows = ys[xs == x]
        if not len(rows):
            continue
        column = frame[rows.max() + 1:, x]
        if not len(column) or not column[:3].any():
            gaps += 1
            continue
        start = int(np.argmax(column))
        end = np.argmin(column[start:]) if not column[start:].all() else len(column) - start
        widths.append(int(end))
    return np.array(widths), gaps


def rim_consistency(core, rendered, photo_lenses, render_lenses):
    """Per lens: lower-rim width spread (coefficient of variation) and breaks, photo vs render.

    Each image is measured below its own lens opening, so a pixel of registration
    offset between them doesn't count as a break.
    """
    out = {}
    for index, side in enumerate(("left", "right")):
        entry = {}
        for name, frame, lenses in (("photo", core, photo_lenses), ("render", rendered, render_lenses)):
            if len(lenses) != 2:
                continue
            widths, gaps = lower_rim_profile(frame, lenses[index])
            if len(widths) >= 10:
                entry[f"{name}_width_cv"] = round(float(widths.std() / max(widths.mean(), 1e-9)), 3)
                entry[f"{name}_breaks"] = int(gaps)
        out[side] = entry
    return out


def metal_speckle(rendered_rgba):
    """Mean |L* - local mean L*| along the centre lines of the render's silver parts.

    Noise from photo pixels varies along a rim; the shading across a round wire
    (highlight to edge) is how metal looks and isn't counted. Measured on the
    skeleton of the light, neutral, opaque pixels, against the mean of skeleton
    pixels within 3 px. None when the render shows too little metal.
    """
    from cv2 import ximgproc
    lab = cv2.cvtColor(rendered_rgba[..., :3], cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0].astype(np.float32) * 100 / 255
    chroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    silver = (rendered_rgba[..., 3] > 200) & (chroma < 12) & (lightness > 35)
    if silver.sum() < 50:
        return None
    line = ximgproc.thinning(silver.astype(np.uint8) * 255) > 0
    if line.sum() < 30:
        return None
    window = np.ones((7, 7), np.float32)
    total = cv2.filter2D(np.where(line, lightness, 0).astype(np.float32), -1, window, borderType=cv2.BORDER_CONSTANT)
    count = cv2.filter2D(line.astype(np.float32), -1, window, borderType=cv2.BORDER_CONSTANT)
    local = total / np.maximum(count, 1)
    return round(float(np.abs(lightness - local)[line].mean()), 2)


def compare(photo_rgb, mask, core, rendered_rgba, cm_per_px):
    rendered = rendered_rgba[..., 3] > 127
    opaque = cv2.erode((rendered_rgba[..., 3] > 250).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    to_core = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    to_render = cv2.distanceTransform((~rendered).astype(np.uint8), cv2.DIST_L2, 5)
    precision = float((to_core[rendered] <= TOLERANCE_PX).mean())
    recall = float((to_render[core] <= TOLERANCE_PX).mean())
    metrics = {"silhouette": {"precision": round(precision, 3), "recall": round(recall, 3),
                              "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3)}}

    photo_lenses = _openings(_closed_evidence(core))
    if len(photo_lenses) < 2:
        photo_lenses = _openings(mask)
    render_lenses = _openings(rendered.astype(np.uint8) * 255)
    if render_lenses:
        metrics["lens_edge_support"] = lens_edge_support(photo_rgb, render_lenses)
    if len(render_lenses) == 2 and len(photo_lenses) == 2:
        metrics["lenses"] = {side: round(float((a & b).sum() / max((a | b).sum(), 1)), 3)
                             for side, a, b in zip(("left_iou", "right_iou"), photo_lenses, render_lenses)}
        thickness = {}
        for side, (brow, lower) in zip(("left", "right"), _bands(photo_lenses, mask.shape)):
            for part, band in (("brow", brow), ("lower", lower)):
                photo_w, render_w = _width(core & band), _width(rendered & band)
                if photo_w and render_w:
                    thickness[f"{side}_{part}_mm"] = {"photo": round(10 * photo_w * cm_per_px, 2),
                                                      "render": round(10 * render_w * cm_per_px, 2)}
        metrics["thickness"] = thickness
        metrics["lower_rims"] = rim_consistency(core, rendered, photo_lenses, render_lenses)

    photo_lab, render_lab = _lab(photo_rgb), _lab(rendered_rgba[..., :3])
    chroma = np.hypot(photo_lab[..., 1], photo_lab[..., 2])
    shared = core & opaque
    classes = {"dark": shared & (photo_lab[..., 0] < 40), "metal": shared & (photo_lab[..., 0] > 55) & (chroma < 10)}
    colour = {}
    for name, region in classes.items():
        if region.sum() < 30:
            continue
        delta = np.linalg.norm(photo_lab[region] - render_lab[region], axis=1)
        colour[name] = {"pixels": int(region.sum()), "dE_median": round(float(np.median(delta)), 1),
                        "photo_L": round(float(np.median(photo_lab[..., 0][region])), 1),
                        "render_L": round(float(np.median(render_lab[..., 0][region])), 1),
                        # Material consistency: interquartile range of rendered lightness
                        # (noise from photo pixels raises it; a plain material lowers it).
                        "render_L_iqr": round(float(np.subtract(*np.percentile(render_lab[..., 0][region], (75, 25)))), 1)}
    metrics["colour"] = colour
    metrics["metal_speckle"] = metal_speckle(rendered_rgba)
    metrics["symmetry"] = {"render": round(analyze_silhouette(rendered.astype(np.uint8) * 255).symmetry, 3),
                           "traced": round(analyze_silhouette(mask).symmetry, 3)}
    return metrics


def overlay(photo_rgb, core, rendered_rgba):
    rendered = rendered_rgba[..., 3] > 127
    view = (0.55 * photo_rgb + 0.45 * 255).astype(np.uint8)
    view[core & ~rendered] = (0, 170, 0)          # photo frame the model misses
    view[rendered & ~core] = (230, 0, 160)        # model where the photo has no frame
    view[rendered & core] = (60, 60, 60)
    return view


def label(image, text):
    out = image.copy()
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 200), 1, cv2.LINE_AA)
    return out


def _fit(image, height):
    return cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height), interpolation=cv2.INTER_AREA)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-render", action="store_true", help="geometry metrics only (no browser)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    result = convert_image_to_glasses(args.photo, args.out / "model.glb")
    seconds = time.perf_counter() - started
    rough, sharp = outline_smoothness(result.mask)
    metrics = {"photo": str(args.photo), "strategy": result.report.strategy,
               "smoothness": {"roughness_px": round(rough, 3), "sharp_turn_share": round(sharp, 4)},
               "mesh": mesh_quality(result.model), "components": component_alignment(result.model),
               "performance": {"generation_s": round(seconds, 2), "stages_s": result.report.stage_seconds}}
    if args.no_render:
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        return 0

    image = result.image[..., :3]
    photo_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = result.mask.shape
    mapping = result.appearance.mapping
    bounds = _bounds(mapping, width, height)
    cm_per_px = abs(bounds[1] - bounds[0]) / width

    from backend.jobs import fit_hints
    from image_to_3d.assembly import GlassesParameters
    from image_to_3d.mesh import scale_polygons_to_cm
    hints = fit_hints(scale_polygons_to_cm(mask_to_polygons(result.mask), GlassesParameters().frame_width))
    prefix = args.out / "render"
    timing = render(args.out / "model.glb", prefix,
                    registered={"width": width, "height": height, "bounds": bounds, "hideLenses": True},
                    posed={"views": {**MODEL_VIEWS, **AR_VIEWS},
                           "lensCentersCm": hints and hints["lens_centers_cm"]})
    metrics["performance"].update({"render_frame_ms": timing.get("frameMs"), "render_triangles": timing.get("triangles")})

    rendered = _rgba(f"{prefix}-registered.png")
    core = frame_evidence(image, result.mask)
    metrics.update(compare(photo_rgb, result.mask, core, rendered, cm_per_px))
    metrics["metal_speckle_views"] = {name: metal_speckle(_rgba(f"{prefix}-{name}.png")) for name in MODEL_VIEWS}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    white = _over(rendered, (255, 255, 255))
    sheet = np.hstack((label(photo_rgb, "photo (rectified)"), label(white, "model (site renderer)"),
                       label(overlay(photo_rgb, core, rendered), "green: missed  magenta: extra")))
    cv2.imwrite(str(args.out / "registered.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    if result.report.rectification is not None:
        original = load_image(args.photo)[..., :3]
        inverse = np.linalg.inv(np.array(result.report.rectification))
        back = cv2.warpPerspective(rendered, inverse, original.shape[1::-1], flags=cv2.INTER_LINEAR)
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        composite = _over(back, (255, 255, 255))
        cv2.imwrite(str(args.out / "source_view.png"), cv2.cvtColor(np.hstack((
            label(original_rgb, "photo"), label(composite, "model front, in the photo's view"))), cv2.COLOR_RGB2BGR))

    tiles = []
    for name in (*MODEL_VIEWS, *AR_VIEWS):
        view = _over(_rgba(f"{prefix}-{name}.png"), SKIN_RGB if name.startswith("ar") else (245, 245, 245))
        ys, xs = np.nonzero(np.abs(view.astype(int) - view[0, 0]).sum(2) > 6)
        if len(xs):
            pad = 30
            view = view[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
        tiles.append(label(_fit(view, 220), name))
    rows = [np.hstack(tiles[:3]), np.hstack(tiles[3:])]
    width_max = max(row.shape[1] for row in rows)
    rows = [cv2.copyMakeBorder(row, 0, 0, 0, width_max - row.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for row in rows]
    cv2.imwrite(str(args.out / "views.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
