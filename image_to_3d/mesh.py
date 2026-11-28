"""Turn a glasses mask into a shallow extruded mesh and export it as GLB.

Mesh coordinates match the accessory-local axes in glasses_3d.py:
  - origin: centre of the silhouette, on the front face
  - X: towards the screen-right lens
  - Y: up
  - Z: forward; the mesh extends back from Z = 0 to Z = -thickness
  - units: centimetres (the exported GLB is in metres, as glTF specifies)
"""
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity, make_valid
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
import trimesh

from image_to_3d.errors import MeshBuildError

# Masks are resampled to this longest side, so outlines don't depend on image size.
WORKING_SIZE_PX = 1024
OUTLINE_TOLERANCE_PX = 1.0  # how far simplified outlines may stray from the mask
# Pixel staircases and threshold noise are smoothed out of traced outlines with a
# Gaussian along the contour (sigma in working pixels, about 0.2 mm on a 14 cm frame).
# A polygon whose smoothed outline changes its area by more than MAX_SMOOTHING_AREA
# or loses a hole keeps its traced outline.
OUTLINE_SMOOTHING_PX = 1.5
MAX_SMOOTHING_AREA = 0.03
MIN_POLYGON_AREA_PX = 16.0
CM_TO_M = 0.01


@dataclass(frozen=True)
class FrameDimensions:
    """Mesh measurements in centimetres."""
    frame_width: float = 14.0  # outer edge to outer edge, as in GlassesDimensions
    thickness: float = 0.4     # front to back depth of the extrusion

    def validate(self):
        for value in (self.frame_width, self.thickness):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("frame width and thickness must be positive numbers")


def _working_crop(mask):
    """(left, top) of the mask's content, its (width, height), and the working size."""
    ys, xs = np.nonzero(mask)
    left, top = xs.min(), ys.min()
    width, height = xs.max() + 1 - left, ys.max() + 1 - top
    scale = WORKING_SIZE_PX / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return (left, top), (width, height), size


def working_to_image(mask):
    """(scale, offset) per axis: image = scale * working + offset, for mask_to_polygons output.

    Pixel centres are at integer coordinates in both. Working coordinates have a
    one pixel border, and cv2.resize maps the centre of pixel i to (i + 0.5) / s - 0.5.
    """
    (left, top), (width, height), (working_w, working_h) = _working_crop(mask)
    scale = np.array((width / working_w, height / working_h))
    # image = origin + (working - 1 + 0.5) * scale - 0.5
    return scale, np.array((left, top)) - 0.5 * scale - 0.5


def _resample_to_working_size(mask):
    """Crop the mask to its content and scale it to the working resolution."""
    (left, top), (width, height), size = _working_crop(mask)
    cropped = mask[top:top + height, left:left + width]
    scale = WORKING_SIZE_PX / max(height, width)
    if scale < 1:
        # Keep any covered pixel: thin rims must not break, which would merge
        # lens openings into the background.
        resized = cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)
        binary = resized > 0
    else:
        resized = cv2.resize(cropped, size, interpolation=cv2.INTER_LINEAR)
        binary = resized > 127
    return np.pad(binary.astype(np.uint8) * 255, 1)


CORNER_ANGLE_DEGREES = 55.0  # turns sharper than this (over CORNER_SPAN_PX) are real corners
CORNER_SPAN_PX = 5           # measured on a lightly smoothed outline, so pixel noise isn't a corner
CORNER_PRESMOOTH_PX = 1.0


def _periodic(values, kernel):
    reach = len(kernel) // 2
    padded = np.concatenate((values[-reach:], values, values[:reach]))
    return np.convolve(padded, kernel, "valid")


def _smoothed(contour, sigma=OUTLINE_SMOOTHING_PX):
    """A closed pixel contour smoothed along its length (periodic Gaussian).

    Pixel staircases turn by small angles and are smoothed away; a real corner
    (a turn sharper than CORNER_ANGLE_DEGREES) keeps its traced points, blending
    into the smoothed outline over the kernel's reach. Points never leave the
    traced contour's bounding box, so a frame cut by the photo edge stays inside it.
    """
    points = contour.reshape(-1, 2).astype(np.float64)
    reach = int(math.ceil(3 * sigma))
    if sigma <= 0 or len(points) < 2 * reach + 2 * CORNER_SPAN_PX + 3:
        return points
    kernel = cv2.getGaussianKernel(2 * reach + 1, sigma).ravel()
    smooth = np.stack([_periodic(points[:, axis], kernel) for axis in range(2)], axis=1)
    light = np.stack([_periodic(points[:, axis], cv2.getGaussianKernel(7, CORNER_PRESMOOTH_PX).ravel())
                      for axis in range(2)], axis=1)
    ahead = np.roll(light, -CORNER_SPAN_PX, axis=0) - light
    behind = light - np.roll(light, CORNER_SPAN_PX, axis=0)
    cos = (ahead * behind).sum(1) / (np.linalg.norm(ahead, axis=1) * np.linalg.norm(behind, axis=1) + 1e-9)
    corner = (cos < math.cos(math.radians(CORNER_ANGLE_DEGREES))).astype(np.float64)
    keep = np.clip(_periodic(corner, np.ones(2 * reach + 1)), 0, 1)  # 1 near a corner
    blended = keep[:, None] * points + (1 - keep[:, None]) * smooth
    return np.clip(blended, points.min(axis=0), points.max(axis=0))


def _simplified_ring(contour, smooth=True):
    if not smooth:
        ring = cv2.approxPolyDP(contour, OUTLINE_TOLERANCE_PX, True).reshape(-1, 2).astype(np.float64)
        return ring if len(ring) >= 3 else None
    # 1/64 px steps are exact in float32 (approxPolyDP's type) at working sizes.
    points = np.round(_smoothed(contour) * 64) / 64
    ring = cv2.approxPolyDP(points.astype(np.float32).reshape(-1, 1, 2), OUTLINE_TOLERANCE_PX, True)
    ring = ring.reshape(-1, 2).astype(np.float64)
    return ring if len(ring) >= 3 else None


def _polygon(contours, hierarchy, index, smooth):
    outer = _simplified_ring(contours[index], smooth)
    if outer is None:
        return None
    holes = []
    hole_index = hierarchy[index][2]
    while hole_index != -1:
        hole = _simplified_ring(contours[hole_index], smooth)
        if hole is not None:
            holes.append(hole)
        hole_index = hierarchy[hole_index][0]
    return Polygon(outer, holes)


def _polygons_from_contours(contours, hierarchy):
    """Pair each outer contour with its holes; RETR_CCOMP gives two levels."""
    polygons = []
    for index, contour in enumerate(contours):
        if hierarchy[index][3] != -1:
            continue
        traced = _polygon(contours, hierarchy, index, smooth=False)
        if traced is None:
            continue
        smoothed = _polygon(contours, hierarchy, index, smooth=True)
        # Validity is restored below (make_valid), for traced outlines too.
        keep = (smoothed is not None and len(smoothed.interiors) == len(traced.interiors)
                and abs(smoothed.area - traced.area) <= MAX_SMOOTHING_AREA * traced.area)
        polygons.append(smoothed if keep else traced)
    return polygons


def mask_to_polygons(mask):
    """Trace a mask into valid, disjoint polygons, with openings as interior rings.

    Coordinates are working-resolution pixels (Y down), left to right by part.
    """
    if not mask.any():
        return []
    working = _resample_to_working_size(mask)
    contours, hierarchy = cv2.findContours(working, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:  # everything rounded away at the working resolution
        return []
    traced = _polygons_from_contours(contours, hierarchy[0])
    # Contours run through pixel centres, half a pixel inside the true edge of
    # the frame on both sides; growing by that much restores the rim's width.
    grown = [make_valid(polygon).buffer(0.5, join_style="mitre") for polygon in traced]
    # The content's pixel edges (inside the one pixel border): a mitre at a smoothed
    # point on the crop edge must not reach past them.
    height, width = working.shape
    merged = unary_union(grown).intersection(box(0.5, 0.5, width - 1.5, height - 1.5))
    parts = getattr(merged, "geoms", [merged])  # clipping can leave stray lines in a collection
    kept = [part for part in parts if isinstance(part, Polygon) and part.area >= MIN_POLYGON_AREA_PX]
    return sorted(kept, key=lambda part: part.bounds[0])


def working_to_cm(polygons, frame_width):
    """(cm per working pixel, working-pixel centre (x, y)) used by scale_polygons_to_cm.

    cm_x = scale * (x - centre_x) and cm_y = -scale * (y - centre_y).
    """
    if not polygons:
        raise MeshBuildError("The silhouette has no area to build a mesh from")
    min_x, min_y, max_x, max_y = MultiPolygon(polygons).bounds
    return frame_width / (max_x - min_x), np.array(((min_x + max_x) / 2, (min_y + max_y) / 2))


def scale_polygons_to_cm(polygons, frame_width):
    """Working-pixel polygons -> centimetres: centred on the origin, Y up."""
    scale, (center_x, center_y) = working_to_cm(polygons, frame_width)
    # Negative Y scale flips image-down to mesh-up.
    to_cm = [scale, 0, 0, -scale, -scale * center_x, scale * center_y]
    return [affinity.affine_transform(polygon, to_cm) for polygon in polygons]


def extrude_polygons(polygons_cm, thickness):
    """One mesh from Z = 0 up to Z = thickness; each polygon is a closed shell."""
    return trimesh.util.concatenate([
        trimesh.creation.extrude_polygon(polygon, height=thickness, engine="earcut")
        for polygon in polygons_cm])


def polygons_to_mesh(polygons, dimensions=FrameDimensions()):
    """Extrude polygons into one mesh scaled and placed per the module docstring."""
    dimensions.validate()
    polygons_cm = scale_polygons_to_cm(polygons, dimensions.frame_width)
    mesh = extrude_polygons(polygons_cm, dimensions.thickness)
    mesh.apply_translation((0, 0, -dimensions.thickness))
    if not mesh.is_volume:
        raise MeshBuildError("The extruded silhouette is not a closed, consistent volume")
    return mesh


def build_frame_mesh(mask, dimensions=FrameDimensions()):
    """Build the shallow frame mesh directly from a mask."""
    return polygons_to_mesh(mask_to_polygons(mask), dimensions)


def _with_material_extensions(data, material_extensions):
    """GLB bytes with glTF extensions added to the named materials."""
    import json
    import struct
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    json_length, json_type = struct.unpack_from("<I4s", data, 12)
    if magic != b"glTF" or json_type != b"JSON":
        raise MeshBuildError("Trimesh produced an unexpected GLB layout")
    document = json.loads(data[20:20 + json_length])
    used = set(document.get("extensionsUsed", []))
    for material in document.get("materials", []):
        for name, payload in material_extensions.get(material.get("name"), {}).items():
            material.setdefault("extensions", {})[name] = payload
            used.add(name)
    if used:
        document["extensionsUsed"] = sorted(used)
    chunk = json.dumps(document, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    rest = data[20 + json_length:]
    total = 12 + 8 + len(chunk) + len(rest)
    return struct.pack("<4sII", magic, version, total) + struct.pack("<I4s", len(chunk), b"JSON") + chunk + rest


def write_glb(exportable, path, material_extensions=None):
    """Write a mesh or scene that's already in metres; returns the path written.

    material_extensions -- optional {material name: {extension name: payload}}
                           added to the glTF document (trimesh doesn't write them).
    """
    path = Path(path)
    if path.suffix.lower() != ".glb":
        raise ValueError(f"Output file must end in .glb: {path}")
    if exportable.is_empty:
        raise MeshBuildError("Cannot export an empty mesh")
    data = exportable.export(file_type="glb")
    if not data:
        raise MeshBuildError("Trimesh produced an empty GLB")
    if material_extensions:
        data = _with_material_extensions(data, material_extensions)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def export_glb(mesh, path):
    """Write the mesh, in metres, to a .glb file; returns the path written."""
    metres = mesh.copy()
    metres.apply_scale(CM_TO_M)
    return write_glb(metres, path)
