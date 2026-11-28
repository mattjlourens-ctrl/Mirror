"""Texture and materials for the complete model, taken from the product photo.

What comes from the photo, and what is estimated
------------------------------------------------
- The front of the frame shows the photo itself: every point on the front
  surface samples the photo pixel it was traced from.
- Side walls and the back can't be seen in a front view. They sample the same
  place in a copy of the photo with highlights flattened, so a pattern that runs
  through the material continues around the edge, without the photographer's
  reflections stretched across surfaces they never lit.
- Temples take the typical colour of the frame's end pieces, where they attach.
  Hinges match the frame unless metal is chosen; a front view can't tell.
- Metal and non-metal parts of the front are told apart in the photo (see
  _metal_regions): thin parts that look like polished wire become metallic in a
  metallic-roughness texture; everything else stays dielectric. Roughness values
  are settings, not measurements.
- Colour factors are written in linear light, as glTF specifies; the texture is
  sRGB, as glTF specifies for colour textures.

The texture
-----------
One image holds two halves, stacked: the photo crop on top, the flattened copy
below. Frame pixels next to the silhouette are a blend of frame and background,
so the texture only trusts pixels a little inside the frame, and every other
texel takes the colour of the nearest trusted one. Texture filtering near the
outline then never reaches white background.

UV coordinates follow trimesh: (0, 0) is the bottom-left of the image.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from image_to_3d.errors import SegmentationError
from image_to_3d.mesh import working_to_cm, working_to_image

TEXTURE_MARGIN_PX = 8      # around the frame, so filtering stays on frame colours
MAX_TEXTURE_SIZE_PX = 2048
UNTRUSTED_EDGE_PX = 2      # outline pixels blended with the background
HIGHLIGHT_PERCENTILE = 75  # edges are no lighter than this share of frame pixels
END_PIECE_FRACTION = 0.12  # of the frame's width, at each side, for the temple colour
FRONT_NORMAL_Z = 0.5       # faces turned further from the viewer use the edge half

METAL_COLOR = (170, 170, 175)
# Metal detection on the front, as fractions of the frame's width in pixels or Lab units.
THIN_PART_FRACTION = 0.015   # parts narrower than this can be wire (a brow is ~0.03)
METAL_MIN_LIGHTNESS = 45     # L*: polished metal photographs light...
METAL_MAX_CHROMA = 12        # ...and nearly neutral (gold and coloured wire are left alone)
METAL_MIN_BANDING = 8        # L* std across a 5 px window: bright core between dark edges
METAL_MIN_SHARE = 0.5        # of a thin region's pixels that must look like metal
METAL_TEXTURE_ROUGHNESS = 0.55
METAL_SPREAD_STEPS = 3      # rounds of growing metal into neighbouring thin, neutral pieces
METAL_SPREAD_MIN_LIGHTNESS = 35
METAL_MIN_FRAME_SHARE = 0.02
PAD_COLOR = (230, 230, 222)  # clear silicone, slightly milky
PAD_ALPHA = 110


@dataclass(frozen=True)
class MaterialSettings:
    """Material properties the photo can't measure."""
    frame_roughness: float = 0.6  # 0 = mirror-like, 1 = fully matte
    hinge_material: str = "match"  # "match" the frame colour, or "metal"
    metal_roughness: float = 0.3
    pad_roughness: float = 0.5

    def validate(self):
        for name in ("frame_roughness", "metal_roughness", "pad_roughness"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name.replace('_', ' ')} must be between 0 and 1")
        if self.hinge_material not in ("match", "metal"):
            raise ValueError("hinge material must be 'match' or 'metal'")


@dataclass(frozen=True, eq=False)
class ImageMapping:
    """Front-view centimetres (X right, Y up) <-> photo pixels (centres at integers)."""
    image_scale: np.ndarray    # (2,) image = image_scale * working + image_offset
    image_offset: np.ndarray
    cm_per_working: float      # cm = cm_per_working * (working - working_center), Y flipped
    working_center: np.ndarray

    def cm_to_image(self, points_cm):
        points_cm = np.asarray(points_cm, dtype=np.float64)
        working = points_cm * (1.0, -1.0) / self.cm_per_working + self.working_center
        return working * self.image_scale + self.image_offset

    def image_to_cm(self, pixels):
        working = (np.asarray(pixels, dtype=np.float64) - self.image_offset) / self.image_scale
        return (working - self.working_center) * self.cm_per_working * (1.0, -1.0)


@dataclass(frozen=True, eq=False)
class FrameAppearance:
    texture: np.ndarray    # (2H, W, 3) uint8 RGB: photo above, flattened copy below
    crop_origin: np.ndarray  # photo pixel (x, y) at the texture's top-left corner
    crop_size: np.ndarray    # (width, height) of that crop in photo pixels
    mapping: ImageMapping
    frame_color: tuple     # RGB
    temple_color: tuple
    settings: MaterialSettings
    metal: np.ndarray = None  # (2H, W) float 0..1, laid out like `texture`; None = no metal

    def metallic_roughness(self):
        """glTF metallic-roughness texture (G roughness, B metalness) for the front, or None.

        Roughness is scaled against the material's roughnessFactor (frame_roughness),
        which stays what renderers without the texture use.
        """
        if self.metal is None or not self.metal.any():
            return None
        factor = max(self.settings.frame_roughness, 1e-3)
        roughness = (1 - self.metal) * self.settings.frame_roughness + self.metal * METAL_TEXTURE_ROUGHNESS
        image = np.zeros((*self.metal.shape, 3), np.uint8)
        image[..., 0] = 255  # occlusion channel, unused
        image[..., 1] = np.clip(np.round(255 * roughness / factor), 0, 255)
        image[..., 2] = np.round(255 * self.metal)
        return image

    def uv_at(self, points_cm, front=True):
        """(N, 2) UVs for front-view positions, in the photo or the edge half."""
        pixels = self.mapping.cm_to_image(points_cm)
        u = (pixels[:, 0] - self.crop_origin[0] + 0.5) / self.crop_size[0]
        row = (pixels[:, 1] - self.crop_origin[1] + 0.5) / self.crop_size[1]
        v = (1.0 - row / 2) if front else (0.5 - row / 2)
        return np.stack((u, v), axis=1)

    def materials(self):
        """glTF PBR values per role ("front", "frame", "temple", "hinge", "pad")."""
        settings = self.settings
        frame = dict(baseColorFactor=(*linear_factor(self.frame_color), 255), metallicFactor=0.0,
                     roughnessFactor=settings.frame_roughness)
        if settings.hinge_material == "metal":
            hinge = dict(baseColorFactor=(*linear_factor(METAL_COLOR), 255), metallicFactor=0.9,
                         roughnessFactor=settings.metal_roughness)
        else:
            hinge = frame
        return {
            "front": dict(baseColorFactor=(255, 255, 255, 255),
                          metallicFactor=0.0 if self.metallic_roughness() is None else 1.0,
                          roughnessFactor=settings.frame_roughness),
            "frame": frame,
            "temple": dict(frame, baseColorFactor=(*linear_factor(self.temple_color), 255)),
            "hinge": hinge,
            "pad": dict(baseColorFactor=(*linear_factor(PAD_COLOR), PAD_ALPHA), metallicFactor=0.0,
                        roughnessFactor=settings.pad_roughness, alphaMode="BLEND"),
        }


def _nearest_trusted(rgb, trusted):
    """Every pixel takes the colour of the nearest trusted pixel."""
    if trusted.all():
        return rgb.copy()
    _, labels = cv2.distanceTransformWithLabels((~trusted).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    # Labels number the trusted pixels in raster order, starting at 1.
    return rgb[trusted][labels - 1]


def _flatten_highlights(rgb, trusted):
    """Clamp lightness to a high percentile of the frame's, keeping hue and chroma."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    limit = np.percentile(lab[..., 0][trusted], HIGHLIGHT_PERCENTILE)
    lab[..., 0] = np.minimum(lab[..., 0], np.uint8(round(limit)))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def linear_factor(rgb):
    """An sRGB colour (0-255) as a glTF colour factor: linear light, scaled to 0-255."""
    return tuple(int(round(255 * value)) for value in srgb_to_linear(np.asarray(rgb, float) / 255.0))


def _metal_regions(rgb, frame, frame_width_px):
    """(H, W) float: 1 where the frame looks like polished metal wire, else 0.

    Deterministic and conservative: only thin parts qualify, and a thin region
    (e.g. one lower rim, or the bridge) is metal as a whole when most of its
    pixels are light, nearly neutral and banded (a bright core between dark
    edge lines, how a polished round wire photographs). Broad parts such as an
    acetate brow never become metal, even where they carry highlights.
    """
    half = cv2.distanceTransform(frame.astype(np.uint8), cv2.DIST_L2, 5)
    # Wide enough that a broad part's edge pixels see its interior (half the limit),
    # no wider: a wider window let a rim's own shadow or a crossing make it "broad".
    reach = 2 * max(1, math.ceil(THIN_PART_FRACTION * frame_width_px / 2)) + 1
    widest = cv2.dilate(half, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    thin = frame & (2 * widest < THIN_PART_FRACTION * frame_width_px)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0] * 100 / 255
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    mean = cv2.blur(lightness, (5, 5))
    banding = np.sqrt(np.maximum(cv2.blur(lightness ** 2, (5, 5)) - mean ** 2, 0))
    looks_metal = (cv2.blur(lightness, (7, 7)) > METAL_MIN_LIGHTNESS) & (chroma < METAL_MAX_CHROMA) \
        & (banding > METAL_MIN_BANDING)
    metal = np.zeros(frame.shape, np.float32)
    count, labels = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    regions = [labels == label for label in range(1, count)]
    pending = []
    for region in regions:
        if region.sum() >= 20 and looks_metal[region].mean() >= METAL_MIN_SHARE:
            metal[region] = 1.0
        else:
            pending.append(region)
    if not metal.any():
        return metal
    # A rim split where a temple or nose-pad arm crossed it leaves short pieces whose
    # own pixels are too few or too shadowed to vote; a neutral thin piece touching
    # metal is the same wire.
    # Black acetate is neutral too, so the piece must also be light enough to be wire.
    neutral = (chroma < METAL_MAX_CHROMA) & (cv2.blur(lightness, (7, 7)) > METAL_SPREAD_MIN_LIGHTNESS)
    for _ in range(METAL_SPREAD_STEPS):
        near = cv2.dilate(metal, np.ones((5, 5), np.uint8)) > 0
        grown = [index for index, region in enumerate(pending)
                 if (region & near).any() and neutral[region].mean() >= METAL_MIN_SHARE]
        if not grown:
            break
        for index in grown:
            metal[pending[index]] = 1.0
        pending = [region for index, region in enumerate(pending) if index not in grown]
    # A metal rim or bridge is a real share of the front; a few light slivers on an
    # acetate frame (a shadow fringe, a bevel highlight) are not metal parts.
    if metal.sum() < METAL_MIN_FRAME_SHARE * frame.sum():
        return np.zeros(frame.shape, np.float32)
    # Wire edges next to a metal region are metal too; soften the boundary with acetate.
    metal = np.maximum(metal, cv2.dilate(metal, np.ones((3, 3), np.uint8)) * frame)
    return np.clip(cv2.GaussianBlur(metal, (0, 0), 1.0), 0, 1)


def _plain_metal(rgb, photo, edges, metal):
    """(photo, edges) with metal parts one uniform colour: the median of the wire.

    A 1 mm wire is a few pixels of photo: a bright core, dark edge lines and
    whatever was reflected. Stretched over the rim's front and walls that reads as
    noise. Shine on metal comes from the renderer's environment reflections instead
    (metallic texture, METAL_TEXTURE_ROUGHNESS), over one plain base colour.
    """
    core = metal > 0.5
    if not core.any():
        return photo, edges
    silver = np.median(rgb[core], axis=0).astype(np.float32)
    # Full strength over the whole part: the soft edge of the map would otherwise let
    # the far-away colours a thin wire's texels were filled from show through.
    weight = np.clip((metal[..., None].astype(np.float32) - 0.1) / 0.15, 0, 1)
    plain = lambda image: np.clip(image * (1 - weight) + silver * weight, 0, 255).astype(np.uint8)
    return plain(photo), plain(edges)


def _median_color(rgb, where):
    return tuple(int(round(value)) for value in np.median(rgb[where], axis=0))


def extract_appearance(image, mask, polygons, frame_width, settings=MaterialSettings(),
                       metal_in_front=True, untrusted=None):
    """Texture, colours and UV mapping for a model built from `polygons`.

    image    -- the photo as loaded (BGR or BGRA, uint8)
    mask     -- the mask the polygons were traced from
    polygons -- mask_to_polygons(mask)
    metal_in_front -- False when the metal parts are separate wire components
                      (wire_parts.py): the front is then acetate only, with no metal map
    untrusted -- optional image-sized bool: photo pixels the texture must not use
                 (wire beside acetate); their texels take the nearest trusted colour
    """
    settings.validate()
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("expected a colour image (BGR or BGRA)")
    if image.shape[:2] != mask.shape:
        raise ValueError("the image and the mask must be the same size")
    frame = mask > 0
    if not frame.any():
        raise SegmentationError("No glasses found: the mask is empty")

    image_scale, image_offset = working_to_image(mask)
    cm_per_working, working_center = working_to_cm(polygons, frame_width)
    mapping = ImageMapping(image_scale, image_offset, cm_per_working, working_center)

    ys, xs = np.nonzero(frame)
    margin = TEXTURE_MARGIN_PX
    left, top = xs.min() - margin, ys.min() - margin
    right, bottom = xs.max() + 1 + margin, ys.max() + 1 + margin
    # A frame cropped by the photo's edge still gets its margin: outline vertices
    # lie on the outer edge of edge pixels, and without texels beyond them the
    # (wrapping) texture sampler would blend in the opposite side of the texture.
    # Texels outside the photo are untrusted, so they take the nearest frame colour.
    padded = cv2.copyMakeBorder(np.ascontiguousarray(image[..., :3]), margin, margin, margin, margin,
                                cv2.BORDER_REPLICATE)
    rows, cols = slice(top + margin, bottom + margin), slice(left + margin, right + margin)
    crop_frame = np.pad(frame, margin)[rows, cols]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    trusted = cv2.erode(crop_frame.astype(np.uint8), kernel, iterations=UNTRUSTED_EDGE_PX) > 0
    if untrusted is not None:
        excluded = trusted & np.pad(untrusted, margin)[rows, cols]
        if excluded.sum() < trusted.sum():
            trusted &= ~excluded
    if not trusted.any():  # a frame thinner than the untrusted band
        trusted = crop_frame
    rgb = cv2.cvtColor(np.ascontiguousarray(padded[rows, cols]), cv2.COLOR_BGR2RGB)
    photo = _nearest_trusted(rgb, trusted)
    edges = _flatten_highlights(photo, trusted)
    metal = _metal_regions(rgb, crop_frame, xs.max() + 1 - xs.min()) if metal_in_front \
        else np.zeros(crop_frame.shape, np.float32)
    if metal.any():
        metal = _nearest_trusted(metal, crop_frame)  # filtering near the outline stays on the part
        photo, edges = _plain_metal(rgb, photo, edges, metal)

    columns = np.arange(left, right)[None, :].repeat(bottom - top, axis=0)
    end_width = END_PIECE_FRACTION * (xs.max() + 1 - xs.min())
    ends = trusted & ((columns < xs.min() + end_width) | (columns >= xs.max() + 1 - end_width))
    frame_color = _median_color(edges, trusted)
    temple_color = _median_color(edges, ends) if ends.any() else frame_color

    texture = np.vstack((photo, edges))
    metal = np.vstack((metal, metal)) if metal.any() else None
    longest = max(texture.shape[:2])
    if longest > MAX_TEXTURE_SIZE_PX:
        factor = MAX_TEXTURE_SIZE_PX / longest
        size = (max(1, round(texture.shape[1] * factor)), max(2, 2 * round(photo.shape[0] * factor)))
        texture = cv2.resize(texture, size, interpolation=cv2.INTER_AREA)
        if metal is not None:
            metal = cv2.resize(metal, size, interpolation=cv2.INTER_AREA)

    return FrameAppearance(texture=texture, crop_origin=np.array((left, top)),
                           crop_size=np.array((right - left, bottom - top)), mapping=mapping,
                           frame_color=frame_color, temple_color=temple_color, settings=settings,
                           metal=metal)


def frame_uvs(appearance, front_mesh):
    """(F, 3, 2) UVs per face corner: faces towards the viewer use the photo half."""
    facing = front_mesh.face_normals[:, 2] > FRONT_NORMAL_Z
    corners = front_mesh.vertices[front_mesh.faces][..., :2].reshape(-1, 2)
    on_front = np.repeat(facing, 3)
    uvs = np.where(on_front[:, None], appearance.uv_at(corners, True),
                   appearance.uv_at(corners, False))
    return uvs.reshape(-1, 3, 2)


def textured_frame_mesh(front_mesh, appearance):
    """The front frame with UVs and the texture; geometry unchanged.

    A vertex on the border between the front and an edge is split in two, one per
    half of the texture. Everywhere else vertices stay shared, so the surface has
    no seams.
    """
    import trimesh
    from PIL import Image

    uvs = frame_uvs(appearance, front_mesh).reshape(-1, 2)
    facing = front_mesh.face_normals[:, 2] > FRONT_NORMAL_Z
    keys = np.stack((front_mesh.faces.ravel(), np.repeat(facing, 3)), axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    vertex_uvs = np.zeros((len(unique), 2))
    vertex_uvs[inverse] = uvs
    mesh = trimesh.Trimesh(front_mesh.vertices[unique[:, 0]], inverse.reshape(-1, 3), process=False)
    metallic_roughness = appearance.metallic_roughness()
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(appearance.texture),
        metallicRoughnessTexture=None if metallic_roughness is None else Image.fromarray(metallic_roughness),
        **appearance.materials()["front"])
    mesh.visual = trimesh.visual.TextureVisuals(uv=vertex_uvs, material=material)
    return mesh


# ---- Tinted lenses ---------------------------------------------------------------

MAX_TINT_TRANSMISSION = 0.6   # luminance through the lens vs. beside it; clear lenses are ~1
LENS_SAMPLE_INSET_PX = 4      # stay clear of the rim when sampling a lens
BACKDROP_RING_PX = (6, 24)    # the backdrop is sampled in this band outside the silhouette
MIN_LENS_OPACITY, MAX_LENS_OPACITY = 0.3, 0.96
LUMINANCE = np.array((0.2126, 0.7152, 0.0722))


def srgb_to_linear(values):
    """sRGB components in 0..1 to linear light (glTF colour factors are linear)."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


@dataclass(frozen=True)
class LensTint:
    """A tinted lens as an absorber, measured against the photo's own backdrop.

    In a product photo a dark lens looks dark because it lets through only part
    of the backdrop's light: photographed = backdrop x transmission. That is
    what is stored, not a surface colour, so a renderer can darken whatever is
    behind the lens (a face) the same way instead of painting a lit grey layer.
    """
    color: tuple          # sRGB 0..255, median of the lens pixels in the photo
    transmission: tuple   # linear RGB 0..1, photographed lens / backdrop
    lightness: float      # Lab L of the photographed colour, 0..100

    @property
    def opacity(self):
        """Alpha for 'over' compositing: the share of light the lens blocks (all channels)."""
        return float(np.clip(1.0 - min(self.transmission), MIN_LENS_OPACITY, MAX_LENS_OPACITY))

    @property
    def cast(self):
        """Linear RGB a lens adds on top of the uniformly darkened background.

        Over a white background, cast * opacity + (1 - opacity) reproduces the
        transmission, so a brown lens stays brown; a neutral lens has none.
        """
        floor = 1.0 - self.opacity
        return tuple(round(float(max(0.0, t - floor) / self.opacity), 4) for t in self.transmission)


def _backdrop_color(image, mask):
    """Median linear RGB of the backdrop just outside the silhouette (white if unknown)."""
    inner, outer = BACKDROP_RING_PX
    near = cv2.dilate(mask, np.ones((2 * outer + 1,) * 2, np.uint8)) > 0
    clear = cv2.dilate(mask, np.ones((2 * inner + 1,) * 2, np.uint8)) == 0
    filled = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    outside = (mask == 0).astype(np.uint8)
    cv2.floodFill(outside, filled, (0, 0), 2)  # outside the frame, not inside a lens
    ring = near & clear & (outside == 2)
    if image.shape[2] == 4:
        ring &= image[..., 3] >= 128
    if ring.sum() < 100:
        return np.ones(3)
    rgb = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2RGB)
    return srgb_to_linear(np.median(rgb[ring], axis=0) / 255.0)


def estimate_lens_tint(image, mask, polygons):
    """LensTint when both lens openings show a tinted lens in the photo, else None.

    Measured on the photo the mask belongs to (rectified if the view was
    angled). A clear lens shows the backdrop, so the light through it matches
    the backdrop beside the frame; only a lens that clearly darkens it, in both
    openings, counts. Comparing with the backdrop (not an absolute lightness)
    keeps clear lenses on a grey backdrop clear and light tints on white tinted.
    """
    from shapely import affinity
    from shapely.geometry import Polygon

    scale, offset = working_to_image(mask)
    openings = sorted((Polygon(ring) for polygon in polygons for ring in polygon.interiors),
                      key=lambda opening: -opening.area)[:2]
    if len(openings) < 2:
        return None
    rgb = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2RGB)
    kernel = np.ones((2 * LENS_SAMPLE_INSET_PX + 1,) * 2, np.uint8)
    samples = []
    for opening in openings:
        pixels = affinity.affine_transform(opening, [scale[0], 0, 0, scale[1], offset[0], offset[1]])
        region = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(region, [np.round(np.asarray(pixels.exterior.coords)).astype(np.int32)], 1)
        region = cv2.erode(region, kernel) > 0
        if image.shape[2] == 4:  # transparent pixels are backdrop, whatever RGB they store
            if np.count_nonzero(image[..., 3][region] < 128) > 0.5 * region.sum():
                return None
            region &= image[..., 3] >= 128
        if region.sum() < 50:
            return None
        samples.append(rgb[region])
    backdrop = np.maximum(_backdrop_color(image, mask), 1e-3)
    per_lens = [np.clip(srgb_to_linear(np.median(sample, axis=0) / 255.0) / backdrop, 0, 1)
                for sample in samples]
    if max(float(LUMINANCE @ t) for t in per_lens) > MAX_TINT_TRANSMISSION:
        return None
    median = np.median(np.vstack(samples), axis=0)
    transmission = np.clip(srgb_to_linear(median / 255.0) / backdrop, 0, 1)
    lightness = float(cv2.cvtColor(np.uint8([[np.round(median)]]), cv2.COLOR_RGB2LAB)[0, 0, 0]) * 100 / 255
    return LensTint(color=tuple(int(round(v)) for v in median),
                    transmission=tuple(round(float(t), 4) for t in transmission),
                    lightness=round(lightness, 1))
