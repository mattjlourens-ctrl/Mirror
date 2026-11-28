"""Build, validate and export the complete glasses model.

Every component is in the same coordinates, matching the accessory-local axes in
glasses_3d.py and head_pose.py:
  - origin: centre of the frame's front view, on the front surface at x = 0
  - X: towards the screen-right lens
  - Y: up
  - Z: forward, away from the face; the frame curves back and the temples run to -Z
  - units: centimetres in memory, metres in the GLB (load with units_to_cm=100)

Parts that are meant to overlap, like a hinge in the frame, stay separate shells,
so the model is an assembly and not one watertight solid.
"""
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import trimesh

from image_to_3d.appearance import textured_frame_mesh
from image_to_3d.curvature import build_curved_frame, local_depth
from image_to_3d.errors import MeshValidationError
from image_to_3d.hinges import (HingeParameters, build_fallback_bridge, build_hinge,
                                build_nose_pad, estimate_hinge_anchor, estimate_nose_pad_anchor)
from image_to_3d.mesh import CM_TO_M, scale_polygons_to_cm, write_glb
from shapely.geometry import MultiPolygon, Polygon
from image_to_3d.temples import TempleParameters, build_temple
from image_to_3d.validation import meshes_intersect, validate_components
from image_to_3d.wire_parts import (LEFT_PAD_ARM, LEFT_RIM, RIGHT_PAD_ARM, RIGHT_RIM, WIRE_BRIDGE,
                                    WIRE_NAMES)

FRONT_FRAME = "front_frame"
LEFT_TEMPLE = "left_temple"
RIGHT_TEMPLE = "right_temple"
LEFT_HINGE = "left_hinge"
RIGHT_HINGE = "right_hinge"
LEFT_NOSE_PAD = "left_nose_pad"
RIGHT_NOSE_PAD = "right_nose_pad"
BRIDGE = "bridge"
LEFT_LENS = "left_lens"
RIGHT_LENS = "right_lens"
LENS_THICKNESS_CM = 0.12
LENS_GROOVE_CM = 0.05         # how far a lens reaches into its rim, as into a real lens groove

MAX_CURVATURE_FRACTION = 0.25  # of the frame width: beyond this the edge slope passes 45 degrees
MAX_FRAME_THICKNESS_CM = 2.0

FRAME_MATERIAL = dict(baseColorFactor=(30, 30, 34, 255), metallicFactor=0.0, roughnessFactor=0.35)
METAL_MATERIAL = dict(baseColorFactor=(170, 170, 175, 255), metallicFactor=0.9,
                      roughnessFactor=0.3)
# Clear silicone pads: a little milky, smooth, mostly see-through.
PAD_MATERIAL = dict(baseColorFactor=(200, 200, 190, 110), metallicFactor=0.0, roughnessFactor=0.3,
                    alphaMode="BLEND")
MATERIALS = {FRONT_FRAME: FRAME_MATERIAL, LEFT_TEMPLE: FRAME_MATERIAL, RIGHT_TEMPLE: FRAME_MATERIAL,
             BRIDGE: FRAME_MATERIAL, LEFT_HINGE: METAL_MATERIAL, RIGHT_HINGE: METAL_MATERIAL,
             LEFT_NOSE_PAD: PAD_MATERIAL, RIGHT_NOSE_PAD: PAD_MATERIAL}
# Which of FrameAppearance.materials() each component takes.
MATERIAL_ROLES = {FRONT_FRAME: "front", LEFT_TEMPLE: "temple", RIGHT_TEMPLE: "temple",
                  BRIDGE: "frame", LEFT_HINGE: "hinge", RIGHT_HINGE: "hinge",
                  LEFT_NOSE_PAD: "pad", RIGHT_NOSE_PAD: "pad"}
WIRE_ROUGHNESS = 0.3  # polished metal: sharp enough reflections to read as metal, not as white paint


@dataclass(frozen=True)
class GlassesParameters:
    """Everything the photo can't tell us, in centimetres."""
    frame_width: float = 14.0      # outer edge to outer edge, as in GlassesDimensions
    frame_thickness: float = 0.4   # front to rear along Z
    frame_curvature: float = 0.5   # how far the outer edges sit behind the centre
    # Depth follows the frame's local width (a thin wire rim is shallow, a broad
    # brow is frame_thickness deep); 0 gives every part frame_thickness.
    depth_per_width: float = 1.5
    min_frame_thickness: float = 0.15
    left_temple: TempleParameters = TempleParameters()
    right_temple: TempleParameters = TempleParameters()
    hinge: HingeParameters = HingeParameters()
    nose_pads: bool = False        # most acetate frames have none, so they are opt-in
    # Thin metal rims, bridge and pads rebuilt as swept wire (wire_parts.py) when
    # the photo shows them; False keeps them as traced and extruded.
    wire_parts: bool = True
    # Where the temples rest on the ears, relative to the lens centres. Hinges sit
    # high on most fronts (brow ends, top corners) while the ear's root is a little
    # below the eyes, so real arms slope down to it; level arms point above the ears
    # and stick up past the head. On MediaPipe's canonical face, which try-on fits
    # to, the lens centres sit at the nose bridge (landmark 168, y 3.27) less 0.6 cm,
    # and the face outline at the upper ear root (landmark 127) is at y 2.36: 0.3 cm
    # lower. None keeps level arms.
    ear_rest_above_lens: float | None = -0.3

    def validate(self):
        values = (self.frame_width, self.frame_thickness, self.frame_curvature)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("frame width, thickness and curvature must be finite numbers")
        if self.frame_width <= 0:
            raise ValueError("frame width must be positive")
        if not 0 < self.frame_thickness <= MAX_FRAME_THICKNESS_CM:
            raise ValueError(f"frame thickness must be in (0, {MAX_FRAME_THICKNESS_CM}] cm")
        if not (math.isfinite(self.depth_per_width) and self.depth_per_width >= 0
                and math.isfinite(self.min_frame_thickness) and self.min_frame_thickness > 0):
            raise ValueError("depth per width must be >= 0 and the minimum thickness positive")
        if not 0 <= self.frame_curvature <= MAX_CURVATURE_FRACTION * self.frame_width:
            raise ValueError("frame curvature must be between 0 and a quarter of the frame width")
        if self.ear_rest_above_lens is not None and not math.isfinite(self.ear_rest_above_lens):
            raise ValueError("the ear rest height must be a finite number")
        self.left_temple.validate()
        self.right_temple.validate()
        self.hinge.validate()


MAX_REST_DROP_CM = 2.0


def _resting(temple, pivot, polygons_cm, params):
    """The temple sloping from its hinge down to the ear rest height (see GlassesParameters)."""
    if params.ear_rest_above_lens is None or temple.rest_drop:
        return temple
    openings = sorted((ring for polygon in polygons_cm for ring in polygon.interiors),
                      key=lambda ring: -Polygon(ring).area)[:2]
    if len(openings) < 2:
        return temple
    lens_y = float(np.mean([Polygon(ring).centroid.y for ring in openings]))
    drop = float(pivot[1]) - (lens_y + params.ear_rest_above_lens)
    return replace(temple, rest_drop=min(max(drop, 0.0), MAX_REST_DROP_CM, temple.length / 2))


@dataclass(frozen=True)
class GlassesModel:
    components: dict         # {name: mesh in centimetres}, in a fixed order
    report: object           # ValidationReport
    openings: int            # enclosed gaps preserved from the silhouette
    nose_support: str        # what the nose rests on
    left_pivot: np.ndarray
    right_pivot: np.ndarray
    lens_tint: object = None # LensTint when the photo shows tinted lenses (model has lens parts)
    wire: object = None      # WireParts when thin metal parts were rebuilt as wire


def _contacts(components):
    """Pairs that are meant to overlap, among the components present."""
    pairs = [(FRONT_FRAME, LEFT_HINGE), (FRONT_FRAME, RIGHT_HINGE),
             (LEFT_HINGE, LEFT_TEMPLE), (RIGHT_HINGE, RIGHT_TEMPLE),
             (FRONT_FRAME, LEFT_NOSE_PAD), (FRONT_FRAME, RIGHT_NOSE_PAD), (FRONT_FRAME, BRIDGE),
             (FRONT_FRAME, LEFT_LENS), (FRONT_FRAME, RIGHT_LENS)]
    if LEFT_PAD_ARM in components:  # wire pads hang from their arms (wire_parts), not the front
        pairs = [pair for pair in pairs if pair not in ((FRONT_FRAME, LEFT_NOSE_PAD), (FRONT_FRAME, RIGHT_NOSE_PAD))]
    return [pair for pair in pairs if pair[0] in components and pair[1] in components]


def _nose_support(components, has_bridge):
    bridge = "generated bridge" if has_bridge else "bridge from the photo"
    return f"{bridge} and nose pads" if LEFT_NOSE_PAD in components else bridge


def _lens_outlines(polygons_cm, count=2):
    """The largest lens openings, grown into their rims, left to right.

    A lens that stopped short of the rim left a hairline gap all round it, which
    the backdrop (or skin, in try-on) showed through. Reaching into the rim hides
    the edge inside the frame, as a real lens sits in its groove.
    """
    openings = sorted((Polygon(ring) for polygon in polygons_cm for ring in polygon.interiors),
                      key=lambda opening: -opening.area)[:count]
    insets = [opening.buffer(LENS_GROOVE_CM, join_style="mitre") for opening in openings]
    insets = [max(inset.geoms, key=lambda part: part.area) if isinstance(inset, MultiPolygon) else inset
              for inset in insets if not inset.is_empty]
    return sorted(insets, key=lambda inset: inset.centroid.x)


def build_lenses(polygons_cm, params):
    """{name: mesh} for two lens sheets following the frame's wrap, inside its shallowest rim."""
    outlines = _lens_outlines(polygons_cm)
    if len(outlines) != 2:
        return {}
    thickness = min(LENS_THICKNESS_CM, params.frame_thickness / 2)
    # Thin rims are only min_frame_thickness deep (local_depth); the lens sits within them.
    rim = params.frame_thickness if params.depth_per_width == 0 else \
        min(params.frame_thickness, max(params.min_frame_thickness, thickness))
    lenses = {}
    for name, outline in zip((LEFT_LENS, RIGHT_LENS), outlines):
        mesh = build_curved_frame([outline], thickness, params.frame_curvature, params.frame_width)
        mesh.apply_translation((0, 0, -(rim - thickness) / 2))
        lenses[name] = mesh
    return lenses


def _wire_contacts(components, wire):
    """Required wire contacts, plus metal parts that happen to touch the front, a lens or each other.

    A rim's end in the bridge's, or a pad arm against a lens edge, is how the real
    parts are soldered or seated; a wire through a temple or hinge is still an error.
    """
    contacts = [pair for pair in wire.contacts if pair[0] in components and pair[1] in components]
    declared = {frozenset(pair) for pair in contacts}
    neighbours = [FRONT_FRAME, LEFT_LENS, RIGHT_LENS, *WIRE_NAMES]
    for name in WIRE_NAMES:
        for other in neighbours:
            if name == other or name not in components or other not in components:
                continue
            if frozenset((name, other)) not in declared and meshes_intersect(components[name], components[other]):
                contacts.append((name, other))
                declared.add(frozenset((name, other)))
    return contacts


def assemble_glasses(polygons, params=GlassesParameters(), lens_tint=None, wire=None):
    """Build every component from traced outline polygons; raises if the result is invalid.

    lens_tint -- a LensTint to add tinted lens sheets in the two largest
                 openings (sunglasses); None leaves the openings empty
    wire      -- WireParts (wire_parts.build_wire_parts): the front is built from
                 its acetate outline and its rims, bridge and pads are added
    """
    params.validate()
    polygons_cm = scale_polygons_to_cm(polygons, params.frame_width)
    shape = (params.frame_width, params.frame_thickness, params.frame_curvature)

    depth_at = None
    if params.depth_per_width > 0:
        depth_at = local_depth(polygons_cm, params.depth_per_width,
                               min(params.min_frame_thickness, params.frame_thickness),
                               params.frame_thickness)
    hinges = {}
    for side in (-1, 1):
        anchor = estimate_hinge_anchor(polygons_cm, side, params.hinge)
        # Mounted on the end piece's rear surface, which is shallow on a thin metal frame.
        thickness = params.frame_thickness if depth_at is None else \
            float(depth_at(np.array([anchor]))[0])
        hinges[side] = build_hinge(anchor, side, params.frame_width, thickness,
                                   params.frame_curvature, params.hinge)
    front_cm = polygons_cm if wire is None else wire.acetate_cm
    components = {
        FRONT_FRAME: build_curved_frame(front_cm, params.frame_thickness, params.frame_curvature,
                                        frame_width=None if wire is None else params.frame_width,
                                        depth_at=depth_at),
        LEFT_TEMPLE: build_temple(hinges[-1].pivot, -1, _resting(params.left_temple, hinges[-1].pivot,
                                                                   polygons_cm, params)),
        RIGHT_TEMPLE: build_temple(hinges[1].pivot, 1, _resting(params.right_temple, hinges[1].pivot,
                                                                 polygons_cm, params)),
        LEFT_HINGE: hinges[-1].mesh,
        RIGHT_HINGE: hinges[1].mesh,
    }
    bridge = build_fallback_bridge(polygons_cm, params.frame_thickness, params.frame_curvature)
    if bridge is not None:
        components[BRIDGE] = bridge
    if lens_tint is not None:
        components.update(build_lenses(polygons_cm, params))
    if wire is not None:
        components.update(wire.parts)
    if params.nose_pads and LEFT_NOSE_PAD not in components:
        for name, side in ((LEFT_NOSE_PAD, -1), (RIGHT_NOSE_PAD, 1)):
            components[name] = build_nose_pad(estimate_nose_pad_anchor(polygons_cm, side), side,
                                              *shape)

    contacts = _contacts(components)
    if wire is not None:
        contacts += _wire_contacts(components, wire)
    report = validate_components(
        components, contacts,
        check_self=[name for name in (FRONT_FRAME, LEFT_TEMPLE, RIGHT_TEMPLE, BRIDGE)
                    if name in components])
    if not report.ok:
        raise MeshValidationError("The assembled model is invalid: " + "; ".join(report.problems))
    return GlassesModel(components=components, report=report,
                        openings=sum(len(polygon.interiors) for polygon in polygons_cm),
                        nose_support=_nose_support(components, bridge is not None),
                        left_pivot=hinges[-1].pivot, right_pivot=hinges[1].pivot,
                        lens_tint=lens_tint if LEFT_LENS in components else None,
                        wire=wire)


def _lens_material(name, tint):
    """A tinted lens: black, smooth and see-through, its colour carried as an unlit cast.

    Lens colour in a photo is transmitted light, not a lit surface. Rendered as
    a lit grey layer it turns pale under studio or AR lighting. So the base
    colour is black (no diffuse light), the opacity is the share of light the
    lens blocks, and the emissive cast restores any hue (none for grey lenses).
    Only the surface reflection (a smooth dielectric) still responds to light.
    """
    return trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=(0, 0, 0, round(255 * tint.opacity)), emissiveFactor=tint.cast,
        metallicFactor=0.0, roughnessFactor=0.08, alphaMode="BLEND", doubleSided=False)


PHOTO_SPECULAR_FACTOR = 0.25  # share of the usual 4% dielectric reflection on the photo-textured front


def wire_material(name, color, roughness=WIRE_ROUGHNESS):
    """Polished metal in the photographed hue (wire_parts.wire_color): one plain base colour.

    Its shine is the renderer's environment reflected, as on real metal, not
    photo pixels: fully metallic, with roughness low enough that the reflections
    keep their contrast (at higher roughness they blur into a flat white).
    """
    from image_to_3d.appearance import linear_factor
    return trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=(*linear_factor(color), 255),
                                               metallicFactor=1.0, roughnessFactor=roughness)


def _export_mesh(name, mesh, appearance, lens_tint=None, wire=None):
    """A copy in metres, carrying its material, and the texture for the front frame."""
    if name in WIRE_NAMES:
        metres = mesh.copy()
        roughness = WIRE_ROUGHNESS if appearance is None else appearance.settings.metal_roughness
        metres.visual = trimesh.visual.TextureVisuals(material=wire_material(name, wire.color, roughness))
    elif name in (LEFT_LENS, RIGHT_LENS):
        metres = mesh.copy()
        metres.visual = trimesh.visual.TextureVisuals(material=_lens_material(name, lens_tint))
    elif appearance is not None and name == FRONT_FRAME:
        metres = textured_frame_mesh(mesh, appearance)
        metres.visual.material.name = name
    else:
        metres = mesh.copy()
        values = MATERIALS[name] if appearance is None else appearance.materials()[MATERIAL_ROLES[name]]
        material = trimesh.visual.material.PBRMaterial(name=name, **values)
        metres.visual = trimesh.visual.TextureVisuals(material=material)
    metres.apply_scale(CM_TO_M)
    return metres


def export_model_glb(model, path, appearance=None):
    """Write one GLB with a named node per component; returns the path written.

    With a FrameAppearance, the front frame carries the embedded photo texture and
    the other parts take colours estimated from it. Without one, every part gets
    the fixed materials above.
    """
    scene = trimesh.Scene()
    for name, mesh in model.components.items():
        scene.add_geometry(_export_mesh(name, mesh, appearance, model.lens_tint, model.wire), node_name=name,
                           geom_name=name)
    extensions = None
    if appearance is not None and FRONT_FRAME in model.components:
        # The photo on the front already shows the studio's reflections; a full
        # dielectric reflection on top would grey out black acetate (metal parts,
        # being metallic, are unaffected by this extension).
        extensions = {FRONT_FRAME: {"KHR_materials_specular": {
            "specularFactor": PHOTO_SPECULAR_FACTOR}}}
    return write_glb(scene, Path(path), extensions)
