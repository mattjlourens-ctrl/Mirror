"""Visible quality in the browser: lens outlines, thin metal rims, lens seating, temples.

Each test pins a defect that was visible in three.js renders of real product
photos: a lens corner cut off by a straight chord (angled sunglasses), rims that
swelled where a temple crossed them, noisy photo pixels on 1 mm silver wire, a
hairline gap round tinted lenses, and level temples that rose above the ears in
try-on.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.appearance import LensTint, _metal_regions, _plain_metal
from image_to_3d.assembly import (FRONT_FRAME, LEFT_LENS, LEFT_TEMPLE, GlassesParameters, _lens_outlines,
                                  assemble_glasses)
from image_to_3d.lens_shape import fit_lens_openings
from image_to_3d.mesh import mask_to_polygons, scale_polygons_to_cm
from image_to_3d.metal_rims import regularize_metal_rims
from image_to_3d.temples import TempleParameters, temple_centerline
from image_to_3d.curvature import wrap_offset
from image_to_3d.validation import meshes_intersect
from image_to_3d.wire_parts import (LEFT_NOSE_PAD, LEFT_PAD_ARM, LEFT_RIM, RIGHT_NOSE_PAD, RIGHT_RIM,
                                    SECTION_POINTS, WIRE_DEPTH_CM, build_wire_parts, wire_color)

CENTERS = ((300, 210), (700, 210))
FRAME_BGR, LENS_BGR = (20, 20, 20), (60, 60, 60)


def _rounded_rect(mask, centre, half=(150, 100), radius=45, value=0):
    (cx, cy), (hx, hy) = centre, half
    cv2.rectangle(mask, (cx - hx + radius, cy - hy), (cx + hx - radius, cy + hy), value, -1)
    cv2.rectangle(mask, (cx - hx, cy - hy + radius), (cx + hx, cy + hy - radius), value, -1)
    for dx in (-1, 1):
        for dy in (-1, 1):
            cv2.circle(mask, (cx + dx * (hx - radius), cy + dy * (hy - radius)), radius, value, -1)


def sunglasses(chord=True):
    """(image, mask, true openings) of a tinted acetate frame; optionally a chord cut into one corner."""
    mask = np.zeros((420, 1000), np.uint8)
    for centre in CENTERS:
        _rounded_rect(mask, centre, (185, 135), 70, 255)
    cv2.rectangle(mask, (470, 160), (530, 200), 255, -1)
    truth = np.zeros_like(mask)
    for centre in CENTERS:
        _rounded_rect(truth, centre, value=255)
    mask[truth > 0] = 0
    image = np.full((420, 1000, 3), 255, np.uint8)
    image[mask > 0] = FRAME_BGR
    image[truth > 0] = LENS_BGR
    if chord:  # frame material wrongly traced across the top-left corner of the left lens
        corner = np.array(((150, 150), (150, 230), (260, 110), (200, 110)), np.int32)
        cv2.fillPoly(mask, [corner], 255)
        mask[truth == 0] = np.where(mask[truth == 0] > 0, 255, 0)
    return image, mask, truth > 0


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


class LensCurveTests(unittest.TestCase):
    def test_a_chord_across_a_lens_corner_is_repaired_from_the_other_lens(self):
        image, mask, truth = sunglasses()
        before = analyze_silhouette(mask)
        fitted = fit_lens_openings(mask, before.pair, image)
        self.assertIsNotNone(fitted)
        left = np.zeros(mask.shape, bool)
        left[:, :500] = True
        recovered = lambda m: _iou((m == 0) & left & truth, truth & left)
        self.assertGreater(recovered(fitted.mask), recovered(mask) + 0.02)
        after = analyze_silhouette(fitted.mask)
        self.assertTrue(after.ok)
        self.assertGreater(after.symmetry, before.symmetry)

    def test_clean_openings_are_left_as_traced(self):
        image, mask, _ = sunglasses(chord=False)
        self.assertIsNone(fit_lens_openings(mask, analyze_silhouette(mask).pair, image))

    def test_real_rim_material_is_kept_when_the_photo_shows_it(self):
        # Clear lenses on a white backdrop: what intrudes into the left opening is
        # dark in the photo, so it is frame (a pad arm, say), whatever the curve says.
        image, mask, truth = sunglasses()
        image[truth] = (255, 255, 255)
        image[(mask > 0) & truth] = FRAME_BGR
        fitted = fit_lens_openings(mask, analyze_silhouette(mask).pair, image)
        if fitted is not None:
            self.assertFalse(((mask > 0) & (fitted.mask == 0)).any())


def wire_frame(swelling=True):
    """(image, mask): two thin silver wire rims under black acetate brows, one rim swollen."""
    image = np.full((420, 1000, 3), 255, np.uint8)
    for cx, cy in CENTERS:
        cv2.ellipse(image, (cx, cy), (165, 120), 0, 0, 360, (80, 80, 84), 6, cv2.LINE_8)
        cv2.ellipse(image, (cx, cy), (165, 120), 0, 0, 360, (215, 215, 220), 2, cv2.LINE_8)
        cv2.ellipse(image, (cx, cy - 6), (172, 124), 0, 195, 345, (38, 38, 40), 26, cv2.LINE_8)
    cv2.ellipse(image, (500, 160), (40, 22), 0, 180, 360, (80, 80, 84), 6, cv2.LINE_8)
    for x0, x1 in ((140, 110), (860, 890)):
        cv2.line(image, (x0, 150), (x1, 140), (38, 38, 40), 22, cv2.LINE_8)
    if swelling:  # the right lower rim traced ~1.4x as wide, as where a temple crossed it
        cv2.ellipse(image, (700, 210), (165, 120), 0, 70, 110, (80, 80, 84), 10, cv2.LINE_8)
        cv2.ellipse(image, (700, 210), (165, 120), 0, 70, 110, (215, 215, 220), 3, cv2.LINE_8)
    mask = np.where(image.min(axis=2) < 245, 255, 0).astype(np.uint8)
    return image, mask


class MetalRimTests(unittest.TestCase):
    def test_a_swelling_on_a_wire_rim_is_capped_without_opening_the_rim(self):
        image, mask = wire_frame()
        capped = regularize_metal_rims(image, mask)
        self.assertIsNotNone(capped)
        _, plain = wire_frame(swelling=False)
        swollen = (mask > 0) & (plain == 0)
        self.assertGreater(swollen.sum(), 200)
        self.assertLess((capped.mask[swollen] > 0).mean(), 0.75)

        def widest(m):  # the widest point of the lower right rim, px
            half = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)[300:, 620:780]
            return 2 * half.max()
        width = capped.evidence["width_px"]
        self.assertGreater(widest(mask), 1.3 * width)
        self.assertLessEqual(widest(capped.mask), 1.25 * width + 1.5)  # skeleton and DT discretisation
        self.assertLess(widest(capped.mask), widest(mask) - 1.5)
        self.assertTrue(analyze_silhouette(capped.mask).ok)
        # Nothing is ever added, and the acetate brows are untouched.
        self.assertFalse(((capped.mask > 0) & (mask == 0)).any())
        brow = (image.max(axis=2) < 50) & (mask > 0)
        self.assertTrue((capped.mask[brow] > 0).all())

    def test_an_acetate_frame_has_no_metal(self):
        image, mask, _ = sunglasses(chord=False)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.assertFalse(_metal_regions(rgb, mask > 0, 800).any())
        self.assertIsNone(regularize_metal_rims(image, mask))

    def test_metal_texture_is_one_plain_colour(self):
        image, mask = wire_frame(swelling=False)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        metal = _metal_regions(rgb, mask > 0, 800)
        self.assertTrue((metal > 0.5).any())
        photo, _ = _plain_metal(rgb, rgb.copy(), rgb.copy(), metal)
        wire = metal > 0.9
        self.assertLess(photo[wire].astype(float).std(axis=0).max(), 1.0)  # was dark edges + bright core


class LensSeatingTests(unittest.TestCase):
    def test_lenses_reach_into_their_rims_so_no_gap_shows(self):
        _, mask, _ = sunglasses(chord=False)
        polygons_cm = scale_polygons_to_cm(mask_to_polygons(mask), 14.0)
        openings = sorted((Polygon(ring) for polygon in polygons_cm for ring in polygon.interiors),
                          key=lambda opening: opening.centroid.x)
        for opening, lens in zip(openings, _lens_outlines(polygons_cm)):
            self.assertTrue(lens.contains(opening.buffer(-0.01)))
            self.assertGreater(lens.area, opening.area)
        tint = LensTint(color=(70, 70, 70), transmission=(0.25, 0.25, 0.25), lightness=29.0)
        model = assemble_glasses(mask_to_polygons(mask), lens_tint=tint)
        self.assertTrue(meshes_intersect(model.components[FRONT_FRAME], model.components[LEFT_LENS]))


class TempleTests(unittest.TestCase):
    def test_rest_drop_slopes_the_arm_down_to_the_ear(self):
        level = temple_centerline(TempleParameters())
        sloped = temple_centerline(TempleParameters(rest_drop=1.2))
        self.assertAlmostEqual(sloped[-1, 1] - level[-1, 1], -1.2, delta=0.05)
        middle = len(sloped) // 2
        self.assertLess(sloped[middle, 1], level[middle, 1] - 0.3)  # slopes all along, not a final hook

    def test_assembled_temples_reach_the_ear_rest_height(self):
        _, mask, truth = sunglasses(chord=False)
        polygons = mask_to_polygons(mask)
        polygons_cm = scale_polygons_to_cm(polygons, 14.0)
        lens_y = np.mean([Polygon(ring).centroid.y for polygon in polygons_cm for ring in polygon.interiors][:2])
        model = assemble_glasses(polygons)
        temple = model.components[LEFT_TEMPLE]
        bend_z = model.left_pivot[2] - 0.8 * (temple.vertices[:, 2].max() - temple.vertices[:, 2].min())
        near_bend = np.abs(temple.vertices[:, 2] - bend_z) < 0.3
        self.assertAlmostEqual(float(temple.vertices[near_bend, 1].mean()), lens_y - 0.3, delta=0.35)
        flat = assemble_glasses(polygons, GlassesParameters(ear_rest_above_lens=None))
        flat_temple = flat.components[LEFT_TEMPLE]
        near = np.abs(flat_temple.vertices[:, 2] - bend_z) < 0.3
        self.assertAlmostEqual(float(flat_temple.vertices[near, 1].mean()), float(flat.left_pivot[1]), delta=0.1)


class WirePartsTests(unittest.TestCase):
    """Thin metal rims, bridge and pads rebuilt as manufactured wire (wire_parts.py)."""

    @classmethod
    def setUpClass(cls):
        from tests.test_visual_fidelity import _convert, browline
        cls.directory = tempfile.TemporaryDirectory()
        cls.result = _convert(browline(), cls.directory.name)
        cls.gltf = _gltf(Path(cls.directory.name) / "x.glb")
        cls.materials = {material["name"]: material for material in cls.gltf["materials"]}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def _openings(self):
        polygons_cm = scale_polygons_to_cm(mask_to_polygons(self.result.mask), GlassesParameters().frame_width)
        return sorted(sorted((Polygon(ring) for polygon in polygons_cm for ring in polygon.interiors),
                             key=lambda opening: -opening.area)[:2], key=lambda opening: opening.centroid.x)

    def test_rims_are_wire_of_one_constant_section(self):
        wire = self.result.model.wire
        self.assertIsNotNone(wire)
        components = self.result.model.components
        for name, opening in zip((LEFT_RIM, RIGHT_RIM), self._openings()):
            rim = components[name]
            self.assertAlmostEqual(np.ptp(rim.vertices[:, 2] - wrap_offset(rim.vertices[:, 0], 14.0, 0.5)),
                                   WIRE_DEPTH_CM, delta=0.01)
            # Across the rim where it runs upright, at the outer side of the lens and at
            # its upper and lower thirds: everywhere one wire width.
            _, y_min, _, y_max = opening.bounds
            count = len(rim.vertices) // SECTION_POINTS
            rings = rim.vertices[:count * SECTION_POINTS].reshape(count, SECTION_POINTS, 3)
            centres = rings.mean(axis=1)
            for y in (y_min + (y_max - y_min) / 3, y_max - (y_max - y_min) / 3):
                outer = np.flatnonzero(centres[:, 0] < opening.centroid.x - 1.0)
                ring = rings[outer[np.argmin(np.abs(centres[outer, 1] - y))], :, :2]
                span = np.linalg.norm(ring[:, None] - ring[None], axis=2).max()  # across the wire
                self.assertAlmostEqual(span, wire.width_cm, delta=0.05 * wire.width_cm)

    def test_rims_follow_the_photographed_lens_shape(self):
        components = self.result.model.components
        for name, opening in zip((LEFT_RIM, RIGHT_RIM), self._openings()):
            front = components[name].vertices
            inner = [opening.exterior.distance(Point(x, y)) for x, y in front[::7, :2]]
            # Every wire point lies within one wire width of the traced opening's edge.
            self.assertLess(max(inner), 1.6 * self.result.model.wire.width_cm + 0.05)

    def test_the_acetate_front_has_no_thin_rims_left(self):
        front = self.result.model.components[FRONT_FRAME]
        for opening in self._openings():
            below = front.vertices[(front.vertices[:, 1] < opening.centroid.y - 0.5)
                                   & (np.abs(front.vertices[:, 0] - opening.centroid.x) < 1.0)]
            self.assertEqual(len(below), 0)  # the lower rims are wire, not extruded mask

    def test_pads_sit_behind_the_rims_towards_the_nose(self):
        components = self.result.model.components
        for pad_name, rim_name, opening in ((LEFT_NOSE_PAD, LEFT_RIM, self._openings()[0]),
                                            (RIGHT_NOSE_PAD, RIGHT_RIM, self._openings()[1])):
            pad, rim = components[pad_name], components[rim_name]
            beside = rim.vertices[np.abs(rim.vertices[:, 0] - pad.centroid[0]) < 0.3]
            self.assertLess(pad.bounds[1][2], beside[:, 2].min())          # behind the rim
            nasal_x = opening.bounds[2] if opening.centroid.x < 0 else opening.bounds[0]
            self.assertLess(abs(pad.centroid[0] - nasal_x), 0.4)            # by the rim's nasal edge
            self.assertLess(abs(pad.centroid[0]), abs(opening.centroid.x))  # towards the nose
            self.assertLess(pad.centroid[1], opening.centroid.y)            # below the lens centre
        self.assertEqual(self.result.model.report.problems, [])

    def test_each_part_has_its_own_material(self):
        for name in (LEFT_RIM, RIGHT_RIM, LEFT_PAD_ARM):
            pbr = self.materials[name]["pbrMetallicRoughness"]
            self.assertEqual(pbr["metallicFactor"], 1.0)
            self.assertLessEqual(pbr["roughnessFactor"], 0.4)
            base = np.array(pbr["baseColorFactor"][:3])
            self.assertTrue((0.45 < base).all() and (base < 0.8).all(), base)  # silver, not white
        pad = self.materials[LEFT_NOSE_PAD]
        self.assertEqual(pad.get("alphaMode"), "BLEND")
        self.assertLess(pad["pbrMetallicRoughness"]["baseColorFactor"][3], 0.6)
        front = self.materials[FRONT_FRAME]["pbrMetallicRoughness"]
        self.assertNotIn("metallicRoughnessTexture", front)  # the front is acetate only

    def test_silver_keeps_the_photographed_hue_at_a_metal_lightness(self):
        white = cv2.cvtColor(np.uint8([[wire_color((250, 250, 250))]]), cv2.COLOR_RGB2LAB)[0, 0]
        self.assertAlmostEqual(white[0] * 100 / 255, 84, delta=1.5)
        warm = wire_color((210, 190, 150))
        self.assertGreater(warm[0], warm[2] + 10)

    def test_frames_without_metal_keep_their_traced_front(self):
        image, mask, _ = sunglasses(chord=False)
        self.assertIsNone(build_wire_parts(image, mask, mask_to_polygons(mask), GlassesParameters()))

    def test_wire_parts_can_be_turned_off(self):
        from tests.test_visual_fidelity import _convert, browline
        with tempfile.TemporaryDirectory() as directory:
            result = _convert(browline(), directory, params=GlassesParameters(wire_parts=False))
        self.assertIsNone(result.model.wire)
        self.assertNotIn(LEFT_RIM, result.model.components)

    def test_generation_is_deterministic(self):
        from tests.test_visual_fidelity import _convert, browline
        with tempfile.TemporaryDirectory() as directory:
            again = _convert(browline(), directory)
        for name, mesh in self.result.model.components.items():
            np.testing.assert_array_equal(mesh.vertices, again.model.components[name].vertices)


def _gltf(path):
    data = Path(path).read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length])


if __name__ == "__main__":
    unittest.main()
