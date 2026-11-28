"""Visible quality in the browser: lens outlines, thin metal rims, lens seating, temples.

Each test pins a defect that was visible in three.js renders of real product
photos: a lens corner cut off by a straight chord (angled sunglasses), rims that
swelled where a temple crossed them, noisy photo pixels on 1 mm silver wire, a
hairline gap round tinted lenses, and level temples that rose above the ears in
try-on.
"""
import unittest

import cv2
import numpy as np
from shapely.geometry import Polygon

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.appearance import LensTint, _metal_regions, _plain_metal
from image_to_3d.assembly import (FRONT_FRAME, LEFT_LENS, LEFT_TEMPLE, GlassesParameters, _lens_outlines,
                                  assemble_glasses)
from image_to_3d.lens_shape import fit_lens_openings
from image_to_3d.mesh import mask_to_polygons, scale_polygons_to_cm
from image_to_3d.metal_rims import regularize_metal_rims
from image_to_3d.temples import TempleParameters, temple_centerline
from image_to_3d.validation import meshes_intersect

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


if __name__ == "__main__":
    unittest.main()
