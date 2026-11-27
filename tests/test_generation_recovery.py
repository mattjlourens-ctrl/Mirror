"""Reliability of the image-to-3D generator on imperfect product photos.

Fixtures come from tests/regression_images.py: one real photograph put through
controlled changes, plus drawn frames. They pin down the failure modes found so
far; they don't prove coverage of real-world photography in general.
"""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from backend.images import assess_front_view, validate_image
from backend.jobs import MESSAGES, failure_for
from glb_model import ModelLoadError
from image_to_3d.analysis import analyze_silhouette
from image_to_3d.appearance import frame_uvs
from image_to_3d.assembly import FRONT_FRAME, LEFT_LENS, RIGHT_LENS
from image_to_3d.errors import (BackgroundSegmentationError, ImageToMeshError,
                                InsufficientFrameEvidenceError, LensOpeningsUnresolvedError,
                                MeshBuildError, MeshValidationError, SegmentationError,
                                TextureGenerationError)
from image_to_3d.pipeline import convert_image_to_glasses
from image_to_3d.pose import FOCAL_PRIOR
from image_to_3d.recovery import EXACT, RECTIFIED
from image_to_3d.segmentation import (BackgroundEvidence, carve_tinted_lenses, find_dark_lenses,
                                      segment_glasses)
from tests.regression_images import FIXTURES, write_fixtures

EXPECTED_REJECTIONS = {
    "unrelated_shapes": "no_glasses_found",
    "unrelated_scene": "background_not_separable",
    "blank": "no_glasses_found",
    "single_ring": "lens_openings_unresolved",
    "drawn_sunglasses_matching": "lens_openings_unresolved",
}
YAWED = {"real_yaw_20": 20, "real_yaw_35": 35, "real_three_quarter": 30, "real_yaw_shadow": 22,
         "real_roll_yaw": 18, "real_yaw_gradient": 25, "real_tinted_yaw": 25}
TINTED = ("real_tinted_tight", "real_tinted_gray", "real_tinted_near_black", "real_tinted_glare", "real_tinted_yaw",
          "real_tinted_light", "real_tinted_brown", "drawn_sunglasses")
# Real sunglasses product photos, kept out of git (see .gitignore); tests skip without them.
PRIVATE = Path(__file__).resolve().parent / "fixtures" / "private"


class _Generated(unittest.TestCase):
    """Every fixture converted once, with and without recovery."""

    results = {}
    original = {}

    @classmethod
    def setUpClass(cls):
        if _Generated.results:
            return
        # Stored on the base class: every subclass shares one conversion run.
        _Generated._directory = tempfile.TemporaryDirectory()
        root = Path(_Generated._directory.name)
        _Generated.paths = write_fixtures(root / "images")
        for fixture in FIXTURES:
            for recover, store in ((True, _Generated.results), (False, _Generated.original)):
                try:
                    store[fixture.name] = convert_image_to_glasses(
                        _Generated.paths[fixture.name], root / f"{fixture.name}_{recover}.glb", recover=recover)
                except ImageToMeshError as error:
                    store[fixture.name] = error


class RegressionSuiteTests(_Generated):
    def test_every_pair_fixture_gives_a_valid_pair(self):
        for fixture in FIXTURES:
            if fixture.expect == "reject":
                continue
            with self.subTest(fixture=fixture.name):
                result = self.results[fixture.name]
                self.assertNotIsInstance(result, ImageToMeshError, msg=str(result))
                analysis = analyze_silhouette(result.mask)
                self.assertTrue(analysis.ok, analysis.summary())
                self.assertEqual(result.model.report.problems, [])
                self.assertGreaterEqual(analysis.pair.area_ratio, 0.85)
                self.assertTrue(result.output_path.exists())

    def test_unusable_images_fail_with_a_specific_reason(self):
        for name, code in EXPECTED_REJECTIONS.items():
            with self.subTest(fixture=name):
                error = self.results[name]
                self.assertIsInstance(error, ImageToMeshError)
                self.assertEqual(error.code, code)
                self.assertIsNotNone(error.report)
                self.assertTrue(error.report.failure_stage)

    def test_recovery_never_does_worse_than_the_original_on_pairs(self):
        for fixture in FIXTURES:
            if fixture.expect != "pair":
                continue
            before = self.original[fixture.name]
            if isinstance(before, ImageToMeshError) or not analyze_silhouette(before.mask).ok:
                continue
            with self.subTest(fixture=fixture.name):
                after = analyze_silhouette(self.results[fixture.name].mask)
                self.assertGreaterEqual(after.symmetry, analyze_silhouette(before.mask).symmetry - 0.01)

    def test_shadows_are_not_traced_as_part_of_the_frame(self):
        for name in ("real_soft_shadow", "real_dark_shadow", "real_yaw_shadow"):
            with self.subTest(fixture=name):
                analysis = analyze_silhouette(self.results[name].mask)
                self.assertEqual(analysis.openings, 2)
                self.assertAlmostEqual(analysis.aspect, 3.14, delta=0.15)


class FrontalUnchangedTests(_Generated):
    def test_clean_frontal_photos_take_the_original_path(self):
        for name in ("real_frontal", "real_jpeg", "real_transparent_bg", "drawn_frontal_black",
                     "drawn_thin_metal"):
            with self.subTest(fixture=name):
                after, before = self.results[name], self.original[name]
                self.assertEqual(after.report.strategy, "standard")
                self.assertFalse(after.report.pose["rectified"])
                self.assertEqual(after.report.texture_alignment, EXACT)
                np.testing.assert_array_equal(after.mask, before.mask)
                for part, mesh in after.model.components.items():
                    np.testing.assert_allclose(mesh.vertices, before.model.components[part].vertices)
                np.testing.assert_array_equal(after.appearance.texture, before.appearance.texture)

    def test_generation_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            again = convert_image_to_glasses(self.paths["real_yaw_shadow"], Path(directory) / "x.glb")
        first = self.results["real_yaw_shadow"]
        self.assertEqual(again.report.strategy, first.report.strategy)
        np.testing.assert_array_equal(again.mask, first.mask)


class PoseTests(_Generated):
    def test_angled_views_are_rectified_to_symmetric_lenses(self):
        frontal = analyze_silhouette(self.results["real_frontal"].mask)
        for name, yaw in YAWED.items():
            with self.subTest(fixture=name):
                result = self.results[name]
                self.assertTrue(result.report.pose["rectified"], result.report.pose)
                self.assertEqual(result.report.texture_alignment, RECTIFIED)
                analysis = analyze_silhouette(result.mask)
                self.assertGreater(analysis.symmetry, 0.95)
                # Proportions come back close to the true front view's.
                self.assertAlmostEqual(analysis.aspect, frontal.aspect, delta=0.2 * frontal.aspect)
                # The fixtures' focal length is close to the prior, so yaw is close too.
                self.assertAlmostEqual(abs(result.report.pose["yaw_deg"]), yaw, delta=7)
                low, high = result.report.pose["yaw_range_deg"]
                self.assertLessEqual(low, abs(result.report.pose["yaw_deg"]))
                self.assertLess(low, high)

    def test_the_original_path_keeps_angled_views_lopsided(self):
        # What recovery fixes: the near lens comes out much larger.
        self.assertLess(analyze_silhouette(self.original["real_yaw_35"].mask).pair.area_ratio, 0.7)

    def test_pose_report_states_the_width_assumption(self):
        note = self.results["real_yaw_20"].report.pose["note"]
        self.assertIn("ambiguous", note)
        self.assertIn(str(FOCAL_PRIOR), note)

    def test_a_temple_and_a_tag_at_one_end_are_trimmed(self):
        for name in ("real_three_quarter", "real_occluded"):
            with self.subTest(fixture=name):
                self.assertLess(analyze_silhouette(self.results[name].mask).end_asymmetry, 0.02)


class TextureAlignmentTests(_Generated):
    def front_pixels(self, result, rounded=True):
        mesh = result.model.components[FRONT_FRAME]
        facing = mesh.face_normals[:, 2] > 0.5
        corners = mesh.vertices[mesh.faces[facing]].reshape(-1, 3)[:, :2]
        exact = result.appearance.mapping.cm_to_image(corners)
        return np.round(exact).astype(int) if rounded else exact

    def test_front_surface_samples_frame_pixels_of_its_own_photo(self):
        for fixture in FIXTURES:
            result = self.results[fixture.name]
            if isinstance(result, ImageToMeshError):
                continue
            with self.subTest(fixture=fixture.name):
                self.assertEqual(result.image.shape[:2], result.mask.shape)
                exact = self.front_pixels(result, rounded=False)
                height, width = result.mask.shape
                # Outlines run along pixel edges: at most half a pixel outside the photo.
                self.assertTrue(((exact >= -0.5) & (exact <= (width - 0.5, height - 0.5))).all())
                pixels = np.clip(np.round(exact).astype(int), 0, (width - 1, height - 1))
                near = cv2.dilate(result.mask, np.ones((5, 5), np.uint8)) > 0
                self.assertGreater(near[pixels[:, 1], pixels[:, 0]].mean(), 0.99)
                uvs = result.model.components[FRONT_FRAME]
                uv = frame_uvs(result.appearance, uvs).reshape(-1, 2)
                self.assertTrue(((uv >= 0) & (uv <= 1)).all(), "UVs stay inside the texture")

    def test_texture_keeps_the_frame_colour_not_the_backdrop(self):
        for fixture in FIXTURES:
            result = self.results[fixture.name]
            if not fixture.real or isinstance(result, ImageToMeshError):
                continue
            with self.subTest(fixture=fixture.name):
                photo_half = result.appearance.texture[:result.appearance.texture.shape[0] // 2]
                # The real frame is black acetate; backdrops are light.
                self.assertLess(np.median(photo_half), 80)
                self.assertLess(max(result.appearance.frame_color), 80)


class SegmentationRepairTests(unittest.TestCase):
    def fixture(self, name):
        return next(fixture for fixture in FIXTURES if fixture.name == name).image()

    def test_backdrop_model_rejects_a_busy_background(self):
        with self.assertRaises(BackgroundSegmentationError):
            BackgroundEvidence(self.fixture("unrelated_scene"))

    def test_backdrop_model_handles_a_gradient(self):
        mask = BackgroundEvidence(self.fixture("real_gradient")).mask(0.5)
        self.assertEqual(analyze_silhouette(mask).openings, 2)

    def test_backdrop_model_keeps_a_thin_wire_rim_closed(self):
        mask = BackgroundEvidence(self.fixture("drawn_thin_metal_gray_shadow")).mask(0.5)
        self.assertTrue(analyze_silhouette(mask).ok)

    def test_original_method_still_refuses_grey_backdrops(self):
        with self.assertRaises(SegmentationError):
            segment_glasses(self.fixture("real_light_gray"))

    def test_tinted_lenses_are_carved_only_with_colour_evidence(self):
        tinted = self.fixture("drawn_sunglasses")
        carved = carve_tinted_lenses(tinted, segment_glasses(tinted))
        self.assertEqual(analyze_silhouette(carved).openings, 2)
        matching = self.fixture("drawn_sunglasses_matching")
        self.assertIsNone(carve_tinted_lenses(matching, segment_glasses(matching)))


class DarkLensTests(_Generated):
    def fixture(self, name):
        return next(fixture for fixture in FIXTURES if fixture.name == name).image()

    def test_tinted_lenses_become_openings_with_lens_parts(self):
        for name in TINTED:
            with self.subTest(fixture=name):
                result = self.results[name]
                self.assertEqual(analyze_silhouette(result.mask).openings, 2)
                self.assertIn(LEFT_LENS, result.model.components)
                self.assertIn(RIGHT_LENS, result.model.components)
                tint = result.model.lens_tint
                self.assertIsNotNone(tint)
                self.assertLess(min(tint.transmission), 0.6)

    def test_lens_darkness_follows_the_photo(self):
        tint = lambda name: self.results[name].model.lens_tint
        # The light through a lens multiplies what's behind it; darker lenses block more.
        self.assertGreater(tint("real_tinted_near_black").opacity, tint("real_tinted_gray").opacity)
        self.assertGreater(tint("real_tinted_gray").opacity, tint("real_tinted_light").opacity)
        self.assertGreater(tint("real_tinted_gray").opacity, 0.85)
        # About the multiplier used to draw the fixture (0.3 of the backdrop, in sRGB).
        self.assertAlmostEqual(tint("real_tinted_gray").transmission[0], 0.3 ** 2.2, delta=0.04)

    def test_a_grey_lens_has_no_colour_cast_and_a_brown_one_keeps_its_hue(self):
        grey = self.results["real_tinted_gray"].model.lens_tint
        self.assertLess(max(grey.cast), 0.02)
        brown = self.results["real_tinted_brown"].model.lens_tint
        red, green, blue = brown.cast
        self.assertGreater(red, green)
        self.assertGreater(green, blue)
        self.assertAlmostEqual(blue, 0.0, delta=0.01)

    def test_clear_lenses_get_no_lens_parts(self):
        for name in ("real_frontal", "real_lens_glare", "real_light_gray", "drawn_thin_metal"):
            with self.subTest(fixture=name):
                self.assertNotIn(LEFT_LENS, self.results[name].model.components)
                self.assertIsNone(self.results[name].model.lens_tint)

    def test_temples_behind_tinted_lenses_stay_in_the_opening(self):
        # Measured on glasses.jpg: at y = 350 the arm behind the left lens spans x = 130..154.
        self.assertEqual(self.results["real_tinted_gray"].mask[350, 142], 0)

    def test_lens_detection_needs_visible_edges(self):
        tinted = self.fixture("real_tinted_gray")
        accepted = [c for c in find_dark_lenses(tinted, segment_glasses(tinted)) if c.mask is not None]
        self.assertTrue(accepted)
        for candidate in accepted:
            for lens in candidate.evidence["lenses"]:
                self.assertTrue(lens["enclosed"])
                self.assertGreaterEqual(lens["edge_support"], 0.6)
        matching = self.fixture("drawn_sunglasses_matching")
        self.assertFalse([c for c in find_dark_lenses(matching, segment_glasses(matching))
                          if c.mask is not None])

    def test_lens_material_absorbs_instead_of_painting_a_lit_layer(self):
        import json
        import struct
        for name in ("real_tinted_gray", "real_tinted_brown"):
            result = self.results[name]
            data = result.output_path.read_bytes()
            length = struct.unpack("<I", data[12:16])[0]
            materials = {m["name"]: m for m in json.loads(data[20:20 + length])["materials"]}
            tint = result.model.lens_tint
            for part in (LEFT_LENS, RIGHT_LENS):
                with self.subTest(fixture=name, part=part):
                    material = materials[part]
                    pbr = material["pbrMetallicRoughness"]
                    self.assertEqual(material["alphaMode"], "BLEND")
                    # No diffuse colour for scene lights to brighten; darkness is the alpha.
                    self.assertEqual(pbr["baseColorFactor"][:3], [0.0, 0.0, 0.0])
                    self.assertAlmostEqual(pbr["baseColorFactor"][3], tint.opacity, delta=1 / 255)
                    self.assertEqual(pbr["metallicFactor"], 0.0)
                    np.testing.assert_allclose(material.get("emissiveFactor", [0, 0, 0]), tint.cast, atol=1e-3)


@unittest.skipUnless((PRIVATE / "sunglasses_three_quarter.jpg").exists(),
                     "real sunglasses photos not present in tests/fixtures/private")
class RealSunglassesTests(unittest.TestCase):
    """The product photos that failed on the website with lens_openings_unresolved."""

    def convert(self, name):
        with tempfile.TemporaryDirectory() as directory:
            result = convert_image_to_glasses(PRIVATE / name, Path(directory) / "x.glb")
            size = result.output_path.stat().st_size
        return result, size

    def test_three_quarter_view_reconstructs_both_lenses_and_frame(self):
        result, size = self.convert("sunglasses_three_quarter.jpg")
        analysis = analyze_silhouette(result.mask)
        self.assertTrue(analysis.clean, analysis.summary())
        self.assertEqual(analysis.openings, 2)
        self.assertGreater(analysis.symmetry, 0.9)
        self.assertTrue(result.report.pose["rectified"])
        self.assertGreater(abs(result.report.pose["shear"]), 0.05)  # shot from above, not rolled
        self.assertIn(LEFT_LENS, result.model.components)
        self.assertEqual(result.model.report.problems, [])
        # The temples are not traced into the front: nothing far above the frame.
        self.assertLess(analysis.aspect, 3.6)
        self.assertGreater(analysis.aspect, 2.6)
        self.assertGreater(size, 0)

    def test_front_view_reconstructs(self):
        result, _ = self.convert("sunglasses_front.jpg")
        analysis = analyze_silhouette(result.mask)
        self.assertTrue(analysis.clean, analysis.summary())
        self.assertGreater(analysis.symmetry, 0.95)
        self.assertIsNotNone(result.model.lens_tint)


class TightCropTests(unittest.TestCase):
    def test_a_frame_touching_every_edge_in_short_runs_is_not_a_leak(self):
        mask = np.zeros((300, 900), np.uint8)
        cv2.rectangle(mask, (20, 20), (879, 280), 255, -1)
        cv2.rectangle(mask, (60, 60), (420, 240), 0, -1)
        cv2.rectangle(mask, (480, 60), (840, 240), 0, -1)
        mask[100:160, :20] = 255     # end pieces cut by the crop
        mask[100:160, 880:] = 255
        mask[:20, 300:420] = 255     # the top of the brow
        mask[280:, 600:700] = 255
        codes = [problem.code for problem in analyze_silhouette(mask).problems]
        self.assertNotIn("background_leak", codes)
        self.assertIn("touches_edge", codes)

    def test_background_spreading_along_the_edges_is_a_leak(self):
        mask = np.zeros((300, 900), np.uint8)
        cv2.rectangle(mask, (0, 0), (899, 299), 255, 40)
        cv2.rectangle(mask, (60, 60), (420, 240), 0, -1)
        codes = [problem.code for problem in analyze_silhouette(mask).problems]
        self.assertIn("background_leak", codes)


class PhotographedTempleTests(_Generated):
    def test_temples_crossing_a_lens_are_separated_from_the_front(self):
        result = self.results["real_arms_crossing"]
        self.assertIn("temples_separated", result.report.strategy)
        analysis = analyze_silhouette(result.mask)
        self.assertEqual(analysis.pair is not None, True)
        self.assertGreater(analysis.symmetry, 0.9)
        self.assertGreater(analysis.aspect, 2.5)  # the arms no longer stretch it downwards
        evidence = next(a["arm_evidence"] for a in result.report.attempts if "arm_evidence" in a
                        and a["arm_evidence"]["merged_lenses"])
        merged = evidence["merged_lenses"][0]
        self.assertLess(merged["turn_deg"], 20)
        self.assertLess(merged["other_material"], 0.05)

    def test_a_band_that_is_not_an_arm_does_not_merge_openings(self):
        from image_to_3d.arms import separate_temples
        # Two lens-sized holes in one frame, joined by an ordinary bridge: nothing to separate.
        mask = np.zeros((400, 900), np.uint8)
        cv2.rectangle(mask, (50, 80), (850, 330), 255, -1)
        cv2.rectangle(mask, (90, 110), (420, 300), 0, -1)
        cv2.rectangle(mask, (480, 110), (810, 300), 0, -1)
        self.assertIsNone(separate_temples(mask))


@unittest.skipUnless((PRIVATE / "thin_metal_three_quarter.jpg").exists(),
                     "real thin-metal photo not present in tests/fixtures/private")
class RealThinMetalTests(unittest.TestCase):
    """61-0EpsPCGL._AC_SX679_.jpg: failed on the website with lens_openings_unresolved."""

    def test_three_quarter_browline_frame_reconstructs(self):
        with tempfile.TemporaryDirectory() as directory:
            result = convert_image_to_glasses(PRIVATE / "thin_metal_three_quarter.jpg", Path(directory) / "x.glb")
        self.assertIn("temples_separated", result.report.strategy)
        analysis = analyze_silhouette(result.mask)
        self.assertTrue(analysis.ok, analysis.summary())
        self.assertGreater(analysis.symmetry, 0.75)
        self.assertGreater(analysis.aspect, 2.2)
        self.assertEqual(result.model.report.problems, [])
        self.assertIsNone(result.model.lens_tint)  # clear lenses stay open


class ErrorCategoryTests(unittest.TestCase):
    def test_categories_keep_their_base_classes(self):
        for kind, base in ((BackgroundSegmentationError, SegmentationError),
                           (InsufficientFrameEvidenceError, SegmentationError),
                           (LensOpeningsUnresolvedError, SegmentationError),
                           (MeshValidationError, MeshBuildError),
                           (TextureGenerationError, ImageToMeshError)):
            self.assertTrue(issubclass(kind, base))

    def test_every_code_has_a_short_message_without_internals(self):
        for kind in (BackgroundSegmentationError, InsufficientFrameEvidenceError,
                     LensOpeningsUnresolvedError, MeshBuildError, MeshValidationError,
                     TextureGenerationError, SegmentationError):
            code, message = failure_for(kind("internal detail /tmp/x"))
            self.assertEqual(code, kind.code)
            self.assertNotIn("internal", message)
            self.assertLess(len(message), 160)
        self.assertEqual(failure_for(ModelLoadError("x"))[0], "model_validation_failed")
        self.assertEqual(set(MESSAGES), {kind.code for kind in (
            BackgroundSegmentationError, InsufficientFrameEvidenceError, LensOpeningsUnresolvedError,
            MeshBuildError, MeshValidationError, TextureGenerationError)} | {"unreadable_image",
                                                                             "unsupported_image"})


class FrontViewCheckTests(unittest.TestCase):
    def assess(self, name):
        fixture = next(fixture for fixture in FIXTURES if fixture.name == name)
        source = validate_image(fixture.encoded(), 10 * 1024 * 1024, 40_000_000)
        return assess_front_view(source)

    def test_grey_backdrops_and_moderate_angles_are_usable(self):
        for name in ("real_light_gray", "real_gradient", "real_soft_shadow", "real_yaw_20"):
            with self.subTest(fixture=name):
                self.assertTrue(self.assess(name).suitable)

    def test_unusable_images_are_not(self):
        for name in ("unrelated_scene", "single_ring", "unrelated_shapes"):
            with self.subTest(fixture=name):
                self.assertFalse(self.assess(name).suitable)


if __name__ == "__main__":
    unittest.main()
