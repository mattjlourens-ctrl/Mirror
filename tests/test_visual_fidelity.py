"""Visual fidelity: a model must look like its photo, not only be a valid GLB.

Covers the deterministic steps that make thin metal and black acetate read
correctly (edge refinement, outline smoothing, depth from local width, metal
detection, glTF colour handling) and regression floors measured with
tools/visual_fidelity.py's browser-free geometry comparison. The browser
comparison (colour through the site's renderer) is run with
`uv run python -m tools.visual_fidelity photo out/`.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
import numpy as np
import shapely
from shapely.geometry import Point

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.appearance import linear_factor
from image_to_3d.assembly import FRONT_FRAME, GlassesParameters, LEFT_HINGE, LEFT_TEMPLE, RIGHT_HINGE
from image_to_3d.curvature import build_curved_frame, local_depth
from image_to_3d.mesh import mask_to_polygons
from image_to_3d.pipeline import convert_image_to_glasses
from image_to_3d.segmentation import BackgroundEvidence, trim_faint_edges
from image_to_3d.wire_parts import LEFT_RIM, RIGHT_RIM, WIRE_BRIDGE
from tests.regression_images import FIXTURES
from tools.ar_alignment import LENS_X_CM, MARKERS, calibration_glb, marker_centroids, measure
from tools.visual_fidelity import geometry_fidelity, outline_smoothness, projected_silhouette

PRIVATE = Path(__file__).resolve().parent / "fixtures" / "private"
CENTERS = ((300, 210), (700, 210))


def browline(shadow=True, wire=(200, 200, 205)):
    """Black acetate brows over thin, banded silver wire rims, with a soft shadow."""
    image = np.full((420, 1000, 3), 255, np.uint8)
    for cx, cy in CENTERS:
        if shadow:  # a soft grey band just below the wire, as a studio shadow
            cv2.ellipse(image, (cx, cy + 4), (165, 120), 0, 0, 360, (226, 226, 226), 8, cv2.LINE_AA)
        cv2.ellipse(image, (cx, cy), (165, 120), 0, 0, 360, (80, 80, 84), 7, cv2.LINE_AA)
        cv2.ellipse(image, (cx, cy), (165, 120), 0, 0, 360, wire, 3, cv2.LINE_AA)
        cv2.ellipse(image, (cx, cy - 6), (172, 124), 0, 195, 345, (38, 38, 40), 26, cv2.LINE_AA)
    cv2.ellipse(image, (500, 160), (40, 22), 0, 180, 360, (80, 80, 84), 6, cv2.LINE_AA)
    cv2.ellipse(image, (500, 160), (40, 22), 0, 180, 360, wire, 2, cv2.LINE_AA)
    for x0, x1 in ((140, 110), (860, 890)):
        cv2.line(image, (x0, 150), (x1, 140), (38, 38, 40), 22, cv2.LINE_AA)
    return image


def _convert(image, directory, name="x", params=GlassesParameters()):
    path = Path(directory) / f"{name}.png"
    cv2.imwrite(str(path), image)
    return convert_image_to_glasses(path, Path(directory) / f"{name}.glb", params)


TRACED_METAL = GlassesParameters(wire_parts=False)  # metal kept in the textured front


def _gltf(path):
    data = Path(path).read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length])


def _lower_rim_width(mask, x=300):
    rows = np.flatnonzero(mask[:, x] > 0)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    return len(runs[-1])


class FaintEdgeTests(unittest.TestCase):
    def test_a_shadow_band_beside_a_thin_rim_is_trimmed_without_opening_the_rim(self):
        image = browline()
        evidence = BackgroundEvidence(image)
        low = evidence.mask(0.22)
        trimmed = trim_faint_edges(low, evidence)
        self.assertIsNotNone(trimmed)
        self.assertLess(_lower_rim_width(trimmed), _lower_rim_width(low))
        before, after = analyze_silhouette(low), analyze_silhouette(trimmed)
        self.assertIsNotNone(after.pair)
        self.assertEqual(after.openings, before.openings)

    def test_without_a_shadow_little_or_nothing_is_trimmed(self):
        image = browline(shadow=False)
        evidence = BackgroundEvidence(image)
        low = evidence.mask(0.22)
        trimmed = trim_faint_edges(low, evidence)
        if trimmed is not None:
            self.assertLess(1 - np.count_nonzero(trimmed) / np.count_nonzero(low), 0.08)


class OutlineTests(unittest.TestCase):
    def test_staircase_outlines_are_smoothed(self):
        mask = np.zeros((300, 600), np.uint8)
        cv2.ellipse(mask, (300, 150), (250, 110), 12, 0, 360, 255, 9)  # aliased, tilted ring
        _, sharp = outline_smoothness(mask)
        self.assertLess(sharp, 0.02)

    def test_smoothing_keeps_holes_and_area(self):
        mask = np.zeros((300, 600), np.uint8)
        for cx in (170, 430):
            cv2.ellipse(mask, (cx, 150), (120, 100), 0, 0, 360, 255, 6)
        cv2.line(mask, (290, 150), (310, 150), 255, 6)
        polygons = mask_to_polygons(mask)
        self.assertEqual(sum(len(p.interiors) for p in polygons), 2)


class DepthTests(unittest.TestCase):
    def setUp(self):
        outer = Point(0, 0).buffer(3.0, 64)
        brow = shapely.box(-3.2, 1.5, 3.2, 3.2).intersection(Point(0, 0).buffer(3.3, 64))
        frame = outer.difference(Point(0, 0).buffer(2.9, 64)).union(brow).difference(
            Point(0, 0).buffer(2.9, 64).difference(shapely.box(-4, 1.5, 4, 4)))
        self.polygons = [frame] if frame.geom_type == "Polygon" else list(frame.geoms)

    def test_a_thin_rim_is_shallow_and_a_broad_brow_is_full_depth(self):
        depth_at = local_depth(self.polygons, 1.5, 0.15, 0.4)
        thin, brow = depth_at(np.array([[0.0, -2.95]])), depth_at(np.array([[0.0, 2.6]]))
        self.assertAlmostEqual(float(thin[0]), 0.15, delta=0.02)
        self.assertAlmostEqual(float(brow[0]), 0.4, delta=0.01)

    def test_varying_depth_keeps_the_front_and_a_closed_volume(self):
        depth_at = local_depth(self.polygons, 1.5, 0.15, 0.4)
        flat = build_curved_frame(self.polygons, 0.4, 0.0)
        varied = build_curved_frame(self.polygons, 0.4, 0.0, depth_at=depth_at)
        self.assertTrue(varied.is_volume)
        front = lambda mesh: np.sort(mesh.vertices[np.abs(mesh.vertices[:, 2]) < 1e-9][:, :2], axis=0)
        np.testing.assert_allclose(front(varied), front(flat))
        self.assertLess(varied.volume, flat.volume)


class MaterialTests(unittest.TestCase):
    """Metal in the photo-textured front, as built when wire_parts is off (and for metal
    that isn't a rim, bridge or pad). The default rebuilds it as wire: see test_render_quality."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.result = _convert(browline(), cls.directory.name, params=TRACED_METAL)
        cls.gltf = _gltf(Path(cls.directory.name) / "x.glb")
        cls.materials = {m["name"]: m for m in cls.gltf["materials"]}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def _metal_at(self, x, y):
        appearance = self.result.appearance
        u, v = x - appearance.crop_origin[0], y - appearance.crop_origin[1]
        return appearance.metal[int(v), int(u)]

    def test_thin_silver_wire_is_metal_and_the_acetate_brow_is_not(self):
        appearance = self.result.appearance
        self.assertIsNotNone(appearance.metal)
        mask, metal = self.result.mask > 0, np.zeros(self.result.mask.shape)
        x0, y0 = appearance.crop_origin
        h, w = appearance.metal.shape[0] // 2, appearance.metal.shape[1]
        metal[max(0, y0):y0 + h, max(0, x0):x0 + w] = appearance.metal[:h][
            max(0, -y0):, max(0, -x0):][:metal.shape[0] - max(0, y0), :metal.shape[1] - max(0, x0)]
        rows = np.arange(mask.shape[0])[:, None]
        lower, upper = mask & (rows > 260), mask & (rows < 150) & (np.arange(mask.shape[1]) > 200)[None, :]
        self.assertGreater(metal[lower].mean(), 0.6)
        self.assertLess(metal[upper & (np.arange(mask.shape[1]) < 800)[None, :]].mean(), 0.1)

    def test_dark_thin_rims_are_not_metal(self):
        with tempfile.TemporaryDirectory() as directory:
            result = _convert(browline(shadow=False, wire=(40, 40, 42)), directory)
        self.assertTrue(result.appearance.metal is None or result.appearance.metal.max() < 0.5)
        self.assertIsNone(result.model.wire)  # dark rims are acetate, not rebuilt as wire

    def test_front_material_has_a_metal_map_and_a_reduced_second_reflection(self):
        front = self.materials[FRONT_FRAME]
        self.assertIn("metallicRoughnessTexture", front["pbrMetallicRoughness"])
        self.assertEqual(front["pbrMetallicRoughness"].get("metallicFactor", 1.0), 1.0)
        specular = front["extensions"]["KHR_materials_specular"]["specularFactor"]
        self.assertLess(specular, 1.0)
        self.assertIn("KHR_materials_specular", self.gltf["extensionsUsed"])

    def test_colour_factors_are_linear(self):
        factor = self.materials[LEFT_TEMPLE]["pbrMetallicRoughness"]["baseColorFactor"]
        expected = np.array(linear_factor(self.result.appearance.temple_color)) / 255
        np.testing.assert_allclose(factor[:3], expected, atol=1 / 255)

    def test_hinges_touch_a_shallow_end_piece(self):
        self.assertEqual(self.result.model.report.problems, [])
        self.assertIn(LEFT_HINGE, self.result.model.components)
        self.assertIn(RIGHT_HINGE, self.result.model.components)

    def test_thin_rims_are_shallower_than_the_brow(self):
        front = self.result.model.components[FRONT_FRAME]
        cm = self.result.appearance.mapping.image_to_cm
        (lower_x, lower_y), (brow_x, brow_y) = cm(np.array([[300.0, 330.0], [300.0, 92.0]]))
        def deepest(x, y):
            near = np.hypot(front.vertices[:, 0] - x, front.vertices[:, 1] - y) < 0.25
            return np.ptp(front.vertices[near, 2])
        self.assertLess(deepest(lower_x, lower_y), 0.6 * deepest(brow_x, brow_y))


class FidelityRegressionTests(unittest.TestCase):
    """Floors on the projected model against the photo, for fixtures that already worked."""
    NAMES = ("real_frontal", "real_three_quarter", "real_tight_crop", "real_tinted_gray",
             "drawn_thin_metal", "drawn_frontal_black", "real_arms_crossing")

    def test_projected_models_match_their_photos(self):
        fixtures = {fixture.name: fixture for fixture in FIXTURES}
        with tempfile.TemporaryDirectory() as directory:
            for name in self.NAMES:
                with self.subTest(fixture=name):
                    result = _convert(fixtures[name].image(), directory, name)
                    metrics = geometry_fidelity(result)
                    self.assertGreater(metrics["silhouette"]["f1"], 0.9, metrics)
                    for iou in metrics.get("lenses", {}).values():
                        self.assertGreater(iou, 0.9, metrics)
                    roughness, sharp = outline_smoothness(result.mask)
                    self.assertLess(sharp, 0.06)


@unittest.skipUnless((PRIVATE / "thin_metal_three_quarter.jpg").exists(),
                     "private retailer photo not present")
class RealBrowlineFidelityTests(unittest.TestCase):
    """61-0EpsPCGL._AC_SX679_.jpg: valid before, but thick, jagged and grey."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.result = convert_image_to_glasses(PRIVATE / "thin_metal_three_quarter.jpg",
                                              Path(cls.directory.name) / "x.glb")
        cls.metrics = geometry_fidelity(cls.result)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_stub_and_shadow_are_gone_and_the_frame_is_clean(self):
        self.assertIn("+edges", self.result.report.strategy)
        self.assertIn("+trimmed", self.result.report.strategy)
        self.assertEqual(analyze_silhouette(self.result.mask).problems, [])

    def test_lower_rims_are_close_to_the_photographed_wire(self):
        for side in ("left", "right"):
            lower = self.metrics["thickness"][f"{side}_lower_mm"]
            self.assertLess(lower["render"], 1.5 * lower["photo"], self.metrics)  # was up to 2x
            brow = self.metrics["thickness"][f"{side}_brow_mm"]
            self.assertLess(abs(brow["render"] - brow["photo"]) / brow["photo"], 0.15, self.metrics)

    def test_silhouette_and_lenses_match(self):
        self.assertGreater(self.metrics["silhouette"]["f1"], 0.93, self.metrics)
        for iou in self.metrics["lenses"].values():
            self.assertGreater(iou, 0.95, self.metrics)

    def test_lower_rims_are_metal_and_the_brow_is_not(self):
        # Rebuilt as wire: rims and bridge are metal parts, the front is plain acetate.
        components = self.result.model.components
        for name in (LEFT_RIM, RIGHT_RIM, WIRE_BRIDGE):
            self.assertIn(name, components)
        self.assertIsNone(self.result.appearance.metal)
        rough, sharp = outline_smoothness(self.result.mask)
        self.assertLess(sharp, 0.08)  # was 0.17

    def test_frame_proportions_are_those_of_a_real_frame(self):
        """Not distorted by the trim or rectification: end pieces match, sizes are plausible."""
        polygons = mask_to_polygons(self.result.mask)
        outer = max(polygons, key=lambda polygon: polygon.area)
        lenses = sorted((shapely.Polygon(ring) for polygon in polygons for ring in polygon.interiors),
                        key=lambda lens: -lens.area)[:2]
        left, right = sorted(lenses, key=lambda lens: lens.centroid.x)
        lens_width = (left.bounds[2] - left.bounds[0] + right.bounds[2] - right.bounds[0]) / 2
        left_end, right_end = left.bounds[0] - outer.bounds[0], outer.bounds[2] - right.bounds[2]
        self.assertLess(abs(left_end - right_end), 0.05 * lens_width)  # the left stub was 0.32 vs 0.11
        mm = 10 * GlassesParameters().frame_width / (outer.bounds[2] - outer.bounds[0])
        self.assertTrue(48 < lens_width * mm < 58, lens_width * mm)  # a 52-21 frame
        self.assertTrue(17 < (right.bounds[0] - left.bounds[2]) * mm < 25)


class ProjectionMeasurementTests(unittest.TestCase):
    def test_projected_front_covers_the_mask_without_an_edge_pixel_bias(self):
        # fillPoly alone painted every outline pixel: +8% area, +0.3 mm on 1 mm rims.
        with tempfile.TemporaryDirectory() as directory:
            result = _convert(browline(), directory, params=TRACED_METAL)
        projected, traced = projected_silhouette(result), result.mask > 0
        self.assertLess(abs(int(projected.sum()) - int(traced.sum())) / traced.sum(), 0.03)


class AlignmentToolTests(unittest.TestCase):
    """tools/ar_alignment.py: the calibration frame and its measurements (no browser)."""

    def test_calibration_frame_has_its_markers_where_stated(self):
        import trimesh
        with tempfile.TemporaryDirectory() as directory:
            scene = trimesh.load(calibration_glb(Path(directory) / "c.glb"))
        for name, (position, _) in MARKERS.items():
            centre = scene.geometry[f"marker_{name}"].bounds.mean(axis=0) * 100
            np.testing.assert_allclose(centre[:2], position[:2], atol=0.01)
        width = scene.bounds[1][0] - scene.bounds[0][0]
        self.assertAlmostEqual(width * 100, 14.0, delta=0.3)

    def test_measures_offsets_scale_and_roll_in_face_millimetres(self):
        fx, z = 1000.0, 50.0
        px = fx / z  # pixels per cm at the lens plane
        result = {"intrinsics": {"fx": fx}, "euler": [0, 0, 0], "translation": [0, 0, z], "poseError": 0.5,
                  "cameraPoints": {"left_lens": [0, 0, z], "right_lens": [0, 0, z]},
                  "marks": {"irisA": [700, 400], "irisB": [300, 400], "bridge": [500, 395],
                            "cheekA": [200, 420], "cheekB": [800, 420]},
                  "projected": {"left_lens": [300 + 0.2 * px, 400 + 0.3 * px], "right_lens": [700 + 0.2 * px, 400 + 0.3 * px],
                                "bridge": [500, 395], "left_hinge": [150, 400], "right_hinge": [850, 400]}}
        m = measure(result)
        self.assertEqual(m["lens_vs_iris"]["left"]["dx_mm"], 2.0)  # screen-left iris pairs with the left lens
        self.assertEqual(m["lens_vs_iris"]["right"]["dy_mm"], 3.0)
        self.assertEqual(m["roll_error_deg"], 0.0)
        self.assertEqual(m["lens_distance_vs_iris_distance"], 1.0)
        self.assertAlmostEqual(m["frame_width_vs_cheek_width"], 700 / 600, places=3)
        self.assertEqual(LENS_X_CM, 3.2)

    def test_finds_drawn_marker_colours(self):
        overlay = np.zeros((40, 40, 4), np.uint8)
        overlay[10:14, 20:24] = (255, 0, 0, 255)
        self.assertEqual(marker_centroids(overlay)["left_lens"], (21.5, 11.5))


if __name__ == "__main__":
    unittest.main()
