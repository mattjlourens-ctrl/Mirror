"""Measure the browser try-on's frame-to-face registration, apart from the model.

    uv run python -m tools.ar_alignment camera_frame.jpg out_dir/ [--glb model.glb --hints x1,y1,x2,y2]
                                                                  [--roll DEG] [--scale S]

Without --glb, a calibration frame with known geometry is used: 14 cm wide, lens
centres at (+-3.2, 0) cm (a 64 mm pupillary distance), a bridge marker at
(0, 0.6) cm and hinge markers at (+-7, 0.5) cm. Its markers are unlit pure colours,
so where three.js draws them can be measured exactly.

The website's own modules do the work (tools/render_glb/align.html): the frame is
mirrored as displayed, MediaPipe gives landmarks, estimateHeadPose the pose,
autoFit the fit, and ArScene renders. Measured, in displayed-frame pixels and mm
at the face:
  eyes        projected lens centres vs iris centres (landmarks 468/473)
  bridge      projected bridge marker vs the nose bridge (landmark 168)
  scale       frame width vs face width at the cheeks (234/454) and lens-centre
              distance vs iris distance
  roll        angle of the lens-centre line vs the iris line
  render      where each marker is drawn vs where the transform maths puts it
              (checks matrix order, projection, mirroring, model origin)
--roll and --scale transform the camera frame first (in-plane head roll, distance).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import trimesh

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

RENDERER = Path(__file__).resolve().parent / "render_glb" / "render.mjs"
CM = 0.01
LENS_X_CM, BRIDGE_Y_CM, HINGE = 3.2, 0.6, (7.0, 0.5)
MARKERS = {  # name: (position cm, unlit colour RGB)
    "left_lens": ((-LENS_X_CM, 0.0, 0.0), (255, 0, 0)),
    "right_lens": ((LENS_X_CM, 0.0, 0.0), (0, 255, 0)),
    "bridge": ((0.0, BRIDGE_Y_CM, 0.0), (0, 0, 255)),
    "left_hinge": ((-HINGE[0], HINGE[1], 0.0), (255, 255, 0)),
    "right_hinge": ((HINGE[0], HINGE[1], 0.0), (0, 255, 255)),
}


def _material(rgb, emissive=False):
    if emissive:
        return trimesh.visual.material.PBRMaterial(baseColorFactor=(0, 0, 0, 255), emissiveFactor=np.array(rgb) / 255,
                                                   metallicFactor=0.0, roughnessFactor=1.0)
    return trimesh.visual.material.PBRMaterial(baseColorFactor=(*rgb, 255), metallicFactor=0.0, roughnessFactor=0.6)


def calibration_glb(path):
    """A plain, correctly proportioned frame with marker spheres at known points (metres)."""
    scene = trimesh.Scene()
    def add(name, mesh, rgb, emissive=False):
        mesh = mesh.copy()
        mesh.visual = trimesh.visual.TextureVisuals(material=_material(rgb, emissive))
        mesh.apply_scale(CM)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    for side in (-1, 1):
        ring = trimesh.creation.annulus(r_min=2.3, r_max=2.45, height=0.15, sections=96)
        ring.apply_translation((side * LENS_X_CM, 0, -0.075))
        add(f"{'left' if side < 0 else 'right'}_rim", ring, (40, 40, 40))
        end = trimesh.creation.box((HINGE[0] - LENS_X_CM - 2.4, 0.3, 0.15))
        end.apply_translation((side * (LENS_X_CM + 2.4 + HINGE[0]) / 2, HINGE[1], -0.075))
        add(f"{'left' if side < 0 else 'right'}_end", end, (40, 40, 40))
    bridge = trimesh.creation.box((2 * (LENS_X_CM - 2.4) + 0.2, 0.2, 0.15))
    bridge.apply_translation((0, BRIDGE_Y_CM, -0.075))
    add("bridge_bar", bridge, (40, 40, 40))
    for name, (position, rgb) in MARKERS.items():
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.12)
        sphere.apply_translation((position[0], position[1], 0.15))
        add(f"marker_{name}", sphere, rgb, emissive=True)
    Path(path).write_bytes(scene.export(file_type="glb"))
    return path


def transformed_frame(path, roll, scale, out):
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    if roll or scale != 1:
        matrix = cv2.getRotationMatrix2D((w / 2, h * 0.45), roll, scale)
        image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(str(out), image)
    return out


def run(frame, glb, out_prefix, lens_centers_cm, points_m):
    job = {"glb": str(Path(glb).resolve()), "out": str(out_prefix),
           "align": {"frame": str(Path(frame).resolve()), "lensCentersCm": lens_centers_cm, "points": points_m}}
    job_path = Path(f"{out_prefix}-job.json")
    job_path.write_text(json.dumps(job))
    done = subprocess.run(["node", str(RENDERER), str(job_path)], capture_output=True, text=True, timeout=300)
    if done.returncode:
        raise RuntimeError(f"alignment render failed: {done.stderr.strip()[-600:]}")
    return json.loads(Path(f"{out_prefix}-align.json").read_text())


def marker_centroids(overlay_rgba):
    """Where each unlit marker colour was drawn (pixel centroid), or None."""
    rgb = overlay_rgba[..., :3].astype(int)
    alpha = overlay_rgba[..., 3]
    found = {}
    for name, (_, colour) in MARKERS.items():
        near = (np.abs(rgb - np.array(colour)).max(axis=2) < 60) & (alpha > 200)
        if near.sum() >= 4:
            ys, xs = np.nonzero(near)
            found[name] = (float(xs.mean()), float(ys.mean()))
    return found


def measure(result, overlay_rgba=None):
    marks = {k: np.array(v[:2]) for k, v in result["marks"].items()}
    projected = {k: np.array(v) for k, v in result["projected"].items() if v is not None}
    eyes = sorted((marks["irisA"], marks["irisB"]), key=lambda p: p[0])  # screen left, right
    z = np.mean([result["cameraPoints"][k][2] for k in ("left_lens", "right_lens")])
    px_per_mm = result["intrinsics"]["fx"] / z / 10  # at the lens plane
    m = {"pose": {"yaw_pitch_roll_deg": [round(v, 1) for v in result["euler"]],
                  "distance_cm": round(result["translation"][2], 1), "reprojection_px": round(result["poseError"], 2)},
         "px_per_mm": round(px_per_mm, 2)}
    eye_errors = {}
    for side, eye in zip(("left", "right"), eyes):
        d = projected[f"{side}_lens"] - eye
        eye_errors[side] = {"dx_px": round(float(d[0]), 1), "dy_px": round(float(d[1]), 1),
                            "dx_mm": round(float(d[0]) / px_per_mm, 1), "dy_mm": round(float(d[1]) / px_per_mm, 1)}
    m["lens_vs_iris"] = eye_errors
    if "bridge" in projected:
        d = projected["bridge"] - marks["bridge"]
        m["bridge_vs_landmark168"] = {"dx_mm": round(float(d[0]) / px_per_mm, 1), "dy_mm": round(float(d[1]) / px_per_mm, 1)}
    lens_line = projected["right_lens"] - projected["left_lens"]
    eye_line = eyes[1] - eyes[0]
    m["roll_error_deg"] = round(float(np.degrees(np.arctan2(lens_line[1], lens_line[0]) - np.arctan2(eye_line[1], eye_line[0]))), 2)
    m["lens_distance_vs_iris_distance"] = round(float(np.linalg.norm(lens_line) / np.linalg.norm(eye_line)), 3)
    if "left_hinge" in projected and "right_hinge" in projected:
        cheeks = np.linalg.norm(marks["cheekB"] - marks["cheekA"])
        m["frame_width_vs_cheek_width"] = round(float(np.linalg.norm(projected["right_hinge"] - projected["left_hinge"]) / cheeks), 3)
    if overlay_rgba is not None:
        drawn = marker_centroids(overlay_rgba)
        m["render_vs_math_px"] = {name: round(float(np.linalg.norm(np.array(xy) - projected[name])), 2)
                                  for name, xy in drawn.items() if name in projected}
    return m


def annotate(result, overlay_path, mirrored_path, out_path):
    frame = cv2.imread(str(mirrored_path))
    overlay = cv2.imread(str(overlay_path), cv2.IMREAD_UNCHANGED)
    alpha = overlay[..., 3:4] / 255.0
    view = (overlay[..., :3] * alpha + frame * (1 - alpha)).astype(np.uint8)
    for name, colour in (("irisA", (255, 255, 0)), ("irisB", (255, 255, 0)), ("bridge", (255, 0, 255)),
                         ("cheekA", (0, 165, 255)), ("cheekB", (0, 165, 255))):
        x, y = result["marks"][name][:2]
        cv2.circle(view, (round(x), round(y)), 4, colour, -1, cv2.LINE_AA)
    for name, p in result["projected"].items():
        if p is not None:
            x, y = p
            cv2.drawMarker(view, (round(x), round(y)), (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    eyes = np.array([result["marks"]["irisA"][:2], result["marks"]["irisB"][:2]])
    x0, y0 = eyes.min(axis=0) - (260, 170)
    x1, y1 = eyes.max(axis=0) + (260, 200)
    crop = view[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
    cv2.imwrite(str(out_path), cv2.resize(crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frame", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--glb", type=Path)
    parser.add_argument("--hints", help="lens centres in model cm: x1,y1,x2,y2")
    parser.add_argument("--roll", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    frame = transformed_frame(args.frame, args.roll, args.scale, args.out / "frame.png")
    if args.glb:
        glb = args.glb
        values = [float(v) for v in args.hints.split(",")]
        hints = [values[:2], values[2:]]
        points = {"left_lens": [hints[0][0] * CM, hints[0][1] * CM, 0], "right_lens": [hints[1][0] * CM, hints[1][1] * CM, 0]}
    else:
        glb = calibration_glb(args.out / "calibration.glb")
        hints = [[-LENS_X_CM, 0.0], [LENS_X_CM, 0.0]]
        points = {name: [c * CM for c in position] for name, (position, _) in MARKERS.items()}
        points = {name: [p[0], p[1], 0.15 * CM] for name, p in points.items()}  # marker centres sit 1.5 mm proud
    prefix = args.out / "run"
    result = run(frame, glb, prefix, hints, points)
    overlay = cv2.cvtColor(cv2.imread(f"{prefix}-overlay.png", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    metrics = measure(result, overlay if not args.glb else None)
    (args.out / "alignment.json").write_text(json.dumps(metrics, indent=2))
    annotate(result, f"{prefix}-overlay.png", f"{prefix}-mirrored.png", args.out / "annotated.png")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
