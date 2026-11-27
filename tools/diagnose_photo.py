"""Save everything the generator tried on one photo, for diagnosing a failure.

    uv run python -m tools.diagnose_photo photo.jpg out_dir/

Writes into out_dir:
  original.<ext>        the exact input bytes
  edges.png             Canny edges of the lightness channel (as used for lens evidence)
  NN_<candidate>.png    each candidate mask, openings outlined (green = lens pair, red = other)
  result.png            the accepted silhouette over the photo, if any
  report.json           the GenerationReport: attempts, scores, rejection reasons, pose
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.errors import ImageToMeshError
from image_to_3d.recovery import GenerationReport, select_silhouettes
from image_to_3d.segmentation import CANNY_THRESHOLDS, load_image


def _edges(image):
    lightness = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_BGR2LAB)[..., 0]
    smooth = cv2.bilateralFilter(lightness, 7, 25, 7)
    return cv2.Canny(smooth, *CANNY_THRESHOLDS)


def _draw(mask, label):
    analysis = analyze_silhouette(mask)
    view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) // 2
    pair = analysis.pair
    for polygon in analysis.polygons:
        for ring in polygon.interiors:
            from image_to_3d.mesh import working_to_image
            scale, offset = working_to_image(mask)
            points = np.asarray(ring.coords) * scale + offset
            colour = (0, 0, 255)
            if pair is not None and any(abs(np.asarray(lens.exterior.coords).mean(0) - points.mean(0)).max() < 1
                                        for lens in (pair.left, pair.right)):
                colour = (0, 255, 0)
            cv2.polylines(view, [np.round(points).astype(np.int32)], True, colour, 2)
    text = f"{label}: {', '.join(p.code for p in analysis.problems) or 'clean'}"
    cv2.putText(view, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    return view


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.photo, args.out / f"original{args.photo.suffix.lower()}")

    image = load_image(args.photo)
    cv2.imwrite(str(args.out / "edges.png"), _edges(image))
    report = GenerationReport(record_masks=True)
    outcome = "accepted"
    try:
        best = select_silhouettes(image, report=report)[0]
        photo = best.image[..., :3].copy()
        photo[best.mask > 0] = (0.4 * photo[best.mask > 0] + (0, 150, 0)).astype(np.uint8)
        cv2.imwrite(str(args.out / "result.png"), photo)
    except ImageToMeshError as error:
        outcome = f"failed: {error.code}: {error}"
    for index, (name, mask) in enumerate(report.masks.items()):
        safe = re.sub(r"[^A-Za-z0-9_.+-]", "_", name)
        cv2.imwrite(str(args.out / f"{index:02d}_{safe}.png"), _draw(mask, name))
    (args.out / "report.json").write_text(json.dumps({"outcome": outcome, **report.as_dict()},
                                                     indent=2, default=str))
    print(outcome)
    for attempt in report.attempts:
        print(" ", {k: v for k, v in attempt.items() if k != "lens_evidence"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
