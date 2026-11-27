"""Run the regression images through the generator and report outcomes and timings.

    uv run python -m tools.generation_report            # recovery pipeline vs. original
    uv run python -m tools.generation_report --sheet out.jpg   # also save a contact sheet

"before" is the original single-pass conversion (recover=False); "after" is the
recovery pipeline. Both are judged by the same silhouette checks, so a model
that exported but traced a shadow, a single ring or a random shape counts as
low-confidence rather than a success.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from image_to_3d.analysis import analyze_silhouette
from image_to_3d.errors import ImageToMeshError
from image_to_3d.pipeline import convert_image_to_glasses
from tests.regression_images import FIXTURES, write_fixtures


# A symmetric frame's lens openings should match in size; a model whose lenses
# differ more than this keeps the photo's perspective distortion.
MIN_LENS_AREA_RATIO = 0.85
DEFECTS = {"unexpected_opening", "disconnected_parts", "frame_discontinuous"}


def classify(result):
    """'valid', 'low-confidence (<why>)' or 'failed: <code>'."""
    if isinstance(result, ImageToMeshError):
        return f"failed: {result.code}"
    analysis = analyze_silhouette(result.mask)
    if not analysis.ok:
        return f"low-confidence ({analysis.fatal.code})"
    defects = sorted(problem.code for problem in analysis.warnings if problem.code in DEFECTS)
    if defects:
        return f"low-confidence ({defects[0]})"
    if analysis.pair.area_ratio < MIN_LENS_AREA_RATIO:
        return "low-confidence (lopsided)"
    return "valid"


def meets(expect, outcome):
    if expect == "pair":
        return outcome == "valid"
    if expect == "reject":
        return outcome.startswith("failed")
    return outcome == "valid" or outcome == "failed: lens_openings_unresolved"  # "frame"


def run(path, output, recover, repeats):
    times, result = [], None
    for _ in range(repeats):
        started = time.perf_counter()
        try:
            result = convert_image_to_glasses(path, output, recover=recover)
        except ImageToMeshError as error:
            result = error
        times.append(time.perf_counter() - started)
    return result, statistics.median(times)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", type=Path, help="write a contact sheet of photos and chosen masks")
    parser.add_argument("--repeats", type=int, default=1, help="runs per image; the median time is reported")
    parser.add_argument("--json", type=Path, help="also write the full results as JSON")
    args = parser.parse_args(argv)

    rows, tiles = [], []
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        paths = write_fixtures(directory / "images")
        for fixture in FIXTURES:
            before, before_s = run(paths[fixture.name], directory / "before.glb", False, args.repeats)
            after, after_s = run(paths[fixture.name], directory / "after.glb", True, args.repeats)
            report = after.report
            row = {"name": fixture.name, "expect": fixture.expect, "real": fixture.real,
                   "before": classify(before), "after": classify(after),
                   "before_s": round(before_s, 3), "after_s": round(after_s, 3),
                   "strategy": report.strategy if report else "",
                   "pose": report.pose if report else {},
                   "texture_alignment": report.texture_alignment if report else "",
                   "stages": report.stage_seconds if report else {}}
            row["before_ok"] = meets(fixture.expect, row["before"])
            row["after_ok"] = meets(fixture.expect, row["after"])
            rows.append(row)
            if args.sheet:
                tiles.append(_tile(fixture, paths[fixture.name], after))

    print(f"{'image':24} {'expect':6} {'before':41} {'after':41} {'t_before':>8} {'t_after':>8}  strategy")
    for row in rows:
        mark = lambda ok: "PASS" if ok else "FAIL"
        print(f"{row['name']:24} {row['expect']:6} {mark(row['before_ok'])} {row['before']:36} "
              f"{mark(row['after_ok'])} {row['after']:36} {row['before_s']:8.2f} {row['after_s']:8.2f}  "
              f"{row['strategy']}")
    for label in ("before", "after"):
        passed = sum(row[f"{label}_ok"] for row in rows)
        real = [row for row in rows if row["real"]]
        print(f"{label}: {passed}/{len(rows)} meet expectations "
              f"({sum(row[f'{label}_ok'] for row in real)}/{len(real)} derived from the real photo)")
    stages = {}
    for row in rows:
        for stage, seconds in row["stages"].items():
            stages.setdefault(stage, []).append(seconds)
    print("after, median seconds per stage:",
          {stage: round(statistics.median(values), 3) for stage, values in stages.items()})
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
    if args.sheet:
        _write_sheet(tiles, args.sheet)
    return 0


def _tile(fixture, path, result):
    from image_to_3d.segmentation import load_image
    photo = load_image(path)[..., :3]
    if isinstance(result, ImageToMeshError):
        right = np.full_like(photo, (0, 0, 200))
        label = f"{fixture.name}: {result.code}"
    else:
        right = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        label = f"{fixture.name}: {result.report.strategy}"
    left = cv2.resize(photo, (320, 240))
    right = cv2.resize(right, (320, 240), interpolation=cv2.INTER_AREA)
    tile = np.hstack((left, right))
    cv2.putText(tile, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return tile


def _write_sheet(tiles, path):
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


if __name__ == "__main__":
    sys.exit(main())
