"""The full image-to-GLB conversions: the flat front only, or a complete model."""
from dataclasses import dataclass
import logging
from pathlib import Path
import time

import numpy as np
import trimesh

from image_to_3d.appearance import (FrameAppearance, MaterialSettings, estimate_lens_tint,
                                   extract_appearance)
from image_to_3d.assembly import GlassesModel, GlassesParameters, assemble_glasses, export_model_glb
from image_to_3d.errors import (ImageToMeshError, MeshBuildError, MeshValidationError,
                                TextureGenerationError)
from image_to_3d.mesh import FrameDimensions, export_glb, mask_to_polygons, polygons_to_mesh
from image_to_3d.recovery import GenerationReport, build_with_fallback, select_silhouettes
from image_to_3d.wire_parts import build_wire_parts
from image_to_3d.segmentation import (SegmentationConfig, load_image, remove_opening_intrusions,
                                      segment_glasses)

log = logging.getLogger(__name__)

# Temples behind the lenses can show through them in a product photo. Their width
# in images measured so far is under 3% of the frame's width.
DEFAULT_OPENING_CLEANUP = 0.04


@dataclass(frozen=True)
class ConversionResult:
    mesh: trimesh.Trimesh  # in centimetres
    openings: int          # enclosed gaps preserved in the silhouette
    output_path: Path


def convert_image(source, output, dimensions=FrameDimensions(),
                  segmentation=SegmentationConfig()):
    """Convert a glasses image to a shallow GLB mesh; writes nothing on failure."""
    dimensions.validate()
    mask = segment_glasses(load_image(source), segmentation)
    polygons = mask_to_polygons(mask)
    mesh = polygons_to_mesh(polygons, dimensions)
    return ConversionResult(mesh=mesh,
                            openings=sum(len(polygon.interiors) for polygon in polygons),
                            output_path=export_glb(mesh, output))


@dataclass(frozen=True)
class GlassesConversionResult:
    model: GlassesModel
    mask: np.ndarray  # the cleaned silhouette the frame was traced from
    output_path: Path
    appearance: FrameAppearance = None  # None when texturing was turned off
    report: GenerationReport = None     # None when recovery was turned off
    image: np.ndarray = None            # the photo the mask belongs to (rectified if angled)


def convert_image_to_glasses(source, output, params=GlassesParameters(),
                             segmentation=SegmentationConfig(adaptive_white=True),
                             opening_cleanup=DEFAULT_OPENING_CLEANUP, texture=True,
                             materials=MaterialSettings(), recover=True):
    """Convert a glasses image to a complete model; writes nothing on failure.

    texture -- give the front the photo's appearance and the other parts colours
               estimated from it; False keeps the fixed default materials
    recover -- check the silhouette and, when it is implausible, try other
               segmentations, pose correction and repairs (recovery.py); False runs
               the original single-pass conversion
    """
    params.validate()
    materials.validate()
    if not recover:
        return _convert_single_pass(source, output, params, segmentation, opening_cleanup,
                                    texture, materials)

    report = GenerationReport()
    try:
        started = time.perf_counter()
        image = load_image(source)
        report.time("decode", started)
        candidates = select_silhouettes(image, segmentation, opening_cleanup, report=report)

        def build(candidate):
            started = time.perf_counter()
            try:
                polygons = candidate.analysis.polygons  # traced once, during the checks
                tint = estimate_lens_tint(candidate.image, candidate.mask, polygons)
                wire = build_wire_parts(candidate.image, candidate.mask, polygons, params) \
                    if params.wire_parts else None
                if wire is not None:
                    try:
                        model = assemble_glasses(polygons, params, lens_tint=tint, wire=wire)
                        report.notes.append(f"metal rebuilt as wire: {wire.evidence}")
                        return polygons, model
                    except (MeshBuildError, MeshValidationError) as error:
                        report.notes.append(f"wire parts dropped, traced front kept: {error}")
                return polygons, assemble_glasses(polygons, params, lens_tint=tint)
            finally:
                report.time("geometry", started)

        chosen, (polygons, model) = build_with_fallback(candidates, build, report)

        appearance = None
        if texture:
            started = time.perf_counter()
            try:
                appearance = extract_appearance(chosen.image, chosen.mask, polygons,
                                                params.frame_width, materials,
                                                metal_in_front=model.wire is None,
                                                untrusted=None if model.wire is None
                                                else model.wire.untrusted_px)
            except (ValueError, ImageToMeshError) as error:
                report.failure_stage = "texture"
                raise TextureGenerationError(f"Texture extraction failed: {error}",
                                             report=report) from error
            finally:
                report.time("texture", started)

        started = time.perf_counter()
        try:
            path = export_model_glb(model, output, appearance)
        except MeshBuildError as error:
            report.failure_stage = "export"
            error.report = report
            raise
        finally:
            report.time("export", started)
    except ImageToMeshError as error:
        if error.report is None:
            error.report = report
            report.failure_stage = report.failure_stage or error.stage
        log.debug("generation failed at %s: %s; %s", error.report.failure_stage, error,
                 error.report.as_dict())
        raise
    if model.lens_tint is not None:
        report.notes.append(f"tinted lenses added: rgb {model.lens_tint.color}, "
                            f"opacity {model.lens_tint.opacity}")
    log.info("generation succeeded: %s", report.as_dict())
    return GlassesConversionResult(model=model, mask=chosen.mask, appearance=appearance,
                                   output_path=path, report=report, image=chosen.image)


def _convert_single_pass(source, output, params, segmentation, opening_cleanup, texture, materials):
    """The original conversion: one segmentation, no plausibility checks."""
    image = load_image(source)
    mask = remove_opening_intrusions(segment_glasses(image, segmentation), opening_cleanup)
    polygons = mask_to_polygons(mask)
    model = assemble_glasses(polygons, params)
    appearance = (extract_appearance(image, mask, polygons, params.frame_width, materials)
                  if texture else None)
    return GlassesConversionResult(model=model, mask=mask, appearance=appearance, image=image,
                                   output_path=export_model_glb(model, output, appearance))
