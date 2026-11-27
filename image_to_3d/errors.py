"""Expected failures of the image-to-mesh pipeline.

Each class has a `code` (stable, for logs and the API) and a `stage` (where in
the pipeline it happened). Subclasses keep the original three base classes, so
code that catches SegmentationError or MeshBuildError still catches them.
"""


class ImageToMeshError(Exception):
    """Base class; the command line reports these without a traceback."""

    code = "generation_failed"
    stage = "unknown"

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report  # GenerationReport when raised by the recovery pipeline


class ImageLoadError(ImageToMeshError):
    """The file is missing, empty, corrupt, or not a PNG/JPEG."""

    code = "unreadable_image"
    stage = "decode"


class UnsupportedImageError(ImageLoadError):
    """Decodes, but can't be used: e.g. the glasses cover too few pixels to trace."""

    code = "unsupported_image"


class SegmentationError(ImageToMeshError):
    """No frame could be separated from the image background."""

    code = "no_glasses_found"
    stage = "segmentation"


class BackgroundSegmentationError(SegmentationError):
    """The background isn't plain enough to separate from the glasses."""

    code = "background_not_separable"


class InsufficientFrameEvidenceError(SegmentationError):
    """Something was separated, but it doesn't look like a glasses frame."""

    code = "no_glasses_found"
    stage = "frame_evidence"


class LensOpeningsUnresolvedError(SegmentationError):
    """A frame-like shape was found, but not two plausible lens openings."""

    code = "lens_openings_unresolved"
    stage = "lens_openings"


class MeshBuildError(ImageToMeshError):
    """The silhouette could not be turned into a valid, exportable mesh."""

    code = "reconstruction_failed"
    stage = "geometry"


class GeometryReconstructionError(MeshBuildError):
    """A component (curved front, hinge, bridge, temple) couldn't be built."""


class MeshValidationError(MeshBuildError):
    """The assembled model was built but failed its topology or contact checks."""

    code = "model_validation_failed"
    stage = "validation"


class TextureGenerationError(ImageToMeshError):
    """The photo's appearance couldn't be transferred onto the model."""

    code = "texture_failed"
    stage = "texture"
