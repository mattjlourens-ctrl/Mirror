"""A bounded, deterministic recovery pipeline from photo to validated model.

1. Try the original segmentation (alpha, or darker than white). A clean,
   plausible result is used straight away, so frontal packshots take the same
   path, and give the same model, as before.
2. Otherwise fit a backdrop colour model once and threshold it at a few fixed
   levels, stopping at the first clean candidate.
3. If no candidate resolves two lens openings, try repairs on each of them:
   carving tinted lenses (only with colour or edge evidence), separating
   photographed temple arms from the front (arms.py), and closing small rim gaps.
4. Pick the best candidate that passes every fatal check in analysis.py.
5. Estimate the pose; rectify an angled view when the lens symmetry supports it.
6. Trim material that only one end of the frame has (temples, tags).
7. Build the geometry; if it fails validation, fall back to the next candidate.

Nothing is accepted just because it produced a mesh, and if no candidate
survives, the error names the furthest stage reached.
"""
from dataclasses import dataclass, field, replace
import logging
import time

import numpy as np

from image_to_3d.analysis import BACKGROUND, EVIDENCE, OPENINGS, analyze_silhouette
from image_to_3d.arms import separate_temples
from image_to_3d.lens_shape import fit_lens_openings
from image_to_3d.metal_rims import regularize_metal_rims
from image_to_3d.errors import (BackgroundSegmentationError, InsufficientFrameEvidenceError,
                                LensOpeningsUnresolvedError, MeshBuildError, SegmentationError,
                                UnsupportedImageError)
from image_to_3d.pose import FRONTAL, estimate_pose, rectify, trim_unsupported_ends
from image_to_3d.segmentation import (BackgroundEvidence, SegmentationConfig, carve_tinted_lenses,
                                      trim_faint_edges,
                                      close_rim_gaps, find_dark_lenses, remove_opening_intrusions,
                                      segment_glasses)

log = logging.getLogger(__name__)

# Of the frame's contrast against the backdrop: the midpoint first, then lower
# (to keep pale or partly hidden parts), then higher (to drop a dark shadow).
BACKDROP_FRACTIONS = (0.5, 0.35, 0.22, 0.65)
MAX_REPAIR_BASES = 5  # every rung of the ladder: the lowest threshold keeps the thinnest wire
MAX_GEOMETRY_ATTEMPTS = 3
MIN_FRAME_WIDTH_PX = 64
EXACT = "exact"
RECTIFIED = "approximate (perspective-rectified photo)"

# Warnings another segmentation might fix. Others (touching the photo's edge,
# uneven end pieces) are about the photo or the pose, so no other threshold helps.
SEGMENTATION_WARNINGS = {"unexpected_opening", "disconnected_parts", "frame_discontinuous"}

# Fatal problems a photographed temple causes by stretching the silhouette:
# the repairs (above all arms.py) get to try these candidates too.
STRETCHED = {"implausible_proportions", "lenses_too_small"}

_RANK = {BACKGROUND: 1, EVIDENCE: 2, OPENINGS: 3}
_ERRORS = {BACKGROUND: BackgroundSegmentationError, EVIDENCE: InsufficientFrameEvidenceError,
           OPENINGS: LensOpeningsUnresolvedError}


@dataclass(frozen=True, eq=False)
class Candidate:
    name: str
    image: object     # the photo the mask belongs to (rectified if the pose was corrected)
    mask: object
    analysis: object
    pose: object = FRONTAL
    texture_alignment: str = EXACT


@dataclass
class GenerationReport:
    """What the generator tried and chose; for logs, never shown to the person."""
    strategy: str = ""
    attempts: list = field(default_factory=list)      # dicts, in the order tried
    pose: dict = field(default_factory=dict)
    texture_alignment: str = EXACT
    stage_seconds: dict = field(default_factory=dict)
    failure_stage: str = ""
    notes: list = field(default_factory=list)
    rectification: list = None  # photo -> rectified pixels (3x3), when the photo was rectified
    # Diagnostics only (tools/diagnose_photo.py): every candidate mask by name.
    record_masks: bool = False
    masks: dict = field(default_factory=dict, repr=False)

    def keep(self, name, mask):
        if self.record_masks:
            self.masks[name] = mask

    def time(self, stage, started):
        self.stage_seconds[stage] = round(self.stage_seconds.get(stage, 0.0)
                                          + time.perf_counter() - started, 4)

    def as_dict(self):
        return {"strategy": self.strategy, "pose": self.pose, "texture_alignment": self.texture_alignment,
                "stage_seconds": self.stage_seconds, "failure_stage": self.failure_stage,
                "attempts": self.attempts, "notes": self.notes}


class _Search:
    def __init__(self, image, opening_cleanup, report):
        self.image = image
        self.cleanup = opening_cleanup
        self.report = report
        self.tried = []        # (name, mask, analysis) including failures, for repairs
        self.accepted = []     # Candidates that passed every fatal check
        self.failure = None    # (rank, error class, message) of the furthest failure

    def _fail(self, category, message):
        rank = _RANK[category]
        if self.failure is None or rank > self.failure[0]:
            self.failure = (rank, _ERRORS[category], message)

    def record_error(self, name, error, started):
        category = OPENINGS if isinstance(error, LensOpeningsUnresolvedError) else (
            EVIDENCE if isinstance(error, InsufficientFrameEvidenceError) else BACKGROUND)
        self._fail(category, str(error))
        self.report.attempts.append({"name": name, "ok": False, "error": str(error),
                                     "seconds": round(time.perf_counter() - started, 4)})

    def consider(self, name, make_mask):
        started = time.perf_counter()
        try:
            mask = remove_opening_intrusions(make_mask(), self.cleanup)
        except SegmentationError as error:
            self.record_error(name, error, started)
            return None
        analysis = analyze_silhouette(mask)
        self.report.keep(name, mask)
        self.report.attempts.append({"name": name, **analysis.summary(),
                                     "seconds": round(time.perf_counter() - started, 4)})
        self.tried.append((name, mask, analysis))
        if not analysis.ok:
            self._fail(analysis.fatal.category, analysis.fatal.message)
            return None
        candidate = Candidate(name, self.image, mask, analysis)
        self.accepted.append(candidate)
        return candidate

    def raise_failure(self):
        if self.failure is None:
            raise InsufficientFrameEvidenceError("No glasses found", report=self.report)
        _, kind, message = self.failure
        self.report.failure_stage = kind.stage
        raise kind(message, report=self.report)


def _settled(candidate):
    """Good enough to stop trying other segmentations."""
    return candidate is not None and not any(problem.code in SEGMENTATION_WARNINGS
                                             for problem in candidate.analysis.warnings)


def _ranked(candidates):
    """Clean first, then by score; ties keep the order tried, so results repeat."""
    order = {id(candidate): index for index, candidate in enumerate(candidates)}
    return sorted(candidates, key=lambda c: (not _settled(c), -c.analysis.score, order[id(c)]))


def select_silhouettes(image, segmentation=SegmentationConfig(adaptive_white=True),
                       opening_cleanup=0.04, correct_pose=True, report=None):
    """Every acceptable silhouette, best first, with the pose already corrected on the best.

    Raises the specific SegmentationError subclass for the furthest stage
    reached when none is acceptable.
    """
    report = report if report is not None else GenerationReport()
    started = time.perf_counter()
    search = _Search(image, opening_cleanup, report)

    standard = search.consider("standard", lambda: segment_glasses(image, segmentation))
    evidence = None
    if not _settled(standard):
        model_started = time.perf_counter()
        try:
            evidence = BackgroundEvidence(image)
        except SegmentationError as error:
            evidence = None
            search.record_error("backdrop_model", error, model_started)
        if evidence is not None:
            for fraction in BACKDROP_FRACTIONS:
                found = search.consider(f"backdrop_{fraction}", lambda f=fraction: evidence.mask(f))
                if _settled(found):
                    break

    if not any(_settled(candidate) for candidate in search.accepted):
        bases = [entry for entry in search.tried if entry[2].fatal is not None
                 and (entry[2].fatal.category == OPENINGS
                      or entry[2].fatal.code in STRETCHED)][:MAX_REPAIR_BASES]
        for name, mask, _ in bases:
            # Both lens repairs are tried on a base, and the score picks between
            # them: colour carving can leave ragged outlines where the dark-lens
            # detector, with its edge evidence, gives clean ones, and vice versa.
            carved = carve_tinted_lenses(image, mask)
            found = carved is not None and search.consider(f"tinted_lenses<{name}", lambda m=carved: m)
            if _try_dark_lenses(search, image, name, mask) or _settled(found or None):
                break
            separated = separate_temples(mask)
            if separated is not None:
                found = search.consider(f"temples_separated<{name}", lambda m=separated.mask: m)
                if found is not None:
                    search.report.attempts[-1]["arm_evidence"] = separated.evidence
                if _settled(found):
                    break
            found = search.consider(f"rim_gaps<{name}", lambda m=mask: close_rim_gaps(m))
            if _settled(found):
                break
    report.time("segmentation", started)

    if not search.accepted:
        search.raise_failure()
    ranked = _ranked(search.accepted)
    best = ranked[0]
    left, _, right, _ = best.analysis.bounds
    if right - left < MIN_FRAME_WIDTH_PX:
        report.failure_stage = "segmentation"
        raise UnsupportedImageError("The glasses are too small in the photo to trace", report=report)

    started = time.perf_counter()
    best = _refine_edges(best, evidence, report)
    report.time("edges", started)
    if correct_pose:
        started = time.perf_counter()
        best = _correct_pose(best, report)
        report.time("pose", started)
    started = time.perf_counter()
    best = _fit_lenses(best, report)
    best = _cap_metal_rims(best, report)
    report.time("lenses", started)
    report.strategy = best.name
    report.texture_alignment = best.texture_alignment
    # The unprocessed silhouette stays available as the first fallback.
    return [best] + (ranked if best is not ranked[0] else ranked[1:])


def _try_dark_lenses(search, image, name, mask):
    """Lens openings from lightness and edge evidence; True once one is settled."""
    started = time.perf_counter()
    settled = False
    for proposal in find_dark_lenses(image, mask):
        label = f"dark_lenses_{proposal.source}<{name}"
        if proposal.mask is None:
            search.report.attempts.append({"name": label, "ok": False,
                                           "error": "lens evidence too weak", **proposal.evidence,
                                           "seconds": round(time.perf_counter() - started, 4)})
            continue
        found = search.consider(label, lambda m=proposal.mask: m)
        if found is not None:
            search.report.attempts[-1]["lens_evidence"] = proposal.evidence["lenses"]
            settled = settled or _settled(found)
    return settled


MAX_EDGE_TRIM = 0.25  # share of the silhouette edge refinement may remove


def _refine_edges(candidate, evidence, report):
    """The candidate with faint shadow bands trimmed from its outline, when that is safe.

    Only for silhouettes from the backdrop model's thresholds: those are the ones
    low enough to take in a soft shadow. Alpha and plain white-threshold
    silhouettes are left exactly as traced.
    """
    if "backdrop_" not in candidate.name:
        return candidate
    if evidence is None:
        try:
            evidence = BackgroundEvidence(candidate.image)
        except SegmentationError:
            return candidate
    trimmed = trim_faint_edges(candidate.mask, evidence)
    if trimmed is None:
        return candidate
    analysis = analyze_silhouette(trimmed)
    name = f"edges_refined<{candidate.name}"
    report.keep(name, trimmed)
    report.attempts.append({"name": name, **analysis.summary()})
    removed = 1 - np.count_nonzero(trimmed) / np.count_nonzero(candidate.mask)
    if not (analysis.ok and len(analysis.problems) <= len(candidate.analysis.problems)
            and analysis.symmetry >= candidate.analysis.symmetry - 0.01 and removed <= MAX_EDGE_TRIM):
        report.notes.append("edge refinement would change the frame; kept the traced outline")
        return candidate
    report.notes.append(f"edge refinement removed {removed:.1%} of the silhouette (faint shadow bands)")
    return Candidate(f"{candidate.name}+edges", candidate.image, trimmed, analysis,
                     candidate.pose, candidate.texture_alignment)


def _fit_lenses(candidate, report):
    """Repair defects in the lens openings with fitted curves (lens_shape.py), if that stays sound."""
    if candidate.analysis.pair is None:
        return candidate
    fitted = fit_lens_openings(candidate.mask, candidate.analysis.pair, candidate.image)
    if fitted is None:
        return candidate
    analysis = analyze_silhouette(fitted.mask)
    name = f"lenses_fitted<{candidate.name}"
    report.keep(name, fitted.mask)
    report.attempts.append({"name": name, **analysis.summary(), "lens_fit": fitted.evidence})
    old = {problem.code for problem in candidate.analysis.problems}
    if (not analysis.ok or {problem.code for problem in analysis.problems} - old
            or analysis.symmetry < candidate.analysis.symmetry - 0.005):
        report.notes.append("lens curve fitting would weaken the frame; kept the traced openings")
        return candidate
    report.notes.append(f"lens openings repaired with fitted curves ({fitted.evidence['changed_px']} px)")
    return replace(candidate, name=f"{candidate.name}+lenses_fitted", mask=fitted.mask, analysis=analysis)


def _cap_metal_rims(candidate, report):
    """Trim swellings off thin metal rims (metal_rims.py), if the frame stays sound."""
    capped = regularize_metal_rims(candidate.image, candidate.mask)
    if capped is None:
        return candidate
    analysis = analyze_silhouette(capped.mask)
    name = f"metal_capped<{candidate.name}"
    report.keep(name, capped.mask)
    report.attempts.append({"name": name, **analysis.summary(), "metal_rims": capped.evidence})
    old = {problem.code for problem in candidate.analysis.problems}
    if (not analysis.ok or {problem.code for problem in analysis.problems} - old
            or analysis.symmetry < candidate.analysis.symmetry - 0.005):
        report.notes.append("capping the metal rims would weaken the frame; kept them as traced")
        return candidate
    report.notes.append(f"metal rims capped at {capped.evidence['width_px']} px ({capped.evidence['changed_px']} px removed)")
    return replace(candidate, name=f"{candidate.name}+metal_capped", mask=capped.mask, analysis=analysis)


def _correct_pose(candidate, report):
    pose = estimate_pose(candidate.analysis)
    report.pose = pose.summary()
    if pose.rectify:
        warped = rectify(candidate.image, candidate.mask, candidate.analysis, pose)
        if warped is None:
            report.notes.append("rectification skipped: the view is too oblique for the planar model")
        else:
            image, mask, homography = warped
            analysis = analyze_silhouette(mask)
            report.keep(f"rectified<{candidate.name}", mask)
            report.attempts.append({"name": f"rectified<{candidate.name}", **analysis.summary()})
            if analysis.ok and analysis.symmetry > candidate.analysis.symmetry:
                candidate = Candidate(f"{candidate.name}+rectified", image, mask, analysis, pose, RECTIFIED)
                report.rectification = homography.tolist()
            else:
                report.notes.append("rectified silhouette was not better; kept as photographed")
                report.pose = {**report.pose, "rectified": False}

    for protect_rims in (False, True):
        trimmed = trim_unsupported_ends(candidate.mask, candidate.analysis, protect_rims)
        if trimmed is None:
            break
        name = f"trimmed<{candidate.name}" + ("|rims_kept" if protect_rims else "")
        analysis = analyze_silhouette(trimmed)
        report.keep(name, trimmed)
        report.attempts.append({"name": name, **analysis.summary()})
        if analysis.ok and analysis.score >= candidate.analysis.score:
            return replace(candidate, name=f"{candidate.name}+trimmed", mask=trimmed, analysis=analysis)
        if analysis.pair is not None:
            break  # the lenses survived; the trim was refused on its merits, not for a cut rim
    return candidate


def build_with_fallback(candidates, build, report):
    """Call build(candidate) on the best candidates in turn until one succeeds.

    build raises MeshBuildError (or a subclass) for an unusable result.
    Returns (candidate, built).
    """
    last_error = None
    for candidate in candidates[:MAX_GEOMETRY_ATTEMPTS]:
        try:
            built = build(candidate)
        except MeshBuildError as error:
            log.info("geometry failed for %s: %s", candidate.name, error)
            report.notes.append(f"geometry failed for {candidate.name}: {error}")
            last_error = error
            continue
        if candidate is not candidates[0]:
            report.strategy = candidate.name
            report.texture_alignment = candidate.texture_alignment
        return candidate, built
    report.failure_stage = getattr(last_error, "stage", "geometry")
    last_error.report = report
    raise last_error
