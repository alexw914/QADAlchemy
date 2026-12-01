"""Task-specific FP32-vs-INT8 alignment evaluators and shared logit calibration helpers."""

from . import detect, obb, pose, segment
from .common import (
    alignment_fitness,
    alignment_stats,
    fit_logit_affine,
    fold_logit_affine,
    has_nontrivial_affine,
)

ALIGNMENT_MODULES = {
    "detect": detect,
    "obb": obb,
    "segment": segment,
    "pose": pose,
}


def get_alignment(task):
    module = ALIGNMENT_MODULES.get(task)
    if module is None:
        raise ValueError(f"alignment evaluation is not supported for task {task!r}")
    return module


__all__ = [
    "ALIGNMENT_MODULES",
    "alignment_fitness",
    "alignment_stats",
    "fit_logit_affine",
    "fold_logit_affine",
    "get_alignment",
    "has_nontrivial_affine",
]
