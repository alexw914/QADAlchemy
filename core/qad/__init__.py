"""Core QAD public entrypoints for detection and classification."""

from .classify import run_classify_qad
from .common import dispatch_qad_main
from .detect import run_detect_qad

__all__ = [
    "BaseQADTrainer",
    "dispatch_qad_main",
    "run_classify_qad",
    "run_detect_qad",
]


def __getattr__(name):
    if name == "BaseQADTrainer":
        from .base import BaseQADTrainer

        return BaseQADTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
