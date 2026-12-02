"""Core QAD public entrypoints and task dispatch."""

from .task.classify import run_classify_qad
from .common import dispatch_qad_main
from .task.detect import run_detect_qad
from .task.obb import run_obb_qad
from .task.pose import run_pose_qad
from .task.segment import run_segment_qad

QAD_RUNNERS = {
    "detect": run_detect_qad,
    "classify": run_classify_qad,
    "obb": run_obb_qad,
    "segment": run_segment_qad,
    "pose": run_pose_qad,
}

__all__ = [
    "BaseQADTrainer",
    "QAD_RUNNERS",
    "dispatch_qad_main",
    "run_classify_qad",
    "run_detect_qad",
    "run_obb_qad",
    "run_pose_qad",
    "run_segment_qad",
    "run_training",
]


def run_training(args, world_size, search_only, config_path):
    runner = QAD_RUNNERS.get(args.task)
    if runner is None:
        raise ValueError(f"unsupported QAD task: {args.task}")
    return runner(args, world_size, search_only, config_path)


def __getattr__(name):
    if name == "BaseQADTrainer":
        from .trainer.base_trainer import BaseQADTrainer

        return BaseQADTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
