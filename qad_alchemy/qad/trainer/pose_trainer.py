"""Ultralytics pose trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.tasks import PoseModel

from .yolo_trainer import YOLOQADTrainer


class PoseQADTrainer(YOLOQADTrainer, PoseTrainer):
    model_type = PoseModel
