"""Ultralytics obb trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.nn.tasks import OBBModel

from .yolo_trainer import YOLOQADTrainer


class OBBQADTrainer(YOLOQADTrainer, OBBTrainer):
    model_type = OBBModel
