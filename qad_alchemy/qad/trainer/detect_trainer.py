"""Ultralytics detect trainer with ModelOpt QAD support."""

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from .yolo_trainer import YOLOQADTrainer


class DetectionQADTrainer(YOLOQADTrainer, DetectionTrainer):
    model_type = DetectionModel
