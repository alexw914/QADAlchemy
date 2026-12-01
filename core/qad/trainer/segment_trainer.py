"""Ultralytics segment trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.tasks import SegmentationModel

from .yolo_trainer import YOLOQADTrainer


class SegmentationQADTrainer(YOLOQADTrainer, SegmentationTrainer):
    model_type = SegmentationModel
