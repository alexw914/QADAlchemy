"""Ultralytics segment trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.tasks import SegmentationModel

from .spatial_trainer import SpatialQADTrainer


class SegmentationQADTrainer(SpatialQADTrainer, SegmentationTrainer):
    model_type = SegmentationModel
