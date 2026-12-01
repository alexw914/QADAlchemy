"""Ultralytics obb trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.nn.tasks import OBBModel

from .spatial_trainer import SpatialQADTrainer


class OBBQADTrainer(SpatialQADTrainer, OBBTrainer):
    model_type = OBBModel
