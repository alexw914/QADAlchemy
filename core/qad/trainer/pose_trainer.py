"""Ultralytics pose trainer with ModelOpt QAT support."""

from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.tasks import PoseModel

from .spatial_trainer import SpatialQADTrainer


class PoseQADTrainer(SpatialQADTrainer, PoseTrainer):
    model_type = PoseModel
