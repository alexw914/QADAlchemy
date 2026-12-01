"""ModelOpt QAT entrypoint for the Ultralytics pose task."""

from ..common import run_spatial_trainer


def run_pose_qad(args, world_size, search_only, config_path):
    from ..trainer.pose_trainer import PoseQADTrainer

    return run_spatial_trainer(PoseQADTrainer, args, world_size, search_only, config_path)
