"""ModelOpt QAT entrypoint for the Ultralytics obb task."""

from ..common import run_spatial_trainer


def run_obb_qad(args, world_size, search_only, config_path):
    from ..trainer.obb_trainer import OBBQADTrainer

    return run_spatial_trainer(OBBQADTrainer, args, world_size, search_only, config_path)
