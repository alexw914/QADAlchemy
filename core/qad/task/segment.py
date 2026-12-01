"""ModelOpt QAT entrypoint for the Ultralytics segment task."""

from ..common import run_spatial_trainer


def run_segment_qad(args, world_size, search_only, config_path):
    from ..trainer.segment_trainer import SegmentationQADTrainer

    return run_spatial_trainer(SegmentationQADTrainer, args, world_size, search_only, config_path)
