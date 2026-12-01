"""ModelOpt QAT and FP32 teacher distillation entrypoint for the Ultralytics segment task."""

from ..common import run_yolo_trainer
from .yolo import setup_yolo_distillation


def _segment_mask_kd(student_preds, teacher_preds, head, weight, norm):
    s_mc = student_preds["mask_coefficient"].transpose(1, 2).float()
    t_mc = teacher_preds["mask_coefficient"].transpose(1, 2).float()
    kd_mc = ((s_mc - t_mc).pow(2).mean(2) * weight).sum() / norm

    s_proto = student_preds["proto"].float()
    t_proto = teacher_preds["proto"].float()
    kd_proto = (s_proto - t_proto).pow(2).mean() / t_proto.pow(2).mean().clamp_min(1e-6)
    return kd_mc + kd_proto


def setup_segment_distillation(trainer, args):
    setup_yolo_distillation(trainer, args, extra_name="kd_seg", extra_kd_fn=_segment_mask_kd)


def run_segment_qad(args, world_size, search_only, config_path):
    from ..trainer.segment_trainer import SegmentationQADTrainer

    return run_yolo_trainer(
        SegmentationQADTrainer, args, world_size, search_only, config_path, setup_segment_distillation,
    )
