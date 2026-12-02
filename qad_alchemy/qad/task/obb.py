"""ModelOpt QAT and FP32 teacher distillation entrypoint for the Ultralytics obb task."""

from ..common import run_yolo_trainer
from .yolo import setup_yolo_distillation


def _obb_angle_kd(student_preds, teacher_preds, head, weight, norm):
    s_ang = student_preds["angle"].transpose(1, 2).float()
    t_ang = teacher_preds["angle"].transpose(1, 2).float()
    ang_err = (s_ang - t_ang).pow(2).mean(2)
    return (ang_err * weight).sum() / norm


def setup_obb_distillation(trainer, args):
    setup_yolo_distillation(trainer, args, extra_name="kd_angle", extra_kd_fn=_obb_angle_kd)


def run_obb_qad(args, world_size, search_only, config_path):
    from ..trainer.yolo_trainer import OBBQADTrainer

    return run_yolo_trainer(OBBQADTrainer, args, world_size, search_only, config_path, setup_obb_distillation)
