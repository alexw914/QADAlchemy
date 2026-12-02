"""ModelOpt QAT and FP32 teacher distillation entrypoint for the Ultralytics pose task."""

from ..common import run_yolo_trainer
from .yolo import setup_yolo_distillation


def _pose_kpt_kd(student_preds, teacher_preds, head, weight, norm):
    import torch.nn.functional as F

    s_kpt = student_preds["kpts"].transpose(1, 2).float()
    t_kpt = teacher_preds["kpts"].transpose(1, 2).float()
    kpt_num, kpt_dim = head.kpt_shape
    batch, anchors, _ = s_kpt.shape
    s_kpt = s_kpt.view(batch, anchors, kpt_num, kpt_dim)
    t_kpt = t_kpt.view(batch, anchors, kpt_num, kpt_dim)

    xy_err = (s_kpt[..., :2] - t_kpt[..., :2]).pow(2).mean(dim=(2, 3))
    kd_xy = (xy_err * weight).sum() / norm
    if kpt_dim < 3:
        return kd_xy

    s_vis, t_vis = s_kpt[..., 2], t_kpt[..., 2]
    t_vis_prob = t_vis.sigmoid()
    vis_kl = (
        F.binary_cross_entropy_with_logits(s_vis, t_vis_prob, reduction="none")
        - F.binary_cross_entropy_with_logits(t_vis, t_vis_prob, reduction="none")
    ).mean(2)
    kd_vis = (vis_kl * weight).sum() / norm
    return kd_xy + kd_vis


def setup_pose_distillation(trainer, args):
    setup_yolo_distillation(trainer, args, extra_name="kd_pose", extra_kd_fn=_pose_kpt_kd)


def run_pose_qad(args, world_size, search_only, config_path):
    from ..trainer.yolo_trainer import PoseQADTrainer

    return run_yolo_trainer(PoseQADTrainer, args, world_size, search_only, config_path, setup_pose_distillation)
