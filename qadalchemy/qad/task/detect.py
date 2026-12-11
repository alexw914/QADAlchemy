"""Detection ModelOpt INT8 QAT training and FP32 teacher-alignment distillation."""

from ..common import run_yolo_trainer
from .yolo import yolo_base_kd


def setup_detect_distillation(trainer, args):
    """Install the detector criterion after EMA and DDP setup."""
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    student = unwrap_model(trainer.model)
    head = student.model[-1]
    teacher, _ = load_checkpoint(
        str(args.weights.resolve()), device=trainer.device, fuse=True
    )
    teacher.requires_grad_(False).eval()
    trainer.align_teacher = teacher

    reg_max = head.reg_max
    task_loss = student.init_criterion()
    trainer.task_loss_names = ("box_loss", "cls_loss", "dfl_loss")
    trainer.loss_names = (*trainer.task_loss_names, "kd_cls", "kd_dfl", "kd_feat")

    def loss_with_alignment(preds, batch):
        if not student.training:
            return task_loss(preds, batch)
        with torch.no_grad():
            teacher_preds = teacher(batch["img"])[1]

        if args.task_weight > 0:
            task, task_items = task_loss(preds, batch)
        else:
            with torch.no_grad():
                task, task_items = task_loss(preds, batch)

        kd_cls, kd_dfl, kd_feat, _, _ = yolo_base_kd(
            preds, teacher_preds, reg_max, args.kd_gamma
        )
        batch_size = batch["img"].shape[0]
        kd = (
            torch.stack(
                (args.kd_cls * kd_cls, args.kd_dfl * kd_dfl, args.kd_feat * kd_feat)
            )
            * batch_size
        )
        loss = torch.cat((task * args.task_weight, kd))
        items = {
            **task_items,
            "kd_cls": kd_cls.detach(),
            "kd_dfl": kd_dfl.detach(),
            "kd_feat": kd_feat.detach(),
        }
        return loss, items

    student.criterion = loss_with_alignment
    LOGGER.info(
        f"Distilling detector from FP32 teacher {args.weights}: fmt={getattr(args, 'quant_format', 'int8')}, "
        f"task={args.task_weight:g}, kd_cls={args.kd_cls:g}, "
        f"kd_dfl={args.kd_dfl:g}, kd_feat={args.kd_feat:g}, gamma={args.kd_gamma:g}, calib={args.calib_method}, "
        f"bn={args.bn}, lr0={args.lr0:g}, lrf={args.lrf:g}, warmup_epochs={args.warmup_epochs:g}"
    )


def run_detect_qad(args, world_size):
    from ..trainer.yolo_trainer import DetectionQADTrainer

    return run_yolo_trainer(
        DetectionQADTrainer, args, world_size, setup_detect_distillation
    )
