"""Shared FP32 teacher-alignment distillation helpers for YOLO tasks."""


def yolo_base_kd(student_preds, teacher_preds, reg_max, kd_gamma):
    """Compute foreground-weighted cls KL, DFL KL, and relative neck feature MSE."""
    import torch
    import torch.nn.functional as F

    s_box, t_box = (
        preds["boxes"].transpose(1, 2).float()
        for preds in (student_preds, teacher_preds)
    )
    s_cls, t_cls = (
        preds["scores"].transpose(1, 2).float()
        for preds in (student_preds, teacher_preds)
    )
    student_feats, teacher_feats = student_preds["feats"], teacher_preds["feats"]
    t_prob = t_cls.sigmoid()

    weight = torch.maximum(t_prob, s_cls.detach().sigmoid()).amax(2)
    if kd_gamma != 1:
        weight = weight.pow(kd_gamma)
    norm = weight.sum().clamp_min(1.0)

    cls_kl = (
        F.binary_cross_entropy_with_logits(s_cls, t_prob, reduction="none")
        - F.binary_cross_entropy_with_logits(t_cls, t_prob, reduction="none")
    ).sum(2)
    kd_cls = (cls_kl * weight).sum() / norm

    batch, anchors, _ = s_box.shape
    s_log = s_box.view(batch, anchors, 4, reg_max).log_softmax(3)
    t_log = t_box.view(batch, anchors, 4, reg_max).log_softmax(3)
    dfl_kl = (t_log.exp() * (t_log - s_log)).sum(3).mean(2)
    kd_dfl = (dfl_kl * weight).sum() / norm

    kd_feat = sum(
        (s.float() - t.float()).pow(2).mean() / t.float().pow(2).mean().clamp_min(1e-6)
        for s, t in zip(student_feats, teacher_feats, strict=True)
    ) / len(teacher_feats)
    return kd_cls, kd_dfl, kd_feat, weight, norm


def setup_yolo_distillation(trainer, args, *, extra_name, extra_kd_fn):
    """Install a task-aware FP32 teacher distillation criterion after EMA and DDP setup."""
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
    trainer.task_loss_names = tuple(task_loss.loss_names)
    trainer.loss_names = (
        *trainer.task_loss_names,
        "kd_cls",
        "kd_dfl",
        "kd_feat",
        extra_name,
    )

    def loss_with_distillation(preds, batch):
        if not student.training:
            return task_loss(preds, batch)
        with torch.no_grad():
            teacher_preds = teacher(batch["img"])[1]

        if args.task_weight > 0:
            task, task_items = task_loss(preds, batch)
        else:
            with torch.no_grad():
                task, task_items = task_loss(preds, batch)

        kd_cls, kd_dfl, kd_feat, weight, norm = yolo_base_kd(
            preds, teacher_preds, reg_max, args.kd_gamma
        )
        kd_extra = extra_kd_fn(preds, teacher_preds, head, weight, norm)
        batch_size = batch["img"].shape[0]
        kd = (
            torch.stack(
                (
                    args.kd_cls * kd_cls,
                    args.kd_dfl * kd_dfl,
                    args.kd_feat * kd_feat,
                    args.kd_task * kd_extra,
                )
            )
            * batch_size
        )
        loss = torch.cat((task * args.task_weight, kd))
        items = {
            **task_items,
            "kd_cls": kd_cls.detach(),
            "kd_dfl": kd_dfl.detach(),
            "kd_feat": kd_feat.detach(),
            extra_name: kd_extra.detach(),
        }
        return loss, items

    student.criterion = loss_with_distillation
    LOGGER.info(
        f"Distilling {args.task} model from FP32 teacher {args.weights}: fmt={getattr(args, 'quant_format', 'int8')}, "
        f"task={args.task_weight:g}, "
        f"kd_cls={args.kd_cls:g}, kd_dfl={args.kd_dfl:g}, kd_feat={args.kd_feat:g}, "
        f"{extra_name}={args.kd_task:g}, gamma={args.kd_gamma:g}, calib={args.calib_method}, "
        f"bn={args.bn}, lr0={args.lr0:g}, lrf={args.lrf:g}, warmup_epochs={args.warmup_epochs:g}"
    )
