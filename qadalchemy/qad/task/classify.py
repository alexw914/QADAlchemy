"""Classification ModelOpt INT8 QAT training and FP32 teacher-alignment distillation."""

from ..common import run_trainer


def normalize_class_names(names, nc):
    if isinstance(names, (list, tuple)):
        mapping = {index: str(name) for index, name in enumerate(names)}
    elif isinstance(names, dict):
        mapping = {int(index): str(name) for index, name in names.items()}
    else:
        raise ValueError(
            f"Unsupported class names mapping type: {type(names).__name__}"
        )
    if set(mapping) != set(range(nc)):
        raise ValueError(
            f"Class names indices {sorted(mapping)} do not match expected 0..{nc - 1}"
        )
    return mapping


def setup_classify_distillation(trainer, args):
    """Install the classifier criterion after EMA and DDP setup."""
    import torch
    import torch.nn.functional as F
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    student = unwrap_model(trainer.model)
    teacher, _ = load_checkpoint(
        str(args.weights.resolve()), device=trainer.device, fuse=False
    )
    teacher.requires_grad_(False).eval()

    def capture(_, inputs, logits):
        logits.qad_features = inputs[0]

    student.model[-1].linear.register_forward_hook(capture)
    teacher.model[-1].linear.register_forward_hook(capture)

    task_loss = student.init_criterion()
    temperature = args.kd_temperature
    trainer.loss_names = ("loss", "kd_cls", "kd_feat")

    def loss_with_distillation(preds, batch):
        if not student.training:
            return task_loss(preds, batch)
        with torch.no_grad():
            teacher_out = teacher(batch["img"])
            teacher_logits = (
                teacher_out[1] if isinstance(teacher_out, tuple) else teacher_out
            )

        student_logits = preds[1] if isinstance(preds, tuple) else preds
        if args.task_weight > 0:
            gt_loss, gt_items = task_loss(student_logits, batch)
        else:
            with torch.no_grad():
                gt_loss, gt_items = task_loss(student_logits, batch)

        s_log_prob = F.log_softmax(student_logits.float() / temperature, dim=1)
        t_prob = F.softmax(teacher_logits.float() / temperature, dim=1)
        kd_cls = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (temperature**2)

        s_f = student_logits.qad_features.float()
        t_f = teacher_logits.qad_features.float()
        kd_feat = (s_f - t_f).pow(2).mean() / t_f.pow(2).mean().clamp_min(1e-6)

        loss = torch.stack(
            (
                gt_loss * args.task_weight,
                kd_cls * args.kd_cls,
                kd_feat * args.kd_feat,
            )
        )
        items = {**gt_items, "kd_cls": kd_cls.detach(), "kd_feat": kd_feat.detach()}
        return loss, items

    student.criterion = loss_with_distillation
    LOGGER.info(
        f"Distilling classifier from FP32 teacher {args.weights}: fmt={getattr(args, 'quant_format', 'int8')}, "
        f"task={args.task_weight:g}, "
        f"kd_cls={args.kd_cls:g}, kd_feat={args.kd_feat:g}, T={temperature:g}, "
        f"calib={args.calib_method}, bn={args.bn}, lr0={args.lr0:g}, lrf={args.lrf:g}, "
        f"warmup_epochs={args.warmup_epochs:g}, strong_aug={args.keep_strong_aug}"
    )


def run_classify_qad(args, world_size):
    from ..trainer.classify_trainer import ClassificationQADTrainer

    overrides = {} if args.keep_strong_aug else {"auto_augment": None, "erasing": 0.0}
    run_trainer(
        ClassificationQADTrainer,
        args,
        world_size,
        setup_classify_distillation,
        **overrides,
    )
