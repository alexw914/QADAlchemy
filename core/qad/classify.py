"""Classification ModelOpt INT8 QAT training and FP32 teacher-alignment distillation."""

from core.utils import ensure_env, install_dataloader_cleanup_fix

from .common import build_qad_trainer_cfg


def normalize_class_names(names, nc):
    if isinstance(names, (list, tuple)):
        mapping = {index: str(name) for index, name in enumerate(names)}
    elif isinstance(names, dict):
        mapping = {int(index): str(name) for index, name in names.items()}
    else:
        raise ValueError(f"Unsupported class names mapping type: {type(names).__name__}")
    if set(mapping) != set(range(nc)):
        raise ValueError(f"Class names indices {sorted(mapping)} do not match expected 0..{nc - 1}")
    return mapping


def setup_classify_distillation(trainer, args):
    """Replace the live student's loss with teacher-alignment distillation after EMA and DDP setup."""
    import torch
    import torch.nn.functional as F
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    student = unwrap_model(trainer.model)
    teacher, _ = load_checkpoint(str(args.weights.resolve()), device=trainer.device, fuse=False)
    teacher.requires_grad_(False).eval()

    features = {}

    def capture(key):
        def hook(_, inputs):
            features[key] = inputs[0]
        return hook

    student.model[-1].linear.register_forward_pre_hook(capture("student"))
    teacher.model[-1].linear.register_forward_pre_hook(capture("teacher"))

    task_loss = student.loss
    temperature = args.kd_temperature
    trainer.loss_names = ("gt_loss", "kd_cls", "kd_feat")

    def loss_with_distillation(batch, preds=None):
        if not student.training:
            return task_loss(batch, preds)
        if preds is None:
            preds = student(batch["img"])
        student_feat = features.pop("student")
        with torch.no_grad():
            teacher_out = teacher(batch["img"])
            teacher_logits = teacher_out[1] if isinstance(teacher_out, tuple) else teacher_out
        teacher_feat = features.pop("teacher")

        student_logits = preds[1] if isinstance(preds, tuple) else preds
        if args.task_weight > 0:
            gt_loss, gt_item = task_loss(batch, student_logits)
        else:
            with torch.no_grad():
                gt_loss, gt_item = task_loss(batch, student_logits.detach())

        s_log_prob = F.log_softmax(student_logits.float() / temperature, dim=1)
        t_prob = F.softmax(teacher_logits.float() / temperature, dim=1)
        kd_cls = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (temperature ** 2)

        s_f = student_feat.float()
        t_f = teacher_feat.float()
        kd_feat = (s_f - t_f).pow(2).mean() / t_f.pow(2).mean().clamp_min(1e-6)

        loss = torch.stack((
            gt_loss * args.task_weight,
            kd_cls * args.kd_cls,
            kd_feat * args.kd_feat,
        ))
        items = torch.stack((gt_item.detach(), kd_cls.detach(), kd_feat.detach()))
        return loss, items

    student.loss = loss_with_distillation
    LOGGER.info(
        f"Distilling classifier from FP32 teacher {args.weights}: task={args.task_weight:g}, "
        f"kd_cls={args.kd_cls:g}, kd_feat={args.kd_feat:g}, T={temperature:g}, "
        f"calib={args.calib_method}, bn={args.bn}, lr0={args.lr0:g}, lrf={args.lrf:g}, "
        f"warmup_epochs={args.warmup_epochs:g}, strong_aug={args.keep_strong_aug}"
    )


def run_classify_qad(args, world_size, search_only, config_path):
    ensure_env()
    install_dataloader_cleanup_fix()
    import modelopt.torch.quantization as mtq
    import torch
    from ultralytics.models.yolo.classify import ClassificationTrainer
    from ultralytics.nn.tasks import ClassificationModel, load_checkpoint
    from ultralytics.utils import LOCAL_RANK, LOGGER
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    from .base import BaseQADTrainer

    class INT8QADTrainer(BaseQADTrainer, ClassificationTrainer):
        qad_args = args
        qad_world_size = world_size
        qad_search_only = search_only
        qad_config_path = config_path

        def label_loss_items(self, loss_items=None, prefix="train"):
            keys = [f"{prefix}/{x}" for x in self.loss_names]
            if loss_items is None:
                return keys
            values = [round(float(x), 5) for x in loss_items.reshape(-1)]
            return dict(zip(keys, values))

        def setup_model(self):
            model, _ = load_checkpoint(self.model, fuse=False)
            if not isinstance(model, ClassificationModel):
                raise ValueError("--weights must contain an Ultralytics classification model")

            nc = self.data["nc"]
            if model.model[-1].linear.out_features != nc:
                raise ValueError("Checkpoint classifier output count must match the dataset class count")

            model_yaml = getattr(model, "yaml", None)
            if not isinstance(model_yaml, dict) or not {"backbone", "head"} <= model_yaml.keys():
                raise ValueError("Checkpoint must contain model.yaml with backbone and head for QAT export")

            ckpt_names = normalize_class_names(getattr(model, "names", None), nc)
            data_names = normalize_class_names(self.data["names"], nc)
            for idx in range(nc):
                if ckpt_names[idx] != data_names[idx]:
                    raise ValueError(
                        f"Class name mismatch at index {idx}: "
                        f"checkpoint has {ckpt_names[idx]!r}, dataset has {data_names[idx]!r}"
                    )

            if args.fuse_before_quantization:
                model.fuse(verbose=False)

            self.model = model.to(self.device)
            self.apply_quantization(self.calibration_loader())

        def prepare_calib_images(self, batch):
            return batch["img"].to(self.device, non_blocking=True)

        def calibration_loader(self):
            # Calibrate with normalized classification crops from the training split.
            with torch_distributed_zero_first(LOCAL_RANK):
                dataset = self.build_dataset(self.data["train"], mode="val")

            calib_batch = self.batch_size // world_size
            needed_batches = max(args.calib_batches, args.score_batches) if args.strategy == "auto" else args.calib_batches
            total_samples = min(len(dataset), needed_batches * calib_batch)
            generator = torch.Generator().manual_seed(args.seed)
            indices = torch.randperm(len(dataset), generator=generator)[:total_samples].tolist()
            subset = torch.utils.data.Subset(dataset, indices)
            calib_workers = min(self.args.workers, 4)
            return torch.utils.data.DataLoader(
                subset,
                batch_size=calib_batch,
                shuffle=False,
                num_workers=calib_workers,
                multiprocessing_context="spawn" if calib_workers else None,
                persistent_workers=calib_workers > 0,
                pin_memory=False,
            )

        def fixed_quantization_config(self):
            return self.build_fixed_quant_config()

        def quantize_with_auto_search(self, loader):
            def forward_step(model, batch):
                return model(batch["img"].to(self.device))

            def score_step(model, batch):
                labels = batch["cls"].to(self.device)
                loss, _ = model.loss({"cls": labels}, preds=forward_step(model, batch))
                loss.backward()

            self.model, search_state = mtq.auto_quantize(
                self.model.eval(),
                constraints={"effective_bits": args.effective_bits},
                quantization_formats=["INT8_DEFAULT_CFG"],
                data_loader=loader,
                forward_step=forward_step,
                forward_backward_step=score_step,
                num_calib_steps=args.calib_batches,
                num_score_steps=args.score_batches,
                method="gradient",
                verbose=True,
            )
            self.save_auto_quantize_state(search_state)

        def validate(self):
            self.sync_ema_quantizers()
            if not args.distill:
                return super().validate()
            names, items = self.loss_names, self.loss_items
            self.loss_names = names[:1]
            self.loss_items = items[0] if items.ndim else items
            try:
                return super().validate()
            finally:
                self.loss_names, self.loss_items = names, items

        def save_model(self):
            self.sync_ema_quantizers()
            self.save_qad_checkpoint(self.ema.ema, extra_payload={"model_task": "classify"})

        def final_eval(self):
            LOGGER.info(f"QAT weights and quantizer state saved as best.pt/last.pt under {self.wdir}")

    trainer_cfg = build_qad_trainer_cfg(args, task="classify")
    if not args.keep_strong_aug:
        trainer_cfg.update(auto_augment=None, erasing=0.0)

    try:
        trainer = INT8QADTrainer(overrides=trainer_cfg)
        if search_only:
            trainer.setup_model()
        else:
            if args.distill:
                trainer.add_callback("on_train_start", lambda t: setup_classify_distillation(t, args))
            trainer.train()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
