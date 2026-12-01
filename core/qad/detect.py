"""Detection ModelOpt INT8 QAT training and FP32 teacher-alignment distillation."""

import json
from copy import deepcopy

from core.utils import ensure_env, install_dataloader_cleanup_fix

from .alignment import (
    alignment_fitness,
    alignment_stats,
    fit_logit_affine,
    fold_logit_affine,
    has_nontrivial_affine,
    match_detections,
)
from .common import build_qad_trainer_cfg


def setup_detect_distillation(trainer, args):
    """Replace the live student's loss with the teacher-alignment loss after EMA and DDP setup."""
    import torch
    import torch.nn.functional as F
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    student = unwrap_model(trainer.model)
    head = student.model[-1]
    teacher, _ = load_checkpoint(str(args.weights.resolve()), device=trainer.device, fuse=True)
    teacher.requires_grad_(False).eval()
    trainer.align_teacher = teacher

    features = {}

    def capture(key):
        def hook(_, inputs):
            features[key] = list(inputs[0])  # Detect mutates its input list in place
        return hook

    head.register_forward_pre_hook(capture("student"))
    teacher.model[-1].register_forward_pre_hook(capture("teacher"))

    reg_max, nc = head.reg_max, head.nc
    task_loss = student.loss
    trainer.loss_names = ("box_loss", "cls_loss", "dfl_loss", "kd_cls", "kd_dfl", "kd_feat")

    def flatten(maps):
        return torch.cat([m.flatten(2) for m in maps], 2).transpose(1, 2).float()

    def alignment_terms(student_maps, teacher_maps, student_feats, teacher_feats):
        s_box, s_cls = flatten(student_maps).split((4 * reg_max, nc), 2)
        t_box, t_cls = flatten(teacher_maps).split((4 * reg_max, nc), 2)
        t_prob = t_cls.sigmoid()

        weight = torch.maximum(t_prob, s_cls.detach().sigmoid()).amax(2)
        if args.kd_gamma != 1:
            weight = weight.pow(args.kd_gamma)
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
        return kd_cls, kd_dfl, kd_feat

    def loss_with_alignment(batch, preds=None):
        if not student.training:
            return task_loss(batch, preds)
        if preds is None:
            preds = student(batch["img"])
        student_feats = features.pop("student")
        with torch.no_grad():
            teacher_maps = teacher(batch["img"])[1]
        teacher_feats = features.pop("teacher")

        if args.task_weight > 0:
            task, task_items = task_loss(batch, preds)
        else:
            with torch.no_grad():
                task, task_items = task_loss(batch, [p.detach() for p in preds])

        kd_cls, kd_dfl, kd_feat = alignment_terms(preds, teacher_maps, student_feats, teacher_feats)
        batch_size = batch["img"].shape[0]
        kd = torch.stack((args.kd_cls * kd_cls, args.kd_dfl * kd_dfl, args.kd_feat * kd_feat)) * batch_size
        loss = torch.cat((task * args.task_weight, kd))
        items = torch.cat((task_items, torch.stack((kd_cls, kd_dfl, kd_feat)).detach()))
        return loss, items

    student.loss = loss_with_alignment
    LOGGER.info(
        f"Distilling detector from FP32 teacher {args.weights}: task={args.task_weight:g}, kd_cls={args.kd_cls:g}, "
        f"kd_dfl={args.kd_dfl:g}, kd_feat={args.kd_feat:g}, gamma={args.kd_gamma:g}, calib={args.calib_method}, "
        f"bn={args.bn}, lr0={args.lr0:g}, lrf={args.lrf:g}, warmup_epochs={args.warmup_epochs:g}"
    )


def run_detect_qad(args, world_size, search_only, config_path):
    ensure_env()
    install_dataloader_cleanup_fix()
    import modelopt.torch.quantization as mtq
    import numpy as np
    import torch
    import torch.distributed as dist
    from ultralytics.data import build_yolo_dataset
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint
    from ultralytics.utils import LOCAL_RANK, LOGGER
    from ultralytics.utils.checks import check_imgsz
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

    from .base import BaseQADTrainer

    class INT8QADTrainer(BaseQADTrainer, DetectionTrainer):
        qad_args = args
        qad_world_size = world_size
        qad_search_only = search_only
        qad_config_path = config_path
        align_teacher = None
        align_loader = None
        align_teacher_dets = None
        align_affine = None

        def setup_model(self):
            model, _ = load_checkpoint(self.model, fuse=False)
            if type(model) is not DetectionModel or model.model[-1].end2end:
                raise ValueError("--weights must contain a standard YOLO box detection model")
            if args.fuse_before_quantization:
                model.fuse(verbose=False)

            self.model = model.to(self.device)
            self.apply_quantization(self.calibration_loader())

        def prepare_calib_images(self, batch):
            return batch["img"].to(self.device, non_blocking=True).float().div_(255)

        def calibration_loader(self):
            stride = max(int(self.model.stride.max()), 32)
            self.args.imgsz = check_imgsz(self.args.imgsz, stride=stride, floor=stride, max_dim=1)

            calib_batch = self.batch_size // world_size
            calib_args = deepcopy(self.args)
            calib_args.rect = False
            with torch_distributed_zero_first(LOCAL_RANK):
                dataset = build_yolo_dataset(
                    calib_args, self.data["train"], calib_batch, self.data, mode="val", rect=False, stride=stride
                )

            generator = torch.Generator().manual_seed(args.seed)
            return torch.utils.data.DataLoader(
                dataset,
                batch_size=calib_batch,
                shuffle=True,
                generator=generator,
                collate_fn=dataset.collate_fn,
            )

        def fixed_quantization_config(self):
            head_index = len(self.model.model) - 1
            return self.build_fixed_quant_config(extra_rules=[
                {"quantizer_name": f"model.{head_index}.dfl.*", "enable": False},
                {"quantizer_name": f"model.{head_index}.*output_quantizer", "enable": False},
            ])

        def quantize_with_auto_search(self, loader):
            self.model.args = self.args
            self.model.criterion = None
            head_index = len(self.model.model) - 1

            def forward_step(model, batch):
                images = batch["img"].to(self.device).float().div_(255)
                return model(images)

            def score_step(model, batch):
                batch = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                loss, _ = model.loss(batch, preds=forward_step(model, batch))
                loss.sum().backward()

            self.model, search_state = mtq.auto_quantize(
                self.model.eval(),
                constraints={"effective_bits": args.effective_bits},
                quantization_formats=["INT8_DEFAULT_CFG"],
                data_loader=loader,
                forward_step=forward_step,
                forward_backward_step=score_step,
                disabled_layers=[f"model.{head_index}.dfl.*"],
                num_calib_steps=args.calib_batches,
                num_score_steps=args.score_batches,
                method="gradient",
                verbose=True,
            )
            self.save_auto_quantize_state(search_state)

        def sync_ema_fixed_buffers(self):
            """Copy fixed DFL projection and static quantizer amax buffers from student to EMA."""
            if not self.ema:
                return
            student = unwrap_model(self.model)
            with torch.no_grad():
                self.ema.ema.model[-1].dfl.load_state_dict(student.model[-1].dfl.state_dict())
            self.sync_ema_quantizers()

        def _ensure_align_loader(self):
            if self.align_loader is None:
                align_batch = max(self.batch_size // max(world_size, 1), 1)
                dataset = self.build_dataset(
                    self.data.get("val") or self.data.get("test"), mode="val", batch=align_batch
                )
                align_workers = 0 if args.align_batches else min(self.args.workers, 4)
                self.align_loader = torch.utils.data.DataLoader(
                    dataset,
                    batch_size=align_batch,
                    shuffle=False,
                    collate_fn=dataset.collate_fn,
                    num_workers=align_workers,
                    multiprocessing_context="spawn" if align_workers else None,
                    persistent_workers=align_workers > 0,
                    pin_memory=False,
                )

        @torch.no_grad()
        def _collect_alignment_triples(self, model):
            self._ensure_align_loader()
            was_training = model.training
            model.eval()
            nc = model.model[-1].nc
            cache_teacher = self.align_teacher_dets is None
            if cache_teacher:
                self.align_teacher_dets = []
            triples = []
            try:
                for index, batch in enumerate(self.align_loader):
                    if args.align_batches and index >= args.align_batches:
                        break
                    images = batch["img"].to(self.device, non_blocking=True).float().div_(255)
                    if cache_teacher:
                        teacher = [
                            det.cpu() for det in non_max_suppression(
                                self.align_teacher(images)[0],
                                conf_thres=args.align_min_score, iou_thres=args.align_nms_iou, nc=nc,
                            )
                        ]
                        self.align_teacher_dets.append(teacher)
                    else:
                        teacher = self.align_teacher_dets[index]
                    student = [
                        det.cpu() for det in non_max_suppression(
                            model(images)[0],
                            conf_thres=args.align_min_score, iou_thres=args.align_nms_iou, nc=nc,
                        )
                    ]
                    for t, s in zip(teacher, student, strict=True):
                        triples.extend(match_detections(t, s, args.align_match_iou))
            finally:
                model.train(was_training)

            if not triples:
                return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
            t_col, s_col, i_col, c_col = zip(*triples)
            return (
                np.asarray(t_col, dtype=np.float64),
                np.asarray(s_col, dtype=np.float64),
                np.asarray(i_col, dtype=np.float64),
                np.asarray(c_col, dtype=np.int64),
            )

        @torch.no_grad()
        def alignment_report(self, model):
            nc = model.model[-1].nc
            t_pair, s_pair, ious, cls_pair = self._collect_alignment_triples(model)
            raw = alignment_stats(t_pair, s_pair, ious, args.align_score)
            raw_fitness = alignment_fitness(raw)
            affine = ([1.0] * nc, [0.0] * nc)
            chosen = raw
            chosen_fitness = raw_fitness
            if args.logit_calibration:
                a_vec, b_vec = fit_logit_affine(t_pair, s_pair, cls_pair, nc, args.align_score)
                if has_nontrivial_affine(a_vec, b_vec):
                    folded = fold_logit_affine(deepcopy(model), a_vec, b_vec).to(self.device).eval()
                    try:
                        ft, fs, fi, _ = self._collect_alignment_triples(folded)
                    finally:
                        del folded
                    calibrated = alignment_stats(ft, fs, fi, args.align_score)
                    cal_fitness = alignment_fitness(calibrated)
                    if cal_fitness > raw_fitness:
                        affine, chosen, chosen_fitness = (a_vec, b_vec), calibrated, cal_fitness
            report = {f"align/{key}": value for key, value in chosen.items()}
            report.update({
                "align/raw_score_mae": raw["score_mae"],
                "align/raw_count_err": raw["count_err"],
                "align/logit_a": float(np.mean(affine[0])),
                "align/logit_b": float(np.mean(affine[1])),
            })
            return report, chosen_fitness, affine

        def validate(self):
            self.sync_ema_fixed_buffers()
            if not args.distill:
                return super().validate()

            if self.ema and world_size > 1:
                for buffer in self.ema.ema.buffers():
                    dist.broadcast(buffer, src=0)
            names, items = self.loss_names, self.loss_items
            self.loss_names, self.loss_items = names[:3], items[:3]
            try:
                metrics = self.validator(self)
            finally:
                self.loss_names, self.loss_items = names, items
            if metrics is None:
                return None, None
            metrics.pop("fitness", None)

            report, fitness, self.align_affine = self.alignment_report(self.ema.ema)
            LOGGER.info(
                f"Epoch {self.epoch + 1} alignment with FP32: "
                + ", ".join(f"{key[6:]}={value:.4g}" for key, value in report.items())
            )
            map50_95 = metrics.get("metrics/mAP50-95(B)")
            if args.min_map50_95 is not None and map50_95 is not None and map50_95 < args.min_map50_95:
                fitness -= 2.0
            if args.min_match_iou75 is not None and report["align/match_iou75"] < args.min_match_iou75:
                fitness -= 2.0
            metrics.update(report)
            if self.best_fitness is None or fitness > self.best_fitness:
                self.best_fitness = fitness
            return metrics, fitness

        def save_model(self):
            self.sync_ema_fixed_buffers()
            original = self.ema.ema
            nc = original.model[-1].nc
            a_vec, b_vec = self.align_affine if self.align_affine is not None else ([1.0] * nc, [0.0] * nc)
            fold = args.distill and args.logit_calibration and has_nontrivial_affine(a_vec, b_vec, tol=1e-6)
            model = fold_logit_affine(deepcopy(original), a_vec, b_vec) if fold else original
            self.save_qad_checkpoint(model)

            if args.distill:
                record = {
                    "epoch": self.epoch + 1,
                    "fitness": float(self.fitness),
                    "logit_affine_folded": {"a": a_vec, "b": b_vec} if fold else {"a": [1.0] * nc, "b": [0.0] * nc},
                    **{key: float(value) for key, value in self.metrics.items()},
                }
                text = json.dumps(record, indent=2)
                (self.wdir / "last_alignment.json").write_text(text)
                if self.best_fitness == self.fitness:
                    (self.wdir / "best_alignment.json").write_text(text)

        def final_eval(self):
            LOGGER.info(f"QAT weights and quantizer state saved as best.pt/last.pt under {self.wdir}")
            if args.distill:
                best = self.wdir / "best_alignment.json"
                if best.is_file():
                    LOGGER.info(f"Best alignment checkpoint summary ({best}):\n{best.read_text()}")

    trainer_cfg = build_qad_trainer_cfg(
        args,
        task="detect",
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
    )
    if args.fraction is not None:
        trainer_cfg["fraction"] = args.fraction

    try:
        trainer = INT8QADTrainer(overrides=trainer_cfg)
        if search_only:
            trainer.setup_model()
        else:
            if args.distill:
                trainer.add_callback("on_train_start", lambda t: setup_detect_distillation(t, args))
            trainer.train()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
