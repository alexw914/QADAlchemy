"""Ultralytics detect trainer with ModelOpt QAD support."""

import json
from copy import deepcopy

import numpy as np
import torch
import torch.distributed as dist
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.nms import non_max_suppression

from ..task.detect_alignment import (
    alignment_fitness,
    alignment_stats,
    fit_logit_affine,
    fold_logit_affine,
    has_nontrivial_affine,
    match_detections,
)
from .spatial_trainer import SpatialQADTrainer


class DetectionQADTrainer(SpatialQADTrainer, DetectionTrainer):
    model_type = DetectionModel

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.align_teacher = None
        self.align_loader = None
        self.align_teacher_dets = None
        self.align_affine = None
        self.alignment_eligible = False
        self.best_alignment = None

    def _ensure_align_loader(self):
        if self.align_loader is None:
            align_batch = max(self.batch_size // max(self.qad_world_size, 1), 1)
            dataset = self.build_dataset(
                self.data.get("val") or self.data.get("test"), mode="val", batch=align_batch
            )
            align_workers = 0 if self.qad_args.align_batches else min(self.args.workers, 4)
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
                if self.qad_args.align_batches and index >= self.qad_args.align_batches:
                    break
                images = batch["img"].to(self.device, non_blocking=True).float().div_(255)
                if cache_teacher:
                    teacher = [
                        det.cpu() for det in non_max_suppression(
                            self.align_teacher(images)[0],
                            conf_thres=self.qad_args.align_min_score, iou_thres=self.qad_args.align_nms_iou, nc=nc,
                        )
                    ]
                    self.align_teacher_dets.append(teacher)
                else:
                    teacher = self.align_teacher_dets[index]
                student = [
                    det.cpu() for det in non_max_suppression(
                        model(images)[0],
                        conf_thres=self.qad_args.align_min_score, iou_thres=self.qad_args.align_nms_iou, nc=nc,
                    )
                ]
                for t, s in zip(teacher, student, strict=True):
                    triples.extend(match_detections(t, s, self.qad_args.align_match_iou))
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
        raw = alignment_stats(t_pair, s_pair, ious, self.qad_args.align_score)
        raw_fitness = alignment_fitness(raw)
        affine = ([1.0] * nc, [0.0] * nc)
        chosen = raw
        chosen_fitness = raw_fitness
        if self.qad_args.logit_calibration:
            a_vec, b_vec = fit_logit_affine(t_pair, s_pair, cls_pair, nc, self.qad_args.align_score)
            if has_nontrivial_affine(a_vec, b_vec):
                folded = fold_logit_affine(deepcopy(model), a_vec, b_vec).to(self.device).eval()
                try:
                    ft, fs, fi, _ = self._collect_alignment_triples(folded)
                finally:
                    del folded
                calibrated = alignment_stats(ft, fs, fi, self.qad_args.align_score)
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
        if not self.qad_args.distill:
            return super().validate()
        self.sync_ema_fixed_buffers()

        if self.ema and self.qad_world_size > 1:
            for buffer in self.ema.ema.buffers():
                dist.broadcast(buffer, src=0)
        names, items = self.loss_names, self.loss_items
        self.loss_names = names[:3]
        self.loss_items = {key: items[key] for key in self.loss_names}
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
        min_map = self.qad_args.min_map50_95
        min_iou = self.qad_args.min_match_iou75
        self.alignment_eligible = (
            (min_map is None or (map50_95 is not None and map50_95 >= min_map))
            and (min_iou is None or report["align/match_iou75"] >= min_iou)
        )
        report["align/eligible"] = float(self.alignment_eligible)
        metrics.update(report)
        if self.best_fitness is None or fitness > self.best_fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def save_model(self):
        self.sync_ema_fixed_buffers()
        original = self.ema.ema
        nc = original.model[-1].nc
        a_vec, b_vec = self.align_affine if self.align_affine is not None else ([1.0] * nc, [0.0] * nc)
        fold = self.qad_args.distill and self.qad_args.logit_calibration and has_nontrivial_affine(a_vec, b_vec, tol=1e-6)
        model = fold_logit_affine(deepcopy(original), a_vec, b_vec) if fold else original
        is_best = None
        if self.qad_args.distill:
            candidate = (self.alignment_eligible, self.fitness)
            is_best = self.best_alignment is None or candidate >= self.best_alignment
            if is_best:
                self.best_alignment = candidate
        self.save_qad_checkpoint(model, logit_affine=(a_vec, b_vec) if fold else None, is_best=is_best)

        if self.qad_args.distill:
            record = {
                "epoch": self.epoch + 1,
                "fitness": float(self.fitness),
                "logit_affine_folded": {"a": a_vec, "b": b_vec} if fold else {"a": [1.0] * nc, "b": [0.0] * nc},
                **{key: float(value) for key, value in self.metrics.items()},
            }
            text = json.dumps(record, indent=2)
            (self.wdir / "last_alignment.json").write_text(text)
            if is_best:
                (self.wdir / "best_alignment.json").write_text(text)

    def final_eval(self):
        LOGGER.info(f"QAT weights and quantizer state saved as best.pt/last.pt under {self.wdir}")
        if self.qad_args.distill:
            best = self.wdir / "best_alignment.json"
            if best.is_file():
                LOGGER.info(f"Best alignment checkpoint summary ({best}):\n{best.read_text()}")
