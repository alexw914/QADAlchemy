"""Ultralytics classify trainer with ModelOpt QAD support."""

import modelopt.torch.quantization as mtq
import torch
from ultralytics.models.yolo.classify import ClassificationTrainer
from ultralytics.nn.tasks import ClassificationModel, load_checkpoint
from ultralytics.utils import LOCAL_RANK, LOGGER
from ultralytics.utils.torch_utils import torch_distributed_zero_first

from ..task.classify import normalize_class_names
from .base_trainer import BaseQADTrainer


class ClassificationQADTrainer(BaseQADTrainer, ClassificationTrainer):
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

        if self.qad_args.fuse_before_quantization:
            model.fuse(verbose=False)

        self.model = model.to(self.device)
        self.apply_quantization(self.calibration_loader())

    def prepare_calib_images(self, batch):
        return batch["img"].to(self.device, non_blocking=True)

    def calibration_loader(self):
        # Calibrate with normalized classification crops from the training split.
        with torch_distributed_zero_first(LOCAL_RANK):
            dataset = self.build_dataset(self.data["train"], mode="val")

        calib_batch = self.batch_size // self.qad_world_size
        needed_batches = max(self.qad_args.calib_batches, self.qad_args.score_batches) if self.qad_args.strategy == "auto" else self.qad_args.calib_batches
        total_samples = min(len(dataset), needed_batches * calib_batch * self.qad_world_size)
        generator = torch.Generator().manual_seed(self.qad_args.seed)
        indices = torch.randperm(len(dataset), generator=generator)[:total_samples].tolist()
        subset = torch.utils.data.Subset(dataset, indices)
        calib_workers = min(self.args.workers, 4)
        return torch.utils.data.DataLoader(
            subset,
            batch_size=calib_batch,
            shuffle=False,
            sampler=self.calibration_sampler(subset),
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

        format_name, _ = self.modelopt_format_config()
        self.model, search_state = mtq.auto_quantize(
            self.model.eval(),
            constraints={"effective_bits": self.qad_args.effective_bits},
            quantization_formats=[format_name],
            data_loader=loader,
            forward_step=forward_step,
            forward_backward_step=score_step,
            num_calib_steps=self.qad_args.calib_batches,
            num_score_steps=self.qad_args.score_batches,
            method="gradient",
            verbose=True,
        )
        self.save_auto_quantize_state(search_state)

    def validate(self):
        self.sync_ema_quantizers()
        if not self.qad_args.distill:
            return super().validate()
        names, items = self.loss_names, self.loss_items
        self.loss_names = names[:1]
        self.loss_items = {"loss": items["loss"]}
        try:
            return super().validate()
        finally:
            self.loss_names, self.loss_items = names, items

    def save_model(self):
        self.sync_ema_quantizers()
        self.save_qad_checkpoint(self.ema.ema)

    def final_eval(self):
        LOGGER.info(f"QAT weights and quantizer state saved as best.pt/last.pt under {self.wdir}")
