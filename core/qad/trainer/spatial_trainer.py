"""Shared QAT calibration and checkpoint logic for YOLO spatial tasks."""

from copy import deepcopy

import modelopt.torch.quantization as mtq
import torch
from ultralytics.data import build_yolo_dataset
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOCAL_RANK, LOGGER
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

from .base_trainer import BaseQADTrainer


class SpatialQADTrainer(BaseQADTrainer):
    def setup_model(self):
        model, _ = load_checkpoint(self.model, fuse=False)
        if type(model) is not self.model_type or model.model[-1].end2end:
            raise ValueError(f"--weights must contain a standard Ultralytics {self.qad_args.task} model")
        if self.qad_args.fuse_before_quantization:
            model.fuse(verbose=False)

        self.model = model.to(self.device)
        self.apply_quantization(self.calibration_loader())

    def prepare_calib_images(self, batch):
        return batch["img"].to(self.device, non_blocking=True).float().div_(255)

    def calibration_loader(self):
        stride = max(int(self.model.stride.max()), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=stride, floor=stride, max_dim=1)

        calib_batch = self.batch_size // self.qad_world_size
        calib_args = deepcopy(self.args)
        calib_args.rect = False
        with torch_distributed_zero_first(LOCAL_RANK):
            dataset = build_yolo_dataset(
                calib_args, self.data["train"], calib_batch, self.data, mode="val", rect=False, stride=stride
            )

        generator = torch.Generator().manual_seed(self.qad_args.seed)
        sampler = self.calibration_sampler(dataset)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=calib_batch,
            shuffle=sampler is None,
            sampler=sampler,
            generator=generator,
            collate_fn=dataset.collate_fn,
            num_workers=min(self.args.workers, 4),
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
            constraints={"effective_bits": self.qad_args.effective_bits},
            quantization_formats=["INT8_DEFAULT_CFG"],
            data_loader=loader,
            forward_step=forward_step,
            forward_backward_step=score_step,
            disabled_layers=[f"model.{head_index}.dfl.*"],
            num_calib_steps=self.qad_args.calib_batches,
            num_score_steps=self.qad_args.score_batches,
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

    def validate(self):
        self.sync_ema_fixed_buffers()
        return super().validate()

    def save_model(self):
        self.sync_ema_fixed_buffers()
        self.save_qad_checkpoint(self.ema.ema)

    def final_eval(self):
        LOGGER.info(f"QAT weights and quantizer state saved as best.pt/last.pt under {self.wdir}")
