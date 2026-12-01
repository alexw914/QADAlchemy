"""Shared ModelOpt INT8 QAT base trainer for detection and classification."""

from copy import deepcopy
from itertools import islice

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import numpy as np
import torch
import torch.distributed as dist
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model


class BaseQADTrainer:
    """Mixin carrying shared ModelOpt calibration, EMA sync, NaN guard, and checkpoint saving."""

    qad_args = None
    qad_world_size = 1
    qad_search_only = False
    qad_config_path = None

    def apply_quantization(self, loader):
        if self.qad_args.strategy != "auto":
            self.quantize_with_config(self.fixed_quantization_config(), loader)
        elif self.qad_search_only or not self.qad_config_path:
            self.quantize_with_auto_search(loader)
        else:
            config = torch.load(self.qad_config_path, map_location="cpu", weights_only=True)
            self.quantize_with_config(config, loader)

        LOGGER.info("Quantization summary after applying the selected QAT strategy:")
        mtq.print_quant_summary(self.model)

    def build_fixed_quant_config(self, extra_rules=()):
        config = deepcopy(mtq.INT8_DEFAULT_CFG)
        if self.qad_args.strategy == "backbone":
            model_layer_count = len(self.model.model)
            backbone_boundary = len(self.model.yaml["backbone"])
            if not 0 < backbone_boundary < model_layer_count:
                raise ValueError(
                    f"Invalid backbone boundary {backbone_boundary} for {model_layer_count} top-level layers"
                )
            config["quant_cfg"].extend(
                {"quantizer_name": f"model.{index}.*", "enable": False}
                for index in range(backbone_boundary, model_layer_count)
            )
        if extra_rules:
            config["quant_cfg"].extend(extra_rules)
        return config

    def calibration_forward(self, model, loader, stage="max"):
        model.eval()
        total = min(len(loader), self.qad_args.calib_batches)
        step = max(total // 4, 1)
        count = 0
        for batch in islice(loader, self.qad_args.calib_batches):
            model(self.prepare_calib_images(batch))
            count += 1
            if RANK in {-1, 0} and (count % step == 0 or count == total):
                LOGGER.info(f"Calibration [{stage}] {count}/{total} batches")
        if not count:
            raise RuntimeError("Calibration dataloader produced no batches")
        return count

    def quantize_with_config(self, config, loader):
        @torch.no_grad()
        def forward_loop(calibration_model):
            count = self.calibration_forward(calibration_model, loader, stage="max")
            LOGGER.info(f"ModelOpt calibrated on {count} training batches")

        method = "mse" if self.qad_args.calib_method == "mse" else "max"
        config["algorithm"] = {"method": method, "distributed_sync": self.qad_world_size > 1}
        self.model = mtq.quantize(self.model.eval(), config, forward_loop=forward_loop)

    def save_auto_quantize_state(self, search_state):
        self.model.zero_grad(set_to_none=True)
        self.model.criterion = None
        self.save_dir.mkdir(parents=True, exist_ok=True)
        report = self.save_dir / "auto_quantize_search.pt"
        torch.save(search_state, report)
        LOGGER.info(f"Saved AutoQuantize search results to {report}")
        if self.qad_search_only:
            config = mtq.get_auto_quantize_config(search_state)
            torch.save(config, self.qad_config_path)

    def _model_train(self):
        super()._model_train()
        if self.qad_args.bn == "frozen":
            for module in self.model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

    def sync_ema_quantizers(self):
        """Copy static TensorQuantizer amax buffers from student to EMA."""
        if not self.ema:
            return
        student = unwrap_model(self.model)
        ema = self.ema.ema
        with torch.no_grad():
            student_modules = dict(student.named_modules())
            for name, ema_module in ema.named_modules():
                if not isinstance(ema_module, TensorQuantizer):
                    continue
                ema_amax = ema_module._buffers.get("_amax")
                student_amax = student_modules[name]._buffers.get("_amax")
                if ema_amax is not None and student_amax is not None:
                    ema_amax.copy_(student_amax)

    def _handle_nan_recovery(self, epoch):
        loss_nan = self.loss is not None and not self.loss.isfinite()
        fitness_nan = self.fitness is not None and not np.isfinite(self.fitness)
        fitness_collapse = bool(self.best_fitness and self.best_fitness > 0 and self.fitness == 0)
        corrupted = RANK in {-1, 0} and (loss_nan or fitness_nan or fitness_collapse)
        reason = "Loss NaN/Inf" if loss_nan else "Fitness NaN/Inf" if fitness_nan else "Fitness collapse"
        if RANK != -1:
            broadcast_list = [corrupted if RANK == 0 else None]
            dist.broadcast_object_list(broadcast_list, 0)
            corrupted = broadcast_list[0]
        if not corrupted:
            return False
        raise RuntimeError(
            f"QAT training aborted at epoch {epoch + 1} due to {reason}; "
            f"preserving previous checkpoints under {self.wdir}"
        )

    def save_qad_checkpoint(self, model, extra_payload=None):
        self.wdir.mkdir(parents=True, exist_ok=True)
        paths = [self.wdir / "last.pt"]
        if self.best_fitness == self.fitness:
            paths.append(self.wdir / "best.pt")

        checkpoint = {
            "modelopt_state": mto.modelopt_state(model),
            "model_state_dict": model.state_dict(),
            "model_yaml": model.yaml,
            "model_channels": self.data["channels"],
            "model_names": model.names,
            "model_fused": bool(self.qad_args.fuse_before_quantization),
        }
        if extra_payload:
            checkpoint.update(extra_payload)

        for path in paths:
            temporary = path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
