"""Shared ModelOpt INT8 QAT base trainer for Ultralytics vision tasks."""

from copy import deepcopy
from importlib.metadata import version
from itertools import islice

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import numpy as np
import torch
import torch.distributed as dist
import ultralytics
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model

from qadalchemy.utils.checkpoint import QAD_SCHEMA_VERSION
from qadalchemy.utils import QUANT_FORMAT_CONFIGS, parse_imgsz


class QADMixin:
    """Mixin carrying shared ModelOpt calibration, EMA sync, NaN guard, and checkpoint saving."""

    def __init__(self, *, qad_args, world_size, **kwargs):
        self.qad_args = qad_args
        self.qad_world_size = world_size
        super().__init__(**kwargs)

    def modelopt_format_config(self):
        config_name = QUANT_FORMAT_CONFIGS[self.qad_args.quant_format]
        return config_name, deepcopy(getattr(mtq, config_name))

    def calibration_sampler(self, dataset):
        if self.qad_world_size > 1 and dist.is_initialized():
            return torch.utils.data.DistributedSampler(
                dataset, shuffle=True, seed=self.qad_args.seed
            )
        return None

    def apply_quantization(self, loader):
        self.quantize_with_config(self.quantization_config(), loader)
        LOGGER.info("Quantization summary after applying QAT configuration:")
        mtq.print_quant_summary(self.model)

    def build_quant_config(self, extra_rules=()):
        _, config = self.modelopt_format_config()
        if extra_rules:
            config["quant_cfg"].extend(extra_rules)
        disabled_layers = getattr(self.qad_args, "disabled_layers", ())
        if disabled_layers:
            config["quant_cfg"].extend(
                {"quantizer_name": pattern, "enable": False}
                for pattern in disabled_layers
            )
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
        config["algorithm"] = {
            "method": method,
            "distributed_sync": self.qad_world_size > 1,
        }
        self.model = mtq.quantize(self.model.eval(), config, forward_loop=forward_loop)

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
        fitness_collapse = bool(
            self.best_fitness and self.best_fitness > 0 and self.fitness == 0
        )
        corrupted = RANK in {-1, 0} and (loss_nan or fitness_nan or fitness_collapse)
        reason = (
            "Loss NaN/Inf"
            if loss_nan
            else "Fitness NaN/Inf"
            if fitness_nan
            else "Fitness collapse"
        )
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

    def save_qad_checkpoint(self, model, *, logit_affine=None, is_best=None):
        self.wdir.mkdir(parents=True, exist_ok=True)
        paths = [self.wdir / "last.pt"]
        if is_best is None:
            is_best = self.best_fitness == self.fitness
        if is_best:
            paths.append(self.wdir / "best.pt")

        checkpoint = {
            "checkpoint_type": "qad",
            "schema_version": QAD_SCHEMA_VERSION,
            "model_task": self.qad_args.task,
            "imgsz": list(parse_imgsz(self.args.imgsz)),
            "quantization": {
                "quant_format": self.qad_args.quant_format,
                "calib_method": self.qad_args.calib_method,
                "calib_batches": self.qad_args.calib_batches,
                "disabled_layers": list(getattr(self.qad_args, "disabled_layers", ())),
            },
            "library_versions": {
                "ultralytics": ultralytics.__version__,
                "nvidia-modelopt": version("nvidia-modelopt"),
                "torch": str(torch.__version__),
            },
            "logit_affine": {"folded": False}
            if logit_affine is None
            else {
                "folded": True,
                "a": [float(value) for value in logit_affine[0]],
                "b": [float(value) for value in logit_affine[1]],
            },
            "modelopt_state": mto.modelopt_state(model),
            "model_state_dict": model.state_dict(),
            "model_yaml": model.yaml,
            "model_channels": self.data["channels"],
            "model_names": model.names,
            "model_fused": bool(self.qad_args.fuse_before_quantization),
        }
        for path in paths:
            temporary = path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
