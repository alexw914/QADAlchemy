import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qadalchemy.utils.config import parse_stage_args
from qadalchemy.cli.export import parse_args as parse_export_args
from qadalchemy.cli.qad import parse_args as parse_qad_args


class StageConfigTest(unittest.TestCase):
    def test_cli_overrides_typed_preset_values(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--task", choices=("detect", "classify"), required=True)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--batch", type=int, default=4)
        parser.add_argument(
            "--amp", action=argparse.BooleanOptionalAction, default=True
        )
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(
                json.dumps(
                    {
                        "task": "detect",
                        "common": {"data": "dataset.yaml", "batch": 16},
                        "train": {"batch": 32, "amp": True},
                    }
                )
            )
            args = parse_stage_args(
                parser, "train", ["--config", str(preset), "--batch", "8", "--no-amp"]
            )
        self.assertEqual(args.task, "detect")
        self.assertEqual(args.data, Path("dataset.yaml"))
        self.assertEqual(args.batch, 8)
        self.assertFalse(args.amp)

    def test_qad_run_metadata_can_be_replayed(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--disabled-layers", nargs="+", default=[])
        parser.add_argument("--trust-checkpoint", action="store_true")
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / "qad_config.json"
            record.write_text(
                json.dumps(
                    {
                        "format": "qad-run",
                        "options": {
                            "weights": "trained.pt",
                            "disabled_layers": ["model.22.cv4.*"],
                            "exist_ok": True,
                            "task": "classify",
                            "trust_checkpoint": True,
                        },
                        "world_size": 2,
                    }
                )
            )
            args = parse_stage_args(parser, "qad", ["--config", str(record)])
        self.assertEqual(args.weights, Path("trained.pt"))
        self.assertEqual(args.disabled_layers, ["model.22.cv4.*"])
        self.assertFalse(hasattr(args, "exist_ok"))
        self.assertFalse(hasattr(args, "task"))
        self.assertFalse(args.trust_checkpoint)

    def test_qad_preset_leaves_task_selection_to_checkpoint(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--task", choices=("detect", "classify"))
        parser.add_argument("--weights", type=Path, required=True)
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(
                json.dumps({"task": "detect", "qad": {"weights": "renamed.pt"}})
            )
            args = parse_stage_args(parser, "qad", ["--config", str(preset)])
        self.assertEqual(args.weights, Path("renamed.pt"))
        self.assertIsNone(args.task)

    def test_export_preset_leaves_task_selection_to_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            weights = Path(directory) / "renamed.pt"
            weights.touch()
            preset.write_text(
                json.dumps({"task": "detect", "export": {"weights": str(weights)}})
            )
            _, args = parse_export_args(["--config", str(preset)])
            _, explicit = parse_export_args(
                ["--config", str(preset), "--task", "classify"]
            )
        self.assertEqual(args.weights, weights)
        self.assertIsNone(args.task)
        self.assertEqual(explicit.task, "classify")

    def test_export_preset_cannot_grant_checkpoint_trust(self):
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(json.dumps({"export": {"trust_checkpoint": True}}))
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                parse_export_args(["--config", str(preset)])
        self.assertIn("pass --trust-checkpoint explicitly", errors.getvalue())

    def test_qad_quant_format_defaults_and_presets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "fp32.pt"
            weights.touch()
            data_dir = root / "cls_data"
            for split in ("train", "val"):
                (data_dir / split / "0").mkdir(parents=True)
            preset = root / "preset.json"
            preset.write_text(
                json.dumps(
                    {
                        "qad": {
                            "weights": str(weights),
                            "data": str(data_dir),
                            "quant_format": "fp8",
                        }
                    }
                )
            )
            fake_ckpt = SimpleNamespace(is_quantized=False, task="classify")
            with (
                patch(
                    "sys.argv", ["qad.py", "--config", str(preset), "--device", "cpu"]
                ),
                patch("qadalchemy.cli.qad.read_checkpoint", return_value=fake_ckpt),
            ):
                _, args, _ = parse_qad_args()
        self.assertEqual(args.quant_format, "fp8")
        self.assertTrue(args.name.endswith("-qat-fp8"))

    def test_qad_quant_format_omitted_defaults_to_int8(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "fp32.pt"
            weights.touch()
            data_dir = root / "cls_data"
            for split in ("train", "val"):
                (data_dir / split / "0").mkdir(parents=True)
            fake_ckpt = SimpleNamespace(is_quantized=False, task="classify")
            with (
                patch(
                    "sys.argv",
                    [
                        "qad.py",
                        "--weights",
                        str(weights),
                        "--data",
                        str(data_dir),
                        "--device",
                        "cpu",
                    ],
                ),
                patch("qadalchemy.cli.qad.read_checkpoint", return_value=fake_ckpt),
            ):
                _, args, _ = parse_qad_args()
        self.assertEqual(args.quant_format, "int8")
        self.assertEqual(args.disabled_layers, [])
        self.assertTrue(args.name.endswith("-qat"))

    def test_qad_disabled_layers_cli_normalization_and_preset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "fp32.pt"
            weights.touch()
            data_dir = root / "cls_data"
            for split in ("train", "val"):
                (data_dir / split / "0").mkdir(parents=True)
            fake_ckpt = SimpleNamespace(is_quantized=False, task="classify")
            with (
                patch(
                    "sys.argv",
                    [
                        "qad.py",
                        "--weights",
                        str(weights),
                        "--data",
                        str(data_dir),
                        "--device",
                        "cpu",
                        "--disabled-layers",
                        "model.22.cv4",
                        "model.22.cv4.*",
                        "model.22.cv3.0.weight_quantizer",
                    ],
                ),
                patch("qadalchemy.cli.qad.read_checkpoint", return_value=fake_ckpt),
            ):
                _, args, _ = parse_qad_args()
        self.assertEqual(
            args.disabled_layers, ["model.22.cv4.*", "model.22.cv3.0.weight_quantizer"]
        )
