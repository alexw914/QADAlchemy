import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from core.utils.config import parse_stage_args
from export import parse_args as parse_export_args


class StageConfigTest(unittest.TestCase):
    def test_cli_overrides_typed_preset_values(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--task", choices=("detect", "classify"), required=True)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--batch", type=int, default=4)
        parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(json.dumps({
                "task": "detect",
                "common": {"data": "dataset.yaml", "batch": 16},
                "train": {"batch": 32, "amp": True},
            }))
            args = parse_stage_args(parser, "train", ["--config", str(preset), "--batch", "8", "--no-amp"])
        self.assertEqual(args.task, "detect")
        self.assertEqual(args.data, Path("dataset.yaml"))
        self.assertEqual(args.batch, 8)
        self.assertFalse(args.amp)

    def test_qad_run_metadata_can_be_replayed(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--strategy", choices=("auto", "full"), default="full")
        parser.add_argument("--trust-checkpoint", action="store_true")
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / "qad_config.json"
            record.write_text(json.dumps({
                "format": "qad-run",
                "options": {
                    "weights": "trained.pt", "strategy": "auto", "exist_ok": True,
                    "task": "classify", "trust_checkpoint": True,
                },
                "world_size": 2,
            }))
            args = parse_stage_args(parser, "qad", ["--config", str(record)])
        self.assertEqual(args.weights, Path("trained.pt"))
        self.assertEqual(args.strategy, "auto")
        self.assertFalse(hasattr(args, "exist_ok"))
        self.assertFalse(hasattr(args, "task"))
        self.assertFalse(args.trust_checkpoint)

    def test_qad_preset_leaves_task_selection_to_checkpoint(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--task", choices=("detect", "classify"))
        parser.add_argument("--weights", type=Path, required=True)
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(json.dumps({"task": "detect", "qad": {"weights": "renamed.pt"}}))
            args = parse_stage_args(parser, "qad", ["--config", str(preset)])
        self.assertEqual(args.weights, Path("renamed.pt"))
        self.assertIsNone(args.task)

    def test_export_preset_leaves_task_selection_to_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            weights = Path(directory) / "renamed.pt"
            weights.touch()
            preset.write_text(json.dumps({"task": "detect", "export": {"weights": str(weights)}}))
            _, args = parse_export_args(["--config", str(preset)])
            _, explicit = parse_export_args(["--config", str(preset), "--task", "classify"])
        self.assertEqual(args.weights, weights)
        self.assertIsNone(args.task)
        self.assertEqual(explicit.task, "classify")

    def test_export_preset_cannot_grant_checkpoint_trust(self):
        with tempfile.TemporaryDirectory() as directory:
            preset = Path(directory) / "preset.json"
            preset.write_text(json.dumps({"export": {"trust_checkpoint": True}}))
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                parse_export_args(["--config", str(preset)])
        self.assertIn("pass --trust-checkpoint explicitly", errors.getvalue())
