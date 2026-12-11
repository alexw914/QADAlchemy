import tempfile
import unittest
from pathlib import Path
from pickle import UnpicklingError
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qadalchemy.utils.checkpoint import read_checkpoint
from qadalchemy.export import EXPORTERS, export_model


def qad_payload(task):
    head = {
        "detect": "Detect",
        "classify": "Classify",
        "obb": "OBB",
        "segment": "Segment",
        "pose": "Pose",
    }[task]
    return {
        "checkpoint_type": "qad",
        "schema_version": 1,
        "model_task": task,
        "modelopt_state": {},
        "model_state_dict": {},
        "model_yaml": {"head": [[-1, 1, head, []]]},
        "model_channels": 3,
        "model_names": {0: "example"},
        "model_fused": False,
        "quantization": {"strategy": "full"},
        "library_versions": {"torch": "2.11.0+cu128"},
        "imgsz": [64, 96],
        "logit_affine": {"folded": False},
    }


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.load = Mock()
        modules = patch.dict("sys.modules", {"torch": SimpleNamespace(load=self.load)})
        modules.start()
        self.addCleanup(modules.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.weights = Path(temporary.name) / "renamed.pt"

    def test_schema_metadata_is_authoritative(self):
        for task in ("detect", "classify", "obb", "segment", "pose"):
            with self.subTest(task=task):
                self.load.return_value = qad_payload(task)
                checkpoint = read_checkpoint(self.weights)
                self.assertEqual(checkpoint.task, task)
                self.assertEqual(checkpoint.imgsz, (64, 96))
                self.assertTrue(checkpoint.is_quantized)
                self.assertEqual(checkpoint.quant_format, "int8")

    def test_old_weights_infer_task_from_contents(self):
        for task in ("detect", "classify", "obb", "segment", "pose"):
            with self.subTest(task=task):
                payload = qad_payload(task)
                del payload["checkpoint_type"], payload["schema_version"]
                if task != "classify":
                    del payload["model_task"]
                self.load.return_value = payload
                self.assertEqual(read_checkpoint(self.weights).task, task)

    def test_bare_old_weights_use_run_metadata(self):
        self.load.return_value = {"modelopt_state": {}, "model_state_dict": {}}
        path = self.weights.parent / "detect" / "first-run" / "weights" / "best.pt"
        self.assertEqual(read_checkpoint(path).task, "detect")

    def test_run_metadata_precedes_a_conflicting_parent_name(self):
        self.load.return_value = {"modelopt_state": {}, "model_state_dict": {}}
        path = self.weights.parent / "detect" / "custom-run" / "weights" / "best.pt"
        path.parent.mkdir(parents=True)
        (path.parent.parent / "args.yaml").touch()
        yaml = SimpleNamespace(safe_load=Mock(return_value={"task": "classify"}))
        with patch.dict("sys.modules", {"yaml": yaml}):
            self.assertEqual(read_checkpoint(path).task, "classify")
            yaml.safe_load.return_value = {"task": "unsupported-task"}
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint task"):
                read_checkpoint(path)

    def test_fp32_requires_explicit_trust(self):
        model = SimpleNamespace(task="classify")
        self.load.side_effect = [UnpicklingError("serialized model")]
        with self.assertRaisesRegex(ValueError, "trust-checkpoint"):
            read_checkpoint(self.weights)
        self.load.assert_called_once_with(
            self.weights.resolve(), map_location="cpu", weights_only=True
        )

        self.load.reset_mock(side_effect=True)
        self.load.side_effect = [UnpicklingError("serialized model"), {"model": model}]
        checkpoint = read_checkpoint(self.weights, trust_checkpoint=True)
        self.assertEqual(checkpoint.task, "classify")
        self.assertFalse(checkpoint.is_quantized)
        self.assertEqual(
            [call.kwargs["weights_only"] for call in self.load.call_args_list],
            [True, False],
        )

    def test_invalid_schema_and_task_mismatch(self):
        self.load.return_value = {**qad_payload("detect"), "schema_version": 2}
        with self.assertRaisesRegex(ValueError, "schema version"):
            read_checkpoint(self.weights)
        self.load.return_value = qad_payload("detect")
        with self.assertRaisesRegex(ValueError, "expected 'classify'"):
            read_checkpoint(self.weights, task="classify")

    def test_qad_can_override_legacy_task_selection(self):
        self.load.return_value = {"model": SimpleNamespace(task="detect")}
        checkpoint = read_checkpoint(self.weights, task="classify", task_override=True)
        self.assertEqual(checkpoint.task, "classify")

    def test_export_uses_schema_size_and_reuses_payload(self):
        self.load.return_value = qad_payload("detect")
        self.load.return_value["logit_affine"] = {
            "folded": True,
            "a": [1.25],
            "b": [-0.1],
        }
        qad_handler = Mock()
        with patch.dict(EXPORTERS, {("detect", "onnx"): (Mock(), Mock(), qad_handler)}):
            fp32, qdq = export_model(self.weights)
        self.load.assert_called_once()
        self.assertEqual(
            qad_handler.call_args.args, (self.weights, fp32, qdq, (64, 96))
        )
        self.assertIs(qad_handler.call_args.kwargs["payload"], self.load.return_value)
        self.assertIsNone(fp32)
        self.assertEqual(qdq.name, "renamed.int8.onnx")

    def test_fp8_quant_format_resolution_and_export_path(self):
        self.load.return_value = qad_payload("detect")
        self.load.return_value["quantization"]["quant_format"] = "fp8"
        qad_handler = Mock()
        with patch.dict(EXPORTERS, {("detect", "onnx"): (Mock(), Mock(), qad_handler)}):
            fp32, qdq = export_model(self.weights)
        self.assertIsNone(fp32)
        self.assertEqual(qdq.name, "renamed.fp8.onnx")

        self.load.return_value["quantization"]["quant_format"] = "bf16"
        with self.assertRaisesRegex(ValueError, "unsupported QAD quantization format"):
            read_checkpoint(self.weights)

    def test_qad_fp32_export_is_explicit(self):
        self.load.return_value = qad_payload("classify")
        comparison = self.weights.with_name("comparison.onnx")
        qad_handler = Mock()
        with patch.dict(
            EXPORTERS, {("classify", "onnx"): (Mock(), Mock(), qad_handler)}
        ):
            fp32, qdq = export_model(self.weights, fp32_output=comparison)
            with self.assertRaisesRegex(ValueError, "distinct"):
                export_model(
                    self.weights, fp32_output=comparison, qdq_output=comparison
                )
        self.assertEqual(fp32, comparison)
        qad_handler.assert_called_once_with(
            self.weights,
            fp32,
            qdq,
            (64, 96),
            payload=self.load.return_value,
            options=qad_handler.call_args.kwargs["options"],
            trust_checkpoint=False,
        )

    def test_fp32_export_passes_the_loaded_model_payload(self):
        payload = {"model": SimpleNamespace(task="classify")}
        self.load.side_effect = [UnpicklingError("serialized model"), payload]
        load_model, fp32_handler = Mock(), Mock()
        with patch.dict(
            EXPORTERS, {("classify", "onnx"): (load_model, fp32_handler, Mock())}
        ):
            fp32, qdq = export_model(self.weights, 64, trust_checkpoint=True)
        self.assertEqual(self.load.call_count, 2)
        load_model.assert_called_once_with(self.weights, payload=payload)
        self.assertEqual(
            fp32_handler.call_args.args, (load_model.return_value, fp32, (64, 64))
        )
        self.assertIsNone(qdq)

    def test_export_can_override_task_from_schema(self):
        self.load.return_value = qad_payload("detect")
        qad_handler = Mock()
        with patch.dict(
            EXPORTERS, {("classify", "onnx"): (Mock(), Mock(), qad_handler)}
        ):
            export_model(self.weights, task="classify")
        qad_handler.assert_called_once()

    def test_yolo_export_layouts_and_restrictions(self):
        for task in ("obb", "segment", "pose"):
            with self.subTest(task=task):
                self.load.return_value = qad_payload(task)
                qad_handler = Mock()
                with patch.dict(
                    EXPORTERS, {(task, "onnx"): (Mock(), Mock(), qad_handler)}
                ):
                    export_model(self.weights, layout="raw")
                    self.assertEqual(qad_handler.call_args.kwargs["layout"], "raw")
                    with self.assertRaisesRegex(
                        ValueError, "only supported for detect"
                    ):
                        export_model(self.weights, layout="nms")
        self.load.return_value = qad_payload("classify")
        with self.assertRaisesRegex(ValueError, "not supported for classify"):
            export_model(self.weights, layout="raw")
