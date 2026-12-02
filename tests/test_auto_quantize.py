import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class _DummyTensor:
    def __init__(self, value=None):
        self.value = value
        self.device = None
        self.floated = False
        self.divisor = None
        self.summed = False
        self.backward_called = False

    def to(self, device, non_blocking=False):
        self.device = device
        return self

    def float(self):
        self.floated = True
        return self

    def div_(self, value):
        self.divisor = value
        return self

    def sum(self):
        self.summed = True
        return self

    def backward(self):
        self.backward_called = True


class _BaseTrainer:
    def __init__(self, **kwargs):
        pass


def _build_stub_modules():
    mtq = SimpleNamespace(
        INT8_DEFAULT_CFG={"quant_cfg": []},
        FP8_DEFAULT_CFG={"quant_cfg": []},
        auto_quantize=Mock(),
        get_auto_quantize_config=Mock(return_value={"quant_cfg": ["auto"]}),
    )
    mto = SimpleNamespace(modelopt_state=Mock(return_value={}))
    torch_mod = SimpleNamespace(
        is_tensor=lambda obj: isinstance(obj, _DummyTensor),
        save=Mock(),
        load=Mock(),
        distributed=SimpleNamespace(is_initialized=lambda: False),
        nn=SimpleNamespace(modules=SimpleNamespace(batchnorm=SimpleNamespace(_BatchNorm=object))),
        no_grad=lambda: (lambda fn: fn),
    )

    def make_pkg(name, **attrs):
        mod = ModuleType(name)
        mod.__path__ = []
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    ultralytics_mod = make_pkg("ultralytics", __version__="0.0.0")
    ultralytics_utils = make_pkg("ultralytics.utils", LOGGER=SimpleNamespace(info=Mock()), RANK=-1, LOCAL_RANK=-1)
    ultralytics_utils_checks = make_pkg("ultralytics.utils.checks", check_imgsz=lambda imgsz, **_: imgsz)
    ultralytics_utils_torch = make_pkg(
        "ultralytics.utils.torch_utils",
        torch_distributed_zero_first=Mock(),
        unwrap_model=lambda m: m,
    )
    ultralytics_data = make_pkg("ultralytics.data", build_yolo_dataset=Mock())
    ultralytics_nn = make_pkg("ultralytics.nn")
    ultralytics_nn_tasks = make_pkg(
        "ultralytics.nn.tasks",
        ClassificationModel=type("ClassificationModel", (), {}),
        DetectionModel=type("DetectionModel", (), {}),
        OBBModel=type("OBBModel", (), {}),
        PoseModel=type("PoseModel", (), {}),
        SegmentationModel=type("SegmentationModel", (), {}),
        load_checkpoint=Mock(),
    )
    ultralytics_models = make_pkg("ultralytics.models")
    ultralytics_models_yolo = make_pkg("ultralytics.models.yolo")
    ultralytics_classify = make_pkg("ultralytics.models.yolo.classify", ClassificationTrainer=_BaseTrainer)
    ultralytics_detect = make_pkg("ultralytics.models.yolo.detect", DetectionTrainer=_BaseTrainer)
    ultralytics_obb = make_pkg("ultralytics.models.yolo.obb", OBBTrainer=_BaseTrainer)
    ultralytics_pose = make_pkg("ultralytics.models.yolo.pose", PoseTrainer=_BaseTrainer)
    ultralytics_segment = make_pkg("ultralytics.models.yolo.segment", SegmentationTrainer=_BaseTrainer)

    modelopt_mod = make_pkg("modelopt")
    modelopt_torch = make_pkg("modelopt.torch", opt=mto, quantization=mtq)
    modelopt_nn = make_pkg("modelopt.torch.quantization.nn", TensorQuantizer=type("TensorQuantizer", (), {}))

    modules = {
        "numpy": SimpleNamespace(isfinite=lambda _: True, asarray=lambda x, **_: x, zeros=lambda *a, **k: [], mean=lambda x: 0.0),
        "torch": torch_mod,
        "torch.distributed": torch_mod.distributed,
        "modelopt": modelopt_mod,
        "modelopt.torch": modelopt_torch,
        "modelopt.torch.opt": mto,
        "modelopt.torch.quantization": mtq,
        "modelopt.torch.quantization.nn": modelopt_nn,
        "ultralytics": ultralytics_mod,
        "ultralytics.utils": ultralytics_utils,
        "ultralytics.utils.checks": ultralytics_utils_checks,
        "ultralytics.utils.torch_utils": ultralytics_utils_torch,
        "ultralytics.data": ultralytics_data,
        "ultralytics.nn": ultralytics_nn,
        "ultralytics.nn.tasks": ultralytics_nn_tasks,
        "ultralytics.models": ultralytics_models,
        "ultralytics.models.yolo": ultralytics_models_yolo,
        "ultralytics.models.yolo.classify": ultralytics_classify,
        "ultralytics.models.yolo.detect": ultralytics_detect,
        "ultralytics.models.yolo.obb": ultralytics_obb,
        "ultralytics.models.yolo.pose": ultralytics_pose,
        "ultralytics.models.yolo.segment": ultralytics_segment,
    }
    return modules, mtq, torch_mod


class AutoQuantizeTest(unittest.TestCase):
    def setUp(self):
        self.modules, self.mtq, self.torch_mod = _build_stub_modules()
        self.target_modules = (
            "qad_alchemy.qad.trainer.qad_mixin",
            "qad_alchemy.qad.trainer.classify_trainer",
            "qad_alchemy.qad.trainer.yolo_trainer",
        )
        saved = {name: sys.modules.pop(name, None) for name in self.target_modules}

        def restore():
            for name in self.target_modules:
                sys.modules.pop(name, None)
                if saved[name] is not None:
                    sys.modules[name] = saved[name]

        self.addCleanup(restore)
        patcher = patch.dict("sys.modules", self.modules)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.qad_mixin_mod = importlib.import_module("qad_alchemy.qad.trainer.qad_mixin")
        self.classify_mod = importlib.import_module("qad_alchemy.qad.trainer.classify_trainer")
        self.yolo_mod = importlib.import_module("qad_alchemy.qad.trainer.yolo_trainer")

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.save_dir = Path(temporary.name) / "run"

    def _make_model(self, num_layers=3):
        loss_tensor = _DummyTensor("loss")
        model = SimpleNamespace(
            model=[object() for _ in range(num_layers)],
            args=None,
            criterion="old_criterion",
            zero_grad=Mock(),
            loss=Mock(return_value=(loss_tensor, None)),
            __call__=Mock(return_value="preds"),
        )
        model.eval = Mock(return_value=model)

        class CallableModel:
            def __init__(self, inner):
                self._inner = inner
                self.model = inner.model
                self.args = inner.args
                self.criterion = inner.criterion
                self.zero_grad = inner.zero_grad
                self.loss = inner.loss
                self.eval_called = False

            def eval(self):
                self.eval_called = True
                return self

            def __call__(self, images):
                return self._inner.__call__(images)

        return CallableModel(model), loss_tensor

    def test_classify_auto_quantize_delegates_to_mixin_and_saves_state(self):
        model, loss_tensor = self._make_model()
        search_state = {"state": "classify"}
        self.mtq.auto_quantize.return_value = (model, search_state)

        config_path = self.save_dir / "auto_cfg.pt"
        qad_args = SimpleNamespace(
            quant_format="fp8",
            effective_bits=8.5,
            calib_batches=4,
            score_batches=2,
        )
        trainer = self.classify_mod.ClassificationQADTrainer(
            qad_args=qad_args, world_size=1, search_only=True, config_path=config_path,
        )
        trainer.model = model
        trainer.device = "cpu"
        trainer.save_dir = self.save_dir

        loader = ["batch"]
        trainer.quantize_with_auto_search(loader)

        self.assertTrue(model.eval_called)
        self.mtq.auto_quantize.assert_called_once()
        args, kwargs = self.mtq.auto_quantize.call_args
        self.assertIs(args[0], model)
        self.assertEqual(kwargs["constraints"], {"effective_bits": 8.5})
        self.assertEqual(kwargs["quantization_formats"], ["FP8_DEFAULT_CFG"])
        self.assertIs(kwargs["data_loader"], loader)
        self.assertEqual(kwargs["num_calib_steps"], 4)
        self.assertEqual(kwargs["num_score_steps"], 2)
        self.assertEqual(kwargs["method"], "gradient")
        self.assertTrue(kwargs["verbose"])
        self.assertNotIn("disabled_layers", kwargs)

        img = _DummyTensor("img")
        cls = _DummyTensor("cls")
        kwargs["forward_backward_step"](model, {"img": img, "cls": cls})
        self.assertEqual(img.device, "cpu")
        self.assertFalse(img.floated)
        self.assertEqual(cls.device, "cpu")
        model.loss.assert_called_once_with({"cls": cls}, preds="preds")
        self.assertTrue(loss_tensor.backward_called)
        self.assertFalse(loss_tensor.summed)

        model.zero_grad.assert_called_once_with(set_to_none=True)
        self.assertIsNone(model.criterion)
        self.assertEqual(self.torch_mod.save.call_count, 2)
        self.assertEqual(self.torch_mod.save.call_args_list[0].args, (search_state, self.save_dir / "auto_quantize_search.pt"))
        self.assertEqual(self.torch_mod.save.call_args_list[1].args, ({"quant_cfg": ["auto"]}, config_path))

    def test_yolo_auto_quantize_prepares_model_and_excludes_dfl(self):
        model, loss_tensor = self._make_model(num_layers=23)
        search_state = {"state": "yolo"}
        self.mtq.auto_quantize.return_value = (model, search_state)

        qad_args = SimpleNamespace(
            quant_format="int8",
            effective_bits=9.0,
            calib_batches=8,
            score_batches=3,
        )
        trainer = self.yolo_mod.DetectionQADTrainer(
            qad_args=qad_args, world_size=1, search_only=False, config_path=None,
        )
        trainer.model = model
        trainer.args = SimpleNamespace(box=7.5)
        trainer.device = "cuda:0"
        trainer.save_dir = self.save_dir

        observed = {}

        def fake_auto_quantize(target_model, **kwargs):
            observed["args"] = target_model.args
            observed["criterion"] = target_model.criterion
            return target_model, search_state

        self.mtq.auto_quantize.side_effect = fake_auto_quantize

        loader = ["batch"]
        trainer.quantize_with_auto_search(loader)

        self.assertIs(observed["args"], trainer.args)
        self.assertIsNone(observed["criterion"])

        _, kwargs = self.mtq.auto_quantize.call_args
        self.assertEqual(kwargs["constraints"], {"effective_bits": 9.0})
        self.assertEqual(kwargs["quantization_formats"], ["INT8_DEFAULT_CFG"])
        self.assertEqual(kwargs["disabled_layers"], ["model.22.dfl.*"])
        self.assertEqual(kwargs["num_calib_steps"], 8)
        self.assertEqual(kwargs["num_score_steps"], 3)

        img = _DummyTensor("img")
        bboxes = _DummyTensor("bboxes")
        batch = {"img": img, "bboxes": bboxes, "im_file": ["a.png"]}
        kwargs["forward_backward_step"](model, batch)
        self.assertEqual(img.device, "cuda:0")
        self.assertTrue(img.floated)
        self.assertEqual(img.divisor, 255)
        self.assertEqual(bboxes.device, "cuda:0")
        self.assertTrue(loss_tensor.summed)
        self.assertTrue(loss_tensor.backward_called)

        self.assertEqual(self.torch_mod.save.call_count, 1)
        self.assertEqual(self.torch_mod.save.call_args_list[0].args, (search_state, self.save_dir / "auto_quantize_search.pt"))


if __name__ == "__main__":
    unittest.main()
