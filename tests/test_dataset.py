import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qadalchemy.utils.validate import has_test_split


class TestSplitTest(unittest.TestCase):
    def test_classification_requires_a_class_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            self.assertFalse(has_test_split(dataset, "classify"))
            (dataset / "test").mkdir()
            (dataset / "test" / "readme.txt").touch()
            self.assertFalse(has_test_split(dataset, "classify"))
            (dataset / "test" / "cat").mkdir()
            self.assertTrue(has_test_split(dataset, "classify"))

    def test_yolo_tasks_check_every_resolved_test_path(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "data.yaml"
            present = Path(directory) / "images"
            present.mkdir()
            for task in ("detect", "obb", "segment", "pose"):
                with self.subTest(task=task):
                    check = Mock(
                        side_effect=[
                            {"test": None},
                            {"test": str(present)},
                            {"test": [str(present), str(present / "missing")]},
                        ]
                    )
                    with patch.dict(
                        "sys.modules",
                        {
                            "ultralytics.data.utils": SimpleNamespace(
                                check_det_dataset=check
                            )
                        },
                    ):
                        self.assertFalse(has_test_split(dataset, task))
                        self.assertTrue(has_test_split(dataset, task))
                        self.assertFalse(has_test_split(dataset, task))
                    check.assert_called_with(str(dataset), autodownload=False)
