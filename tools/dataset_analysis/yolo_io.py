"""Shared YOLO dataset IO and box geometry helpers for tools scripts."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

_TOOLKIT_ROOT = str(Path(__file__).resolve().parents[2])
if _TOOLKIT_ROOT not in sys.path:
    sys.path.insert(0, _TOOLKIT_ROOT)

from qadalchemy.utils import WORKSPACE

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_dataset_yaml(data_yaml: Path) -> tuple[dict[str, Any], Path, dict[int, str]]:
    import yaml

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path") or data_yaml.parent)
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    names = config.get("names", {})
    if isinstance(names, list):
        names = {i: name for i, name in enumerate(names)}
    return config, root, names


def resolve_split_images(config: dict[str, Any], root: Path, split: str) -> list[Path]:
    value = config.get(split)
    if value is None:
        return []
    sources = value if isinstance(value, list) else [value]
    images: list[Path] = []
    for source in sources:
        if source is None:
            continue
        path = Path(source)
        if not path.is_absolute():
            path = root / path
        if path.is_dir():
            images.extend(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                item = Path(line)
                candidates = (
                    [item] if item.is_absolute() else [path.parent / item, root / item]
                )
                found = next((c for c in candidates if c.is_file()), None)
                if found is None:
                    raise FileNotFoundError(
                        f"image listed in {path} was not found: {line}"
                    )
                images.append(found)
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            raise FileNotFoundError(
                f"split path does not exist or is unsupported: {path}"
            )
    return sorted({p.resolve() for p in images})


def label_path(image: Path) -> Path:
    for parent in image.parents:
        if parent.name == "images":
            return (
                parent.parent / "labels" / image.relative_to(parent).with_suffix(".txt")
            )
    return image.with_suffix(".txt")


def read_yolo_labels(path: Path, width: int, height: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    labels = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if len(values) < 5:
            raise ValueError(
                f"malformed YOLO label {path}:{line_no}: expected class cx cy w h"
            )
        cls, cx, cy, bw, bh = map(float, values[:5])
        if (
            not all(math.isfinite(v) for v in (cls, cx, cy, bw, bh))
            or bw <= 0
            or bh <= 0
        ):
            raise ValueError(f"invalid YOLO box {path}:{line_no}")
        labels.append(
            {
                "class_id": int(cls),
                "box": [
                    (cx - bw / 2) * width,
                    (cy - bh / 2) * height,
                    (cx + bw / 2) * width,
                    (cy + bh / 2) * height,
                ],
            }
        )
    return labels


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def greedy_match_boxes(
    labels: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    candidates = []
    for li, label in enumerate(labels):
        for pi, pred in enumerate(preds):
            if label["class_id"] == pred["class_id"]:
                overlap = box_iou(label["box"], pred["box"])
                if overlap >= iou_threshold:
                    candidates.append((overlap, li, pi))
    used_labels: set[int] = set()
    used_preds: set[int] = set()
    matches = []
    for overlap, li, pi in sorted(candidates, reverse=True):
        if li not in used_labels and pi not in used_preds:
            used_labels.add(li)
            used_preds.add(pi)
            matches.append((li, pi, overlap))
    return matches, used_labels, used_preds
