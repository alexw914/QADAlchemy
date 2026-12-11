#!/usr/bin/env python3
"""Compare HRT/YOLO keypoint predictions using PCK, pixel error, and COCO/uniform OKS metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .compare_detect_results import (
        detection_metrics,
        load_images,
        reference_agreement,
    )
except ImportError:  # Executed directly as a standalone script.
    from compare_detect_results import (
        detection_metrics,
        load_images,
        reference_agreement,
    )


def _box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, ay1 = float(a["x"]), float(a["y"])
    ax2, ay2 = ax1 + float(a["width"]), ay1 + float(a["height"])
    bx1, by1 = float(b["x"]), float(b["y"])
    bx2, by2 = bx1 + float(b["width"]), by1 + float(b["height"])
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = (
        max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        - inter
    )
    return inter / union if union > 0 else 0.0


# COCO's per-joint standard deviations for the conventional 17-joint order.
COCO_KEYPOINT_SIGMAS = np.asarray(
    [
        0.026,
        0.025,
        0.025,
        0.035,
        0.035,
        0.079,
        0.079,
        0.072,
        0.072,
        0.062,
        0.062,
        0.107,
        0.107,
        0.087,
        0.087,
        0.089,
        0.089,
    ],
    dtype=float,
)


def resolve_keypoint_sigmas(
    count: int, sigmas: np.ndarray | list[float] | None = None
) -> np.ndarray:
    """Resolve per-keypoint OKS sigmas: custom > COCO-17 > uniform 1/count."""
    if sigmas is not None:
        arr = np.asarray(sigmas, dtype=float)
        if arr.size < count:
            raise ValueError(f"provided {arr.size} sigmas, expected at least {count}")
        return arr[:count]
    if count == len(COCO_KEYPOINT_SIGMAS):
        return COCO_KEYPOINT_SIGMAS
    return np.full(count, 1.0 / max(count, 1), dtype=float)


def pose_confidence(prediction: dict[str, Any]) -> float:
    """Use detection score when informative (<1); fall back to mean joint confidence for full-crop HRNet."""
    raw_score = prediction.get("score")
    if raw_score is not None and 0.0 < float(raw_score) < 1.0:
        return float(raw_score)
    scores = [
        float(point[2]) for point in prediction.get("keypoints", []) if len(point) >= 3
    ]
    return float(np.mean(scores)) if scores else float(raw_score or 0.0)


def object_keypoint_oks(
    prediction: dict[str, Any],
    target: dict[str, Any],
    sigmas: np.ndarray | list[float] | None = None,
) -> float:
    pred = prediction.get("keypoints", [])
    gt = target.get("keypoints", [])
    count = min(len(pred), len(gt))
    if count == 0:
        return 0.0
    sigma_arr = resolve_keypoint_sigmas(count, sigmas)
    visible = [i for i in range(count) if len(gt[i]) < 3 or float(gt[i][2]) > 0]
    if not visible:
        return 0.0
    area = max(float(target.get("width", 0)) * float(target.get("height", 0)), 1.0)
    errors = []
    for i in visible:
        if len(pred[i]) < 2:
            errors.append(0.0)
            continue
        dx = float(pred[i][0]) - float(gt[i][0])
        dy = float(pred[i][1]) - float(gt[i][1])
        variance = (
            (2 * sigma_arr[i]) ** 2
            if len(sigma_arr) == len(COCO_KEYPOINT_SIGMAS) and sigmas is None
            else (sigma_arr[i] ** 2)
        )
        errors.append(
            float(np.exp(-(dx * dx + dy * dy) / (2 * area * variance + 1e-9)))
        )
    return float(np.mean(errors))


def _ap101(tp: list[int], fp: list[int], total_gt: int) -> float | None:
    if total_gt <= 0:
        return None
    if not tp:
        return 0.0
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / total_gt
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    return float(
        np.mean(
            [
                np.max(precision[recall >= target], initial=0.0)
                for target in np.linspace(0.0, 1.0, 101)
            ]
        )
    )


def keypoint_map_metrics(
    predictions: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    score_threshold: float = 0.0,
    sigmas: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    keypoint_counts = {
        len(box.get("keypoints", []))
        for image in labels.values()
        for box in image.get("results", [])
        if box.get("keypoints")
    }
    if len(keypoint_counts) != 1 or next(iter(keypoint_counts)) < 2:
        return {
            "supported": False,
            "reason": "OKS mAP requires a single consistent multi-keypoint count (>= 2) in ground truth.",
            "keypoint_counts_in_ground_truth": sorted(keypoint_counts),
        }
    kpt_count = next(iter(keypoint_counts))
    sigma_arr = resolve_keypoint_sigmas(kpt_count, sigmas)
    thresholds = [round(0.50 + 0.05 * index, 2) for index in range(10)]
    ground_truth = {
        name: [
            box
            for box in image.get("results", [])
            if any(
                len(point) < 3 or float(point[2]) > 0
                for point in box.get("keypoints", [])
            )
        ]
        for name, image in labels.items()
    }
    total_gt = sum(map(len, ground_truth.values()))
    candidates = sorted(
        (
            (pose_confidence(box), name, box)
            for name, image in predictions.items()
            for box in image.get("results", [])
            if float(box.get("score", 0)) >= score_threshold
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    aps: dict[str, float | None] = {}
    for threshold in thresholds:
        used: dict[str, set[int]] = {name: set() for name in ground_truth}
        tp: list[int] = []
        fp: list[int] = []
        for _score, name, prediction in candidates:
            choices = [
                (object_keypoint_oks(prediction, target, sigmas=sigma_arr), index)
                for index, target in enumerate(ground_truth.get(name, []))
                if index not in used.get(name, set())
            ]
            oks, index = max(choices, default=(0.0, -1))
            matched = index >= 0 and oks >= threshold
            tp.append(int(matched))
            fp.append(int(not matched))
            if matched:
                used.setdefault(name, set()).add(index)
        aps[f"{threshold:.2f}"] = _ap101(tp, fp, total_gt)
    valid = [value for value in aps.values() if value is not None]
    return {
        "supported": True,
        "keypoint_count": kpt_count,
        "sigma_scheme": "custom"
        if sigmas is not None
        else ("coco17" if kpt_count == 17 else f"uniform_1/{kpt_count}"),
        "ranking_score": "mean of per-keypoint confidence scores",
        "ground_truth_poses": total_gt,
        "predictions": len(candidates),
        "map_oks_50": aps["0.50"],
        "map_oks_75": aps["0.75"],
        "map_oks_50_95": float(np.mean(valid)) if valid else None,
        "ap_by_oks_threshold": aps,
    }


def _match_pose_pairs(
    current: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    score_threshold: float,
    iou_threshold: float,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    cur = [b for b in current if float(b.get("score", 1.0)) >= score_threshold]
    ref = [b for b in baseline if float(b.get("score", 1.0)) >= score_threshold]
    if not cur or not ref:
        return []
    has_boxes = all({"x", "y", "width", "height"} <= b.keys() for b in (*cur, *ref))
    if not has_boxes:
        return [(max(cur, key=pose_confidence), max(ref, key=pose_confidence))]
    used: set[int] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for target in sorted(ref, key=pose_confidence, reverse=True):
        best_iou, best_idx = 0.0, -1
        for idx, pred in enumerate(cur):
            if idx in used or pred.get("class_id") != target.get("class_id"):
                continue
            iou = _box_iou(pred, target)
            if iou >= iou_threshold and iou > best_iou:
                best_iou, best_idx = iou, idx
        if best_idx >= 0:
            used.add(best_idx)
            pairs.append((cur[best_idx], target))
    return pairs


def keypoint_oks_agreement(
    predictions: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    sigmas: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    if predictions.keys() != reference.keys():
        raise ValueError("prediction and reference image names differ")
    oks_values: list[float] = []
    l2_px: list[float] = []
    norm_errs: list[float] = []
    vis_errs: list[float] = []
    for name, image in predictions.items():
        pairs = _match_pose_pairs(
            image.get("results", []),
            reference[name].get("results", []),
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
        )
        for pred, target in pairs:
            oks_values.append(object_keypoint_oks(pred, target, sigmas=sigmas))
            pk, tk = pred.get("keypoints", []), target.get("keypoints", [])
            count = min(len(pk), len(tk))
            scale = float(
                np.sqrt(
                    max(
                        float(target.get("width", 1.0))
                        * float(target.get("height", 1.0)),
                        1.0,
                    )
                )
            )
            for i in range(count):
                if len(pk[i]) >= 2 and len(tk[i]) >= 2:
                    dist = float(
                        np.hypot(
                            float(pk[i][0]) - float(tk[i][0]),
                            float(pk[i][1]) - float(tk[i][1]),
                        )
                    )
                    l2_px.append(dist)
                    norm_errs.append(dist / scale)
                if len(pk[i]) >= 3 and len(tk[i]) >= 3:
                    vis_errs.append(abs(float(pk[i][2]) - float(tk[i][2])))
    values = np.asarray(oks_values, dtype=float)
    l2_arr = np.asarray(l2_px, dtype=float)
    norm_arr = np.asarray(norm_errs, dtype=float)
    vis_arr = np.asarray(vis_errs, dtype=float)
    return {
        "images": len(predictions),
        "matched_instances": int(values.size),
        "mean_oks": float(np.mean(values)) if values.size else None,
        "median_oks": float(np.median(values)) if values.size else None,
        "fraction_oks_ge_0_50": float(np.mean(values >= 0.50)) if values.size else None,
        "fraction_oks_ge_0_75": float(np.mean(values >= 0.75)) if values.size else None,
        "fraction_oks_ge_0_90": float(np.mean(values >= 0.90)) if values.size else None,
        "kpt_l2_px_mean": float(np.mean(l2_arr)) if l2_arr.size else None,
        "kpt_l2_px_median": float(np.median(l2_arr)) if l2_arr.size else None,
        "kpt_l2_px_p95": float(np.quantile(l2_arr, 0.95)) if l2_arr.size else None,
        "pck_0_05": float(np.mean(norm_arr <= 0.05)) if norm_arr.size else None,
        "pck_0_10": float(np.mean(norm_arr <= 0.10)) if norm_arr.size else None,
        "kpt_vis_mae": float(np.mean(vis_arr)) if vis_arr.size else None,
        "meaning": "per-instance INT8 pose agreement against FP32, not GT accuracy",
    }


def compare_keypoints(
    predictions: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    score_threshold: float = 0.001,
    iou_threshold: float = 0.5,
    sigmas: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    if predictions.keys() != labels.keys():
        raise ValueError("prediction and ground-truth image names differ")
    has_person_boxes = all(
        {"x", "y", "width", "height"} <= box.keys()
        for images in (predictions, labels)
        for image in images.values()
        for box in image.get("results", [])
    )
    metrics = (
        detection_metrics(predictions, labels, score_threshold, iou_threshold)
        if has_person_boxes
        else {}
    )
    return {
        "score_threshold": score_threshold,
        "box_iou_threshold": iou_threshold,
        "person_detection": {
            key: metrics.get(key)
            for key in ("precision", "recall", "f1", "map50", "map50_95", "per_class")
        },
        "keypoints": metrics.get(
            "pose",
            {
                "ground_truth_keypoints": 0,
                "matched_keypoints": 0,
                "pck_0_05_bbox_diagonal": None,
                "mean_keypoint_pixel_error": None,
            },
        ),
        "keypoint_oks": keypoint_map_metrics(
            predictions, labels, score_threshold=0.0, sigmas=sigmas
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument(
        "--reference", type=Path, help="Optional FP32 result for INT8 agreement"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--sigmas", type=str, default=None, help="Optional comma-separated OKS sigmas"
    )
    args = parser.parse_args()
    if args.ground_truth is None and args.reference is None:
        parser.error("at least one of --ground-truth or --reference is required")
    sigmas = [float(x) for x in args.sigmas.split(",")] if args.sigmas else None
    predictions = load_images(args.prediction)
    report: dict[str, Any] = {
        "task": "keypoint",
        "prediction": str(args.prediction),
        "num_images": len(predictions),
    }
    labels = load_images(args.ground_truth) if args.ground_truth else None
    if labels is not None:
        report["ground_truth"] = str(args.ground_truth)
        report["metrics"] = compare_keypoints(
            predictions,
            labels,
            args.score_threshold,
            args.iou_threshold,
            sigmas=sigmas,
        )
    if args.reference:
        reference = load_images(args.reference)
        if predictions.keys() != reference.keys():
            raise ValueError("prediction and reference image names differ")
        report["reference"] = str(args.reference)
        if labels is not None:
            report["reference_metrics"] = compare_keypoints(
                reference,
                labels,
                args.score_threshold,
                args.iou_threshold,
                sigmas=sigmas,
            )
        report["prediction_run_agreement"] = reference_agreement(
            predictions, reference, args.score_threshold, args.iou_threshold
        )
        report["reference_oks_agreement"] = keypoint_oks_agreement(
            predictions,
            reference,
            score_threshold=args.score_threshold,
            iou_threshold=args.iou_threshold,
            sigmas=sigmas,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics = report.get("metrics") or {}
    print(
        json.dumps(
            {
                "task": report["task"],
                "num_images": report["num_images"],
                "person_detection": metrics.get("person_detection"),
                "keypoints": metrics.get("keypoints"),
                "keypoint_oks": metrics.get("keypoint_oks"),
                "reference_oks_agreement": report.get("reference_oks_agreement"),
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
