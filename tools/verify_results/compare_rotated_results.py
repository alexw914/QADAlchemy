#!/usr/bin/env python3
"""Compare HRT oriented-box predictions with angle-aware rotated IoU metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_images(path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return {entry["file"]: entry for entry in value["images"]}


def _rect(
    box: dict[str, Any],
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """HRT stores the rotated rectangle's top-left, size, and angle."""
    x, y = float(box["x"]), float(box["y"])
    width, height = float(box["width"]), float(box["height"])
    return ((x + width / 2, y + height / 2), (width, height), float(box["angle"]))


def rotated_iou(left: dict[str, Any], right: dict[str, Any]) -> float:
    if float(left["width"]) <= 0 or float(left["height"]) <= 0:
        return 0.0
    if float(right["width"]) <= 0 or float(right["height"]) <= 0:
        return 0.0
    intersection_type, points = cv2.rotatedRectangleIntersection(
        _rect(left), _rect(right)
    )
    if points is None or intersection_type == cv2.INTERSECT_NONE:
        intersection = 0.0
    elif intersection_type == cv2.INTERSECT_FULL:
        intersection = min(
            float(left["width"]) * float(left["height"]),
            float(right["width"]) * float(right["height"]),
        )
    else:
        intersection = abs(float(cv2.contourArea(points)))
    area_left = float(left["width"]) * float(left["height"])
    area_right = float(right["width"]) * float(right["height"])
    union = area_left + area_right - intersection
    return intersection / union if union > 0 else 0.0


def _classes(predictions: dict[str, dict], labels: dict[str, dict]) -> list[int]:
    return sorted(
        {int(box["class_id"]) for image in labels.values() for box in image["results"]}
        | {
            int(box["class_id"])
            for image in predictions.values()
            for box in image["results"]
        }
    )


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


def _match_class(
    candidates: list[tuple[float, str, dict]],
    ground_truth: dict[str, list[dict]],
    iou_threshold: float,
) -> tuple[list[int], list[int]]:
    matched = {name: set() for name in ground_truth}
    true_positive: list[int] = []
    false_positive: list[int] = []
    for _score, name, prediction in candidates:
        boxes = ground_truth.get(name, [])
        choices = [
            (rotated_iou(prediction, target), index)
            for index, target in enumerate(boxes)
            if index not in matched.get(name, set())
        ]
        overlap, index = max(choices, default=(0.0, -1))
        if index >= 0 and overlap >= iou_threshold:
            matched.setdefault(name, set()).add(index)
            true_positive.append(1)
            false_positive.append(0)
        else:
            true_positive.append(0)
            false_positive.append(1)
    return true_positive, false_positive


def _operating_point(
    candidates: list[tuple[float, str, dict]],
    ground_truth: dict[str, list[dict]],
    score_threshold: float,
    iou_threshold: float,
) -> dict[str, int]:
    used = {name: set() for name in ground_truth}
    tp = fp = predictions = 0
    for score, name, prediction in candidates:
        if score < score_threshold:
            continue
        predictions += 1
        boxes = ground_truth.get(name, [])
        choices = [
            (rotated_iou(prediction, target), index)
            for index, target in enumerate(boxes)
            if index not in used.get(name, set())
        ]
        overlap, index = max(choices, default=(0.0, -1))
        if index >= 0 and overlap >= iou_threshold:
            used.setdefault(name, set()).add(index)
            tp += 1
        else:
            fp += 1
    return {"predictions": predictions, "tp": tp, "fp": fp}


def rotated_detection_metrics(
    predictions: dict[str, dict],
    labels: dict[str, dict],
    score_threshold: float = 0.01,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    map_thresholds = [round(0.5 + 0.05 * index, 2) for index in range(10)]
    class_metrics: dict[str, Any] = {}
    sum_tp = sum_fp = sum_gt = 0
    for class_id in _classes(predictions, labels):
        gt_by_image = {
            name: [box for box in image["results"] if int(box["class_id"]) == class_id]
            for name, image in labels.items()
        }
        total_gt = sum(map(len, gt_by_image.values()))
        candidates = sorted(
            (
                (float(box["score"]), name, box)
                for name, image in predictions.items()
                for box in image["results"]
                if int(box["class_id"]) == class_id
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        ap_by_iou = {}
        for threshold in map_thresholds:
            tp, fp = _match_class(candidates, gt_by_image, threshold)
            ap_by_iou[f"{threshold:.2f}"] = _ap101(tp, fp, total_gt)
        point = _operating_point(
            candidates, gt_by_image, score_threshold, iou_threshold
        )
        precision = point["tp"] / point["predictions"] if point["predictions"] else 0.0
        recall = point["tp"] / total_gt if total_gt else 0.0
        class_metrics[str(class_id)] = {
            "ground_truth": total_gt,
            **point,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
            "map50": ap_by_iou["0.50"],
            "map50_95": (
                float(
                    np.mean(
                        [value for value in ap_by_iou.values() if value is not None]
                    )
                )
                if total_gt
                else None
            ),
            "ap_by_iou_threshold": ap_by_iou,
        }
        sum_tp += point["tp"]
        sum_fp += point["fp"]
        sum_gt += total_gt
    precision = sum_tp / (sum_tp + sum_fp) if sum_tp + sum_fp else 0.0
    recall = sum_tp / sum_gt if sum_gt else 0.0
    classes_with_gt = [
        value for value in class_metrics.values() if value["ground_truth"]
    ]
    return {
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "iou_type": "rotated_cv2_rectangle_intersection",
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "map50": float(np.mean([row["map50"] for row in classes_with_gt])),
        "map50_95": float(np.mean([row["map50_95"] for row in classes_with_gt])),
        "ground_truth": sum_gt,
        "tp": sum_tp,
        "fp": sum_fp,
        "per_class": class_metrics,
    }


def rotated_reference_agreement(
    predictions: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    score_threshold: float = 0.01,
    iou_threshold: float = 0.70,
) -> dict[str, Any]:
    if predictions.keys() != reference.keys():
        raise ValueError("prediction and reference image names differ")
    matched_ious, angle_diffs, score_diffs = [], [], []
    ref_total = pred_total = 0
    for name, ref_img in reference.items():
        refs = [
            r
            for r in ref_img.get("results", [])
            if float(r.get("score", 0.0)) >= score_threshold
        ]
        preds = [
            p
            for p in predictions[name].get("results", [])
            if float(p.get("score", 0.0)) >= score_threshold
        ]
        ref_total += len(refs)
        pred_total += len(preds)
        used: set[int] = set()
        for r_item in sorted(
            refs, key=lambda r: float(r.get("score", 0.0)), reverse=True
        ):
            best_iou, best_idx = 0.0, -1
            for p_idx, p_item in enumerate(preds):
                if p_idx in used or int(p_item.get("class_id", 0)) != int(
                    r_item.get("class_id", 0)
                ):
                    continue
                iou = rotated_iou(p_item, r_item)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou, best_idx = iou, p_idx
            if best_idx >= 0:
                used.add(best_idx)
                matched_ious.append(best_iou)
                p_item = preds[best_idx]
                da = (
                    abs(
                        float(p_item.get("angle", 0.0))
                        - float(r_item.get("angle", 0.0))
                    )
                    % 180.0
                )
                angle_diffs.append(min(da, 180.0 - da))
                score_diffs.append(
                    abs(
                        float(p_item.get("score", 0.0))
                        - float(r_item.get("score", 0.0))
                    )
                )
    return {
        "images": len(reference),
        "reference_boxes": ref_total,
        "prediction_boxes": pred_total,
        "matched_boxes": len(matched_ious),
        "rotated_iou_mean": float(np.mean(matched_ious)) if matched_ious else None,
        "angle_mae_deg": float(np.mean(angle_diffs)) if angle_diffs else None,
        "score_mae": float(np.mean(score_diffs)) if score_diffs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction", "--qdq", dest="prediction", type=Path, required=True
    )
    parser.add_argument(
        "--reference",
        "--fp32",
        dest="reference",
        type=Path,
        default=None,
        help="Optional FP32 result for INT8 rotated-box agreement",
    )
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.01)
    parser.add_argument("--iou-threshold", type=float, default=0.70)
    args = parser.parse_args()
    if args.ground_truth is None and args.reference is None:
        parser.error("at least one of --ground-truth or --reference is required")

    prediction = load_images(args.prediction)
    result: dict[str, Any] = {
        "task": "rotated_detect",
        "prediction": str(args.prediction),
        "num_images": len(prediction),
        "thresholds": {"score": args.score_threshold, "iou": args.iou_threshold},
        "metric_note": "Angle-aware rotated IoU; HRT x/y are serialized as top-left plus width/height and angle.",
    }
    labels = load_images(args.ground_truth) if args.ground_truth else None
    reference = load_images(args.reference) if args.reference else None
    if labels is not None:
        if prediction.keys() != labels.keys():
            raise ValueError("prediction and ground-truth image names differ")
        result["ground_truth"] = str(args.ground_truth)
        gt_metrics: dict[str, Any] = {
            "qdq": rotated_detection_metrics(
                prediction, labels, args.score_threshold, args.iou_threshold
            ),
        }
        if reference is not None:
            if reference.keys() != labels.keys():
                raise ValueError("reference and ground-truth image names differ")
            gt_metrics["fp32"] = rotated_detection_metrics(
                reference, labels, args.score_threshold, args.iou_threshold
            )
        result["ground_truth_metrics"] = gt_metrics
    if reference is not None:
        result["reference"] = str(args.reference)
        result["reference_agreement"] = rotated_reference_agreement(
            prediction, reference, args.score_threshold, args.iou_threshold
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "ground_truth_metrics"
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
