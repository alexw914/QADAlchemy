# -----------------------------------------------------------------------------
# HybridRT | C++20 Model Inference Framework
# File: tools/verify_results/compare_detect_results.py
# Description: Compares hrt-validate predictions with labels and a reference run.
# -----------------------------------------------------------------------------
import argparse
import json
from pathlib import Path


def iou(a: dict, b: dict) -> float:
    x1, y1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    x2 = min(a["x"] + a["width"], b["x"] + b["width"])
    y2 = min(a["y"] + a["height"], b["y"] + b["height"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
    return intersection / union if union > 0 else 0.0


def load_images(path: Path) -> dict[str, dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return {entry["file"]: entry for entry in value["images"]}


def _average_precision(
    candidates: list, ground_truth: dict[str, list], threshold: float
) -> float | None:
    total = sum(map(len, ground_truth.values()))
    if not total:
        return None
    used = {name: set() for name in ground_truth}
    tp, fp = [], []
    for _score, name, box in candidates:
        choices = [
            (iou(box, target), index)
            for index, target in enumerate(ground_truth.get(name, []))
            if index not in used.get(name, set())
        ]
        overlap, index = max(choices, default=(0.0, -1))
        matched = index >= 0 and overlap >= threshold
        tp.append(int(matched))
        fp.append(int(not matched))
        if matched:
            used.setdefault(name, set()).add(index)
    cumulative_tp, cumulative_fp = [], []
    current_tp = current_fp = 0
    for hit, miss in zip(tp, fp):
        current_tp += hit
        current_fp += miss
        cumulative_tp.append(current_tp)
        cumulative_fp.append(current_fp)
    recalls = [value / total for value in cumulative_tp]
    precisions = [
        value / max(value + miss, 1)
        for value, miss in zip(cumulative_tp, cumulative_fp)
    ]
    return (
        sum(
            max((p for p, r in zip(precisions, recalls) if r >= target), default=0.0)
            for target in [index / 100 for index in range(101)]
        )
        / 101
    )


def classification_metrics(
    predictions: dict[str, dict], labels: dict[str, dict]
) -> dict:
    total = correct = 0
    per_class: dict[str, dict[str, int]] = {}
    mismatches = []
    for name in sorted(predictions.keys() & labels.keys()):
        predicted = predictions[name].get("results", [])
        expected = labels[name].get("results", [])
        if not predicted or not expected:
            continue
        raw_pred_id = max(predicted, key=lambda item: float(item.get("score", 0.0)))[
            "class_id"
        ]
        pred_id = (
            int(raw_pred_id)
            if isinstance(raw_pred_id, (int, float))
            else str(raw_pred_id)
        )
        raw_gt_id = expected[0]["class_id"]
        gt_id = (
            int(raw_gt_id) if isinstance(raw_gt_id, (int, float)) else str(raw_gt_id)
        )
        row = per_class.setdefault(str(gt_id), {"total": 0, "correct": 0})
        row["total"] += 1
        row["correct"] += int(pred_id == gt_id)
        total += 1
        correct += int(pred_id == gt_id)
        if pred_id != gt_id:
            mismatches.append(
                {"file": name, "ground_truth": gt_id, "prediction": pred_id}
            )
    return {
        "task": "classification",
        "images_compared": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "per_class": {
            key: {**value, "accuracy": value["correct"] / value["total"]}
            for key, value in sorted(per_class.items())
        },
        "mismatches": mismatches,
    }


def detection_metrics(
    predictions: dict[str, dict],
    labels: dict[str, dict],
    score_threshold: float,
    match_iou: float,
) -> dict:
    classes = sorted(
        {int(box["class_id"]) for entry in labels.values() for box in entry["results"]}
        | {
            int(box["class_id"])
            for entry in predictions.values()
            for box in entry["results"]
        }
    )
    per_class = {}
    total_tp = total_fp = total_gt = 0
    pose_gt_points = sum(
        1
        for entry in labels.values()
        for box in entry["results"]
        for point in box.get("keypoints", [])
        if len(point) >= 4 and int(point[3]) == 2
    )
    pose_correct_points = 0
    pose_errors = []
    for class_id in classes:
        ground_truth = {
            name: [box for box in entry["results"] if int(box["class_id"]) == class_id]
            for name, entry in labels.items()
        }
        total = sum(map(len, ground_truth.values()))
        all_candidates = sorted(
            (
                (float(box["score"]), name, box)
                for name, entry in predictions.items()
                for box in entry["results"]
                if int(box["class_id"]) == class_id
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        ap_iou_thresholds = [round(0.5 + 0.05 * index, 2) for index in range(10)]
        ap_by_iou = {
            f"{threshold:.2f}": _average_precision(
                all_candidates, ground_truth, threshold
            )
            for threshold in ap_iou_thresholds
        }
        ap = (
            ap_by_iou[f"{match_iou:.2f}"]
            if f"{match_iou:.2f}" in ap_by_iou
            else _average_precision(all_candidates, ground_truth, match_iou)
        )
        valid_aps = [value for value in ap_by_iou.values() if value is not None]
        ap50_95 = sum(valid_aps) / len(valid_aps) if valid_aps else None

        candidates = [item for item in all_candidates if item[0] >= score_threshold]
        used = {name: set() for name in labels}
        true_positive = 0
        for score, name, box in candidates:
            matches = [
                (iou(box, target), index)
                for index, target in enumerate(ground_truth.get(name, []))
                if index not in used.get(name, set())
            ]
            best_iou, best_index = max(matches, default=(0.0, -1))
            if total and best_iou >= match_iou:
                used[name].add(best_index)
                true_positive += 1
                target = ground_truth[name][best_index]
                gt_points, pred_points = (
                    target.get("keypoints", []),
                    box.get("keypoints", []),
                )
                if gt_points:
                    diagonal = (
                        float(target["width"]) ** 2 + float(target["height"]) ** 2
                    ) ** 0.5
                    for point_index, gt_point in enumerate(gt_points):
                        if len(gt_point) < 4 or int(gt_point[3]) != 2:
                            continue
                        if (
                            point_index >= len(pred_points)
                            or len(pred_points[point_index]) < 4
                            or int(pred_points[point_index][3]) != 2
                        ):
                            continue
                        pred_point = pred_points[point_index]
                        distance = (
                            (float(pred_point[0]) - float(gt_point[0])) ** 2
                            + (float(pred_point[1]) - float(gt_point[1])) ** 2
                        ) ** 0.5
                        pose_errors.append(distance)
                        if distance <= 0.05 * diagonal:
                            pose_correct_points += 1
        class_fp = len(candidates) - true_positive
        class_recall = true_positive / total if total else 0.0
        class_precision = true_positive / len(candidates) if candidates else 0.0
        per_class[str(class_id)] = {
            "ground_truth": total,
            "predictions": len(candidates),
            "tp": true_positive,
            "fp": class_fp,
            "precision": class_precision,
            "recall": class_recall,
            "ap50": ap_by_iou.get("0.50"),
            "ap50_95": ap50_95,
            "ap_by_iou_threshold": ap_by_iou,
            "included_in_aggregate": total > 0,
            "excluded_reason": None if total > 0 else "zero_ground_truth",
        }
        if total > 0:
            total_tp += true_positive
            total_fp += class_fp
            total_gt += total
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / total_gt if total_gt else 0.0
    result = {
        "score_threshold": score_threshold,
        "iou_threshold": match_iou,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "map50": (
            sum(
                value["ap50"]
                for value in per_class.values()
                if value["ap50"] is not None
            )
            / sum(value["ap50"] is not None for value in per_class.values())
        )
        if any(value["ap50"] is not None for value in per_class.values())
        else None,
        "map50_95": (
            sum(
                value["ap50_95"]
                for value in per_class.values()
                if value["ap50_95"] is not None
            )
            / sum(value["ap50_95"] is not None for value in per_class.values())
        )
        if any(value["ap50_95"] is not None for value in per_class.values())
        else None,
        "per_class": per_class,
    }
    if pose_gt_points:
        result["pose"] = {
            "ground_truth_keypoints": pose_gt_points,
            "matched_keypoints": len(pose_errors),
            "pck_0_05_bbox_diagonal": pose_correct_points / pose_gt_points,
            "mean_keypoint_pixel_error": sum(pose_errors) / len(pose_errors)
            if pose_errors
            else None,
        }
    return result


def reference_agreement(
    predictions: dict[str, dict],
    reference: dict[str, dict],
    threshold: float,
    match_iou: float,
) -> dict:
    matched = detections = ref_detections = 0
    box_error, score_error, keypoint_error = [], [], []
    keypoint_visibility_mismatch = 0
    per_image = {}
    for name, entry in predictions.items():
        current = [box for box in entry["results"] if float(box["score"]) >= threshold]
        baseline = [
            box
            for box in reference[name]["results"]
            if float(box["score"]) >= threshold
        ]
        used = set()
        image_matched = 0
        for box in current:
            choices = [
                (iou(box, base), index)
                for index, base in enumerate(baseline)
                if index not in used and int(box["class_id"]) == int(base["class_id"])
            ]
            overlap, index = max(choices, default=(0.0, -1))
            if overlap < match_iou:
                continue
            used.add(index)
            base = baseline[index]
            image_matched += 1
            box_error.extend(
                abs(float(box[key]) - float(base[key]))
                for key in ("x", "y", "width", "height")
            )
            score_error.append(abs(float(box["score"]) - float(base["score"])))
            for point, ref_point in zip(
                box.get("keypoints", []), base.get("keypoints", [])
            ):
                if len(point) >= 4 and len(ref_point) >= 4:
                    if int(point[3]) != int(ref_point[3]):
                        keypoint_visibility_mismatch += 1
                    if int(point[3]) != 2 or int(ref_point[3]) != 2:
                        continue
                    keypoint_error.append(
                        (
                            (float(point[0]) - float(ref_point[0])) ** 2
                            + (float(point[1]) - float(ref_point[1])) ** 2
                        )
                        ** 0.5
                    )
        detections += len(current)
        ref_detections += len(baseline)
        matched += image_matched
        per_image[name] = {
            "prediction_count": len(current),
            "reference_count": len(baseline),
            "matched_iou50": image_matched,
        }
    return {
        "score_threshold": threshold,
        "iou_threshold": match_iou,
        "prediction_count": detections,
        "reference_count": ref_detections,
        "matched": matched,
        "prediction_match_rate": matched / detections if detections else 0.0,
        "mean_box_coordinate_abs_error": sum(box_error) / len(box_error)
        if box_error
        else None,
        "mean_score_abs_error": sum(score_error) / len(score_error)
        if score_error
        else None,
        "mean_keypoint_pixel_error": sum(keypoint_error) / len(keypoint_error)
        if keypoint_error
        else None,
        "keypoint_visibility_mismatch": keypoint_visibility_mismatch,
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="FP32 HRT result JSON for INT8 agreement"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    predictions = load_images(args.prediction)
    report = {"prediction": str(args.prediction), "num_images": len(predictions)}
    if args.ground_truth:
        labels = load_images(args.ground_truth)
        if predictions.keys() != labels.keys():
            raise ValueError("prediction and ground-truth image names differ")
        report["ground_truth"] = str(args.ground_truth)
        is_classification = any(
            entry.get("task") == "classification" for entry in predictions.values()
        ) or any(entry.get("task") == "classification" for entry in labels.values())
        report["metrics"] = (
            classification_metrics(predictions, labels)
            if is_classification
            else detection_metrics(
                predictions, labels, args.score_threshold, args.iou_threshold
            )
        )
    if args.reference:
        reference = load_images(args.reference)
        if predictions.keys() != reference.keys():
            raise ValueError("prediction and reference image names differ")
        report["reference"] = str(args.reference)
        report["agreement"] = reference_agreement(
            predictions, reference, args.score_threshold, args.iou_threshold
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "agreement"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
