#!/usr/bin/env python3
"""Review YOLO detection labels against predictions from a trained FP32 model.

The findings are review candidates, not automatic label corrections. Predictions
that disagree with labels may be model errors, so inspect the rendered images.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from yolo_io import (
    box_iou,
    greedy_match_boxes,
    label_path,
    load_dataset_yaml,
    read_yolo_labels,
    resolve_split_images,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML path")
    parser.add_argument(
        "--weights", type=Path, required=True, help="Trained FP32 .pt weights"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output analysis directory"
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum prediction confidence for review",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.50,
        help="IoU required for a label/prediction match",
    )
    parser.add_argument(
        "--loose-area-ratio",
        type=float,
        default=0.65,
        help="Flag a GT box when a contained prediction uses at most this fraction of its area",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--max-visualizations",
        type=int,
        default=300,
        help="Render the highest-priority unique images (default: 300)",
    )
    parser.add_argument(
        "--preview-max-side",
        type=int,
        default=1280,
        help="Downscale review previews to this maximum side to reduce storage",
    )
    args = parser.parse_args()
    if not args.data.is_file() or not args.weights.is_file():
        parser.error("--data and --weights must point to existing files")
    if (
        args.imgsz < 1
        or args.batch < 1
        or args.max_visualizations < 0
        or args.preview_max_side < 64
        or not 0 < args.conf < 1
        or not 0 <= args.match_iou <= 1
    ):
        parser.error(
            "imgsz/batch/conf/match-iou/visualization options are outside valid ranges"
        )
    return args


def draw_review(
    image_path: Path,
    labels: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    destination: Path,
    max_side: int,
) -> None:
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        return
    flagged_gt = {
        row["label_index"] for row in issues if row.get("label_index") is not None
    }
    flagged_gt.update(
        row["peer_label_index"]
        for row in issues
        if row.get("peer_label_index") is not None
    )
    flagged_pred = {
        row["prediction_index"]
        for row in issues
        if row.get("prediction_index") is not None
    }
    for index, item in enumerate(labels):
        x1, y1, x2, y2 = map(int, item["box"])
        color = (0, 165, 255) if index in flagged_gt else (255, 180, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            f"GT {item['class_id']} #{index}",
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    for index, item in enumerate(preds):
        x1, y1, x2, y2 = map(int, item["box"])
        color = (0, 0, 255) if index in flagged_pred else (0, 220, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            f"P {item['class_id']} {item['score']:.2f} #{index}",
            (x1, min(image.shape[0] - 4, y2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    issue_names = ", ".join(sorted({row["issue"] for row in issues}))
    cv2.putText(
        image,
        f"Review: {issue_names[:100]}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, 88])


def priority_score(issue: dict[str, Any]) -> float:
    """Heuristic review ordering score, not a probability of annotation error."""
    kind = issue["issue"]
    confidence = float(issue.get("confidence") or 0.0)
    overlap = float(issue.get("iou") or 0.0)
    if kind == "possible_missing_label_or_false_positive":
        score = 0.40 + 0.60 * confidence * (1.0 - 0.5 * overlap)
    elif kind == "label_without_confident_prediction":
        score = 0.55 + 0.45 * (1.0 - overlap)
    elif kind == "label_prediction_box_mismatch":
        score = 0.35 + 0.65 * (1.0 - overlap) * (0.5 + 0.5 * confidence)
    elif kind == "gt_box_may_be_loose":
        ratio = float(issue.get("gt_area_ratio") or 1.0)
        score = 0.30 + 0.70 * (1.0 - min(1.0, ratio)) * (0.5 + 0.5 * confidence)
    elif kind == "duplicate_gt_box_candidate":
        score = 0.98
    else:
        score = 0.50
    return max(0.0, min(1.0, score))


def main() -> None:
    args = parse_args()

    from ultralytics import YOLO

    data_yaml = args.data.resolve()
    data_config, root, _ = load_dataset_yaml(data_yaml)
    if data_config.get(args.split) is None:
        raise ValueError(f"dataset YAML has no {args.split!r} split: {data_yaml}")
    paths = resolve_split_images(data_config, root, args.split)
    if not paths:
        raise ValueError(f"no images found for split {args.split!r}")

    output = args.output.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights), task="detect")
    path_set = set(paths)
    labels_by_image: dict[Path, list[dict[str, Any]]] = {}
    findings: list[dict[str, Any]] = []
    image_rows: dict[Path, dict[str, Any]] = {}
    total_predictions = 0

    def prediction_stream():
        # Chunk the source list to stay below the OS file-descriptor limit on large sets.
        chunk_size = max(args.batch, min(args.batch * 4, 128))
        for start in range(0, len(paths), chunk_size):
            chunk = paths[start : start + chunk_size]
            yield from model.predict(
                source=[str(p) for p in chunk],
                imgsz=args.imgsz,
                conf=args.conf,
                iou=0.7,
                device=args.device,
                batch=args.batch,
                stream=True,
                save=False,
                verbose=False,
            )

    processed = 0
    for result in prediction_stream():
        image_path = Path(result.path).resolve()
        if image_path not in path_set:
            continue
        processed += 1
        if processed % 500 == 0:
            print(f"Scanned {processed}/{len(paths)} images", flush=True)
        height, width = result.orig_shape
        label_rows = read_yolo_labels(label_path(image_path), width, height)
        labels_by_image[image_path] = label_rows
        pred_rows = []
        if result.boxes is not None:
            for box in result.boxes:
                coords = [float(v) for v in box.xyxy[0].detach().cpu().tolist()]
                pred_rows.append(
                    {
                        "class_id": int(box.cls[0]),
                        "score": float(box.conf[0]),
                        "box": coords,
                    }
                )
        total_predictions += len(pred_rows)
        matches, used_labels, used_preds = greedy_match_boxes(
            label_rows, pred_rows, iou_threshold=0.10
        )
        issues: list[dict[str, Any]] = []

        for li, label in enumerate(label_rows):
            for peer_index in range(li + 1, len(label_rows)):
                peer = label_rows[peer_index]
                overlap = box_iou(label["box"], peer["box"])
                if label["class_id"] == peer["class_id"] and overlap >= 0.98:
                    issues.append(
                        {
                            "issue": "duplicate_gt_box_candidate",
                            "label_index": li,
                            "peer_label_index": peer_index,
                            "prediction_index": None,
                            "confidence": None,
                            "iou": overlap,
                            "gt_area_ratio": 1.0,
                            "gt_box": label["box"],
                            "prediction_box": peer["box"],
                        }
                    )
        for li, pi, overlap in matches:
            gt, pred = label_rows[li]["box"], pred_rows[pi]["box"]
            gt_area = max(0.0, gt[2] - gt[0]) * max(0.0, gt[3] - gt[1])
            pred_area = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
            area_ratio = pred_area / max(gt_area, 1e-9)
            pred_center_inside = (
                gt[0] <= (pred[0] + pred[2]) / 2 <= gt[2]
                and gt[1] <= (pred[1] + pred[3]) / 2 <= gt[3]
            )
            if overlap < args.match_iou:
                issues.append(
                    {
                        "issue": "label_prediction_box_mismatch",
                        "label_index": li,
                        "prediction_index": pi,
                        "confidence": pred_rows[pi]["score"],
                        "iou": overlap,
                        "gt_area_ratio": area_ratio,
                        "gt_box": gt,
                        "prediction_box": pred,
                    }
                )
            if pred_center_inside and area_ratio <= args.loose_area_ratio:
                issues.append(
                    {
                        "issue": "gt_box_may_be_loose",
                        "label_index": li,
                        "prediction_index": pi,
                        "confidence": pred_rows[pi]["score"],
                        "iou": overlap,
                        "gt_area_ratio": area_ratio,
                        "gt_box": gt,
                        "prediction_box": pred,
                    }
                )
        for pi, pred in enumerate(pred_rows):
            if pi not in used_preds:
                best_iou = max(
                    (box_iou(pred["box"], gt["box"]) for gt in label_rows), default=0.0
                )
                issues.append(
                    {
                        "issue": "possible_missing_label_or_false_positive",
                        "label_index": None,
                        "prediction_index": pi,
                        "confidence": pred["score"],
                        "iou": best_iou,
                        "gt_area_ratio": None,
                        "gt_box": None,
                        "prediction_box": pred["box"],
                    }
                )
        for li, gt in enumerate(label_rows):
            if li not in used_labels:
                best_iou = max(
                    (box_iou(gt["box"], pred["box"]) for pred in pred_rows), default=0.0
                )
                issues.append(
                    {
                        "issue": "label_without_confident_prediction",
                        "label_index": li,
                        "prediction_index": None,
                        "confidence": None,
                        "iou": best_iou,
                        "gt_area_ratio": None,
                        "gt_box": gt["box"],
                        "prediction_box": None,
                    }
                )

        image_rows[image_path] = {
            "labels": label_rows,
            "predictions": pred_rows,
            "issues": issues,
            "width": width,
            "height": height,
        }
        for item in issues:
            findings.append({"image": str(image_path), **item})

    for row in findings:
        row["priority_score"] = round(priority_score(row), 6)
    findings.sort(key=lambda row: row["priority_score"], reverse=True)
    counts = Counter(row["issue"] for row in findings)

    # Preserve reviewer edits across reruns to the same output directory.
    queue_path = output / "review_queue.csv"
    prior_review = {}
    if queue_path.is_file():
        with queue_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                prior_review[row["image"]] = row
    queue_rows = []
    for image_path, result in image_rows.items():
        image_issues = result["issues"]
        if not image_issues:
            continue
        old = prior_review.get(str(image_path), {})
        issue_names = sorted({row["issue"] for row in image_issues})
        confidences = [
            float(row["confidence"])
            for row in image_issues
            if row.get("confidence") is not None
        ]
        overlaps = [
            float(row["iou"]) for row in image_issues if row.get("iou") is not None
        ]
        queue_rows.append(
            {
                "image": str(image_path),
                "priority_score": round(
                    max(priority_score(row) for row in image_issues), 6
                ),
                "candidate_count": len(image_issues),
                "candidate_types": ";".join(issue_names),
                "label_count": len(result["labels"]),
                "prediction_count": len(result["predictions"]),
                "max_candidate_confidence": round(max(confidences), 6)
                if confidences
                else "",
                "min_candidate_iou": round(min(overlaps), 6) if overlaps else "",
                "review_status": old.get("review_status") or "pending",
                "review_decision": old.get("review_decision", ""),
                "reviewer": old.get("reviewer", ""),
                "review_notes": old.get("review_notes", ""),
            }
        )
    queue_rows.sort(key=lambda row: row["priority_score"], reverse=True)
    queue_fields = [
        "image",
        "priority_score",
        "candidate_count",
        "candidate_types",
        "label_count",
        "prediction_count",
        "max_candidate_confidence",
        "min_candidate_iou",
        "review_status",
        "review_decision",
        "reviewer",
        "review_notes",
    ]
    with queue_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=queue_fields)
        writer.writeheader()
        writer.writerows(queue_rows)

    fields = [
        "image",
        "issue",
        "priority_score",
        "label_index",
        "peer_label_index",
        "prediction_index",
        "confidence",
        "iou",
        "gt_area_ratio",
        "gt_box",
        "prediction_box",
    ]
    csv_path = output / "findings.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in findings:
            writer.writerow(
                {
                    **row,
                    "gt_box": json.dumps(row.get("gt_box")),
                    "prediction_box": json.dumps(row.get("prediction_box")),
                }
            )

    # Select previews round-robin by issue type so one failure mode does not consume the whole budget.
    category_image_scores: dict[str, dict[str, float]] = defaultdict(dict)
    for row in findings:
        category_image_scores[row["issue"]][row["image"]] = max(
            category_image_scores[row["issue"]].get(row["image"], 0.0),
            row["priority_score"],
        )
    category_order = [
        "possible_missing_label_or_false_positive",
        "duplicate_gt_box_candidate",
        "label_prediction_box_mismatch",
        "gt_box_may_be_loose",
        "label_without_confident_prediction",
    ]
    category_lists = {
        cat: [
            img
            for img, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        ]
        for cat, scores in category_image_scores.items()
    }
    category_positions = Counter()
    selected_images: list[Path] = []
    selected_paths: set[str] = set()
    while len(selected_images) < args.max_visualizations:
        added = False
        for category in category_order + sorted(
            set(category_lists) - set(category_order)
        ):
            candidates = category_lists.get(category, [])
            while category_positions[category] < len(candidates):
                candidate = candidates[category_positions[category]]
                category_positions[category] += 1
                if candidate not in selected_paths:
                    selected_paths.add(candidate)
                    selected_images.append(Path(candidate))
                    added = True
                    break
            if len(selected_images) >= args.max_visualizations:
                break
        if not added:
            break

    viz_dir = output / "review_images"
    category_counts = Counter()
    for image_path in selected_images:
        image_issues = image_rows[image_path]["issues"]
        for category in sorted({row["issue"] for row in image_issues}):
            category_counts[category] += 1
            draw_review(
                image_path,
                image_rows[image_path]["labels"],
                image_rows[image_path]["predictions"],
                image_issues,
                viz_dir / category / f"{image_path.stem}.jpg",
                args.preview_max_side,
            )
    category_descriptions = {
        "possible_missing_label_or_false_positive": "高置信度未匹配预测；人工判断漏标或模型误检",
        "label_without_confident_prediction": "没有匹配预测的 GT；人工判断漏检或标签异常",
        "label_prediction_box_mismatch": "GT 与预测框 IoU 偏低；检查框位置和边界",
        "gt_box_may_be_loose": "预测框明显小于 GT；检查 GT 是否偏松",
        "duplicate_gt_box_candidate": "同图同类框高度重合；检查重复标注或真实重叠目标",
    }
    viz_dir.mkdir(parents=True, exist_ok=True)
    (viz_dir / "README.md").write_text(
        "# Review image categories\n\n"
        "Auto-generated candidates only. Predictions are in-sample for the train split; verify against the source image.\n\n"
        + "\n".join(
            f"- `{name}/` ({count} images): {category_descriptions.get(name, name)}"
            for name, count in sorted(category_counts.items())
        )
        + "\n\nEdit `review_queue.csv` to record `review_status`, `review_decision`, `reviewer`, and `review_notes`. "
        "Those fields are preserved when rerunning into the same output directory.\n",
        encoding="utf-8",
    )

    box_counts = [len(result["labels"]) for result in image_rows.values()]
    box_areas = []
    out_of_bounds = 0
    for result in image_rows.values():
        width, height = result["width"], result["height"]
        for label in result["labels"]:
            x1, y1, x2, y2 = label["box"]
            box_areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height))
            out_of_bounds += int(
                x1 < -1e-4 or y1 < -1e-4 or x2 > width + 1e-4 or y2 > height + 1e-4
            )
    sorted_counts = sorted(box_counts)
    sorted_areas = sorted(box_areas)

    def percentile(values, fraction):
        return (
            values[min(len(values) - 1, int((len(values) - 1) * fraction))]
            if values
            else None
        )

    dataset_stats = {
        "image_count": len(paths),
        "label_file_count": sum(label_path(path).is_file() for path in paths),
        "missing_or_empty_label_images": sum(
            not result["labels"] for result in image_rows.values()
        ),
        "box_count": len(box_areas),
        "boxes_per_image": {
            "mean": round(sum(box_counts) / len(box_counts), 4) if box_counts else None,
            "median": percentile(sorted_counts, 0.5),
            "p95": percentile(sorted_counts, 0.95),
            "max": max(box_counts, default=0),
            "zero_label_images": sum(v == 0 for v in box_counts),
        },
        "normalized_box_area": {
            "median": percentile(sorted_areas, 0.5),
            "fraction_below_0_01": sum(v < 0.01 for v in box_areas) / len(box_areas)
            if box_areas
            else None,
            "fraction_below_0_001": sum(v < 0.001 for v in box_areas) / len(box_areas)
            if box_areas
            else None,
        },
        "boxes_significantly_outside_image": out_of_bounds,
        "duplicate_box_pairs_iou_ge_0_98": counts.get("duplicate_gt_box_candidate", 0),
    }
    stats_path = output / "dataset_stats.json"
    stats_path.write_text(
        json.dumps(dataset_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "dataset": str(data_yaml),
        "split": args.split,
        "weights": str(args.weights.resolve()),
        "image_count": len(paths),
        "images_with_findings": sum(bool(v["issues"]) for v in image_rows.values()),
        "label_count": sum(len(v) for v in labels_by_image.values()),
        "prediction_count": total_predictions,
        "thresholds": {
            "prediction_confidence": args.conf,
            "match_iou": args.match_iou,
            "loose_area_ratio": args.loose_area_ratio,
        },
        "finding_counts": dict(counts),
        "visualized_images": len(selected_images),
        "review_queue_rows": len(queue_rows),
        "review_image_category_counts": dict(category_counts),
        "dataset_stats": dataset_stats,
        "ranking": "heuristic priority score for review ordering; not a probability of annotation error",
        "outputs": {
            "findings_csv": str(csv_path),
            "review_queue_csv": str(queue_path),
            "dataset_stats": str(stats_path),
            "review_images": str(viz_dir),
        },
        "interpretation": "All findings are candidates for human review. Model errors can resemble annotation errors.",
        "review_image_categories": category_descriptions,
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# Dataset review: {args.data.parent.name}/{args.split}",
        "",
        f"- Images scanned: {len(paths)}",
        f"- Images with findings: {report['images_with_findings']}",
        f"- Labels: {report['label_count']}",
        f"- Predictions at conf >= {args.conf}: {total_predictions}",
        f"- Weights: `{args.weights}`",
        f"- Findings: `{csv_path}`",
        f"- Review queue: `{queue_path}`",
        f"- Priority-sorted previews: {len(selected_images)} (max side {args.preview_max_side}px)",
        f"- Visuals: `{viz_dir}`",
        "",
        "## Finding counts",
        "",
        "| Candidate | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| `{key}` | {value} |" for key, value in sorted(counts.items()))
    below_1pct = dataset_stats["normalized_box_area"]["fraction_below_0_01"]
    lines.extend(
        [
            "",
            "## Dataset geometry",
            "",
            f"- Boxes per image: mean {dataset_stats['boxes_per_image']['mean']}, "
            f"median {dataset_stats['boxes_per_image']['median']}, "
            f"p95 {dataset_stats['boxes_per_image']['p95']}, max {dataset_stats['boxes_per_image']['max']}",
            f"- Boxes under 1% image area: {below_1pct:.1%}"
            if below_1pct is not None
            else "- Box area stats unavailable",
            f"- Significant out-of-bounds boxes: {out_of_bounds}",
            f"- Repeated/high-overlap GT pairs (IoU >= 0.98): {counts.get('duplicate_gt_box_candidate', 0)}",
            "",
            "Priority scores order the review queue; they are not error probabilities. "
            "Predictions on train images are in-sample and may understate missed labels.",
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
