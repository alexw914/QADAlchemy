#!/usr/bin/env python3
"""Compare classification HRT results against labels and an optional reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .compare_detect_results import classification_metrics, load_images
except ImportError:  # Executed directly as a standalone script.
    from compare_detect_results import classification_metrics, load_images


def _top_class(image: dict[str, Any]) -> Any:
    rows = image.get("results", [])
    if not rows:
        return None
    best = max(rows, key=lambda row: float(row.get("score", 0.0)))
    return best.get("class_id")


def compare_classification(
    predictions: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if predictions.keys() != labels.keys():
        raise ValueError("prediction and ground-truth image names differ")
    return classification_metrics(predictions, labels)


def compare_prediction_runs(
    predictions: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if predictions.keys() != reference.keys():
        raise ValueError("prediction and reference image names differ")
    matches = compared = 0
    score_errors: list[float] = []
    for name in sorted(predictions):
        pred_rows = predictions[name].get("results", [])
        ref_rows = reference[name].get("results", [])
        if not pred_rows or not ref_rows:
            compared += 1
            matches += int(not pred_rows and not ref_rows)
            continue
        pred = max(pred_rows, key=lambda row: float(row.get("score", 0.0)))
        ref = max(ref_rows, key=lambda row: float(row.get("score", 0.0)))
        compared += 1
        matches += int(str(pred.get("class_id")) == str(ref.get("class_id")))
        score_errors.append(
            abs(float(pred.get("score", 0.0)) - float(ref.get("score", 0.0)))
        )
    return {
        "images_compared": compared,
        "top1_class_agreement": matches / compared if compared else None,
        "mean_top1_score_absolute_error": (
            sum(score_errors) / len(score_errors) if score_errors else None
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
    args = parser.parse_args()
    if args.ground_truth is None and args.reference is None:
        parser.error("at least one of --ground-truth or --reference is required")
    predictions = load_images(args.prediction)
    report: dict[str, Any] = {
        "task": "classification",
        "prediction": str(args.prediction),
        "num_images": len(predictions),
    }
    labels = load_images(args.ground_truth) if args.ground_truth else None
    if labels is not None:
        report["ground_truth"] = str(args.ground_truth)
        report["metrics"] = compare_classification(predictions, labels)
    if args.reference:
        reference = load_images(args.reference)
        report["reference"] = str(args.reference)
        if labels is not None:
            report["reference_metrics"] = compare_classification(reference, labels)
        report["prediction_run_agreement"] = compare_prediction_runs(
            predictions, reference
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "task": report["task"],
                "num_images": report["num_images"],
                "accuracy": report.get("metrics", {}).get("accuracy"),
                "reference_agreement": report.get("prediction_run_agreement"),
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
