#!/usr/bin/env python3
"""Compare instance segmentation predictions using Mask IoU, Dice, Mask P/R/F1, and Mask mAP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .compare_detect_results import load_images
except ImportError:  # Executed directly as a standalone script.
    from compare_detect_results import load_images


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


def _decode_mask(instance: dict[str, Any], height: int, width: int) -> np.ndarray:
    """Decode an instance mask from HybridRT {rect, rle}, COCO RLE, 2D array, or polygon(s)."""
    if "mask" in instance and instance["mask"] is not None:
        raw = instance["mask"]
        if isinstance(raw, dict) and "rect" in raw and "rle" in raw:
            rx, ry, rw, rh = (int(round(float(v))) for v in raw["rect"])
            full = np.zeros((height, width), dtype=bool)
            if rw <= 0 or rh <= 0:
                return full
            flat = np.zeros(rw * rh, dtype=np.uint8)
            pos = 0
            val = 0
            for run in raw["rle"]:
                run = int(run)
                if val == 1:
                    flat[pos : min(pos + run, flat.size)] = 1
                pos += run
                val = 1 - val
            patch = flat.reshape((rh, rw)).astype(bool)
            x1, y1 = max(0, rx), max(0, ry)
            x2, y2 = min(width, rx + rw), min(height, ry + rh)
            if x2 > x1 and y2 > y1:
                full[y1:y2, x1:x2] = patch[y1 - ry : y2 - ry, x1 - rx : x2 - rx]
            return full
        if isinstance(raw, dict) and "counts" in raw and "size" in raw:
            h, w = int(raw["size"][0]), int(raw["size"][1])
            flat = np.zeros(h * w, dtype=np.uint8)
            pos = 0
            val = 0
            for run in raw["counts"]:
                run = int(run)
                if val == 1:
                    flat[pos : pos + run] = 1
                pos += run
                val = 1 - val
            return flat.reshape((h, w), order="F").astype(bool)
        arr = np.asarray(raw, dtype=bool)
        if arr.ndim == 2:
            return arr

    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = instance.get("polygons") or instance.get("segmentation")
    if polygons is None and "polygon" in instance:
        polygons = [instance["polygon"]]
    if not polygons:
        return mask.astype(bool)

    if isinstance(polygons[0], (int, float)):
        polygons = [polygons]
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.float32)
        if pts.ndim == 1:
            if pts.size < 6 or pts.size % 2 != 0:
                continue
            pts = pts.reshape(-1, 2)
        elif pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def _image_shape(
    image: dict[str, Any], other: dict[str, Any] | None = None
) -> tuple[int, int]:
    for entry in (image, other or {}):
        if entry.get("height") and entry.get("width"):
            return int(entry["height"]), int(entry["width"])
    max_x, max_y = 1, 1
    for entry in (image, other or {}):
        for box in entry.get("results", []):
            max_x = max(
                max_x, int(np.ceil(float(box.get("x", 0)) + float(box.get("width", 0))))
            )
            max_y = max(
                max_y,
                int(np.ceil(float(box.get("y", 0)) + float(box.get("height", 0)))),
            )
            for key in ("polygons", "segmentation"):
                for poly in box.get(key) or []:
                    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
                    if pts.size:
                        max_x = max(max_x, int(np.ceil(pts[:, 0].max())) + 1)
                        max_y = max(max_y, int(np.ceil(pts[:, 1].max())) + 1)
    return max_y, max_x


def mask_iou_and_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    area_a = float(mask_a.sum())
    area_b = float(mask_b.sum())
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    dice = (2.0 * inter / (area_a + area_b)) if (area_a + area_b) > 0 else 0.0
    return iou, dice


def _ap101(tp: list[int], fp: list[int], total_gt: int) -> float | None:
    if total_gt <= 0:
        return None
    if not tp:
        return 0.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / total_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return float(
        np.mean(
            [
                np.max(precision[recall >= t], initial=0.0)
                for t in np.linspace(0.0, 1.0, 101)
            ]
        )
    )


def segment_metrics(
    predictions: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if predictions.keys() != labels.keys():
        raise ValueError("prediction and ground-truth image names differ")

    gt_decoded: dict[str, list[tuple[int, np.ndarray]]] = {}
    pred_decoded: dict[str, list[tuple[float, int, np.ndarray]]] = {}
    classes: set[int] = set()
    for name, label_img in labels.items():
        pred_img = predictions[name]
        h, w = _image_shape(label_img, pred_img)
        gt_decoded[name] = []
        for item in label_img.get("results", []):
            cid = int(item.get("class_id", 0))
            classes.add(cid)
            gt_decoded[name].append((cid, _decode_mask(item, h, w)))
        pred_decoded[name] = []
        for item in pred_img.get("results", []):
            cid = int(item.get("class_id", 0))
            classes.add(cid)
            pred_decoded[name].append(
                (float(item.get("score", 0.0)), cid, _decode_mask(item, h, w))
            )

    # Precision / Recall / F1 at fixed score_threshold and iou_threshold
    tp_total, fp_total, gt_total = 0, 0, 0
    matched_ious: list[float] = []
    matched_dices: list[float] = []
    for name in labels:
        gt_items = gt_decoded[name]
        gt_total += len(gt_items)
        used: set[int] = set()
        preds = sorted(
            [p for p in pred_decoded[name] if p[0] >= score_threshold],
            key=lambda x: x[0],
            reverse=True,
        )
        for _score, cid, pmask in preds:
            best_iou, best_dice, best_idx = 0.0, 0.0, -1
            for idx, (gcid, gmask) in enumerate(gt_items):
                if idx in used or gcid != cid:
                    continue
                iou, dice = mask_iou_and_dice(pmask, gmask)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou, best_dice, best_idx = iou, dice, idx
            if best_idx >= 0:
                used.add(best_idx)
                tp_total += 1
                matched_ious.append(best_iou)
                matched_dices.append(best_dice)
            else:
                fp_total += 1

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / gt_total if gt_total > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    # Mask mAP50 and mAP50:95 across classes
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_class: dict[str, dict[str, Any]] = {}
    map50_list, map50_95_list = [], []
    for cid in sorted(classes):
        class_gt = {
            name: [m for gcid, m in items if gcid == cid]
            for name, items in gt_decoded.items()
        }
        total_c_gt = sum(map(len, class_gt.values()))
        cands = sorted(
            (
                (score, name, pmask)
                for name, items in pred_decoded.items()
                for score, pcid, pmask in items
                if pcid == cid
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        aps: dict[str, float | None] = {}
        for th in thresholds:
            used_map: dict[str, set[int]] = {name: set() for name in class_gt}
            tp, fp = [], []
            for _score, name, pmask in cands:
                best_iou, best_idx = 0.0, -1
                for idx, gmask in enumerate(class_gt[name]):
                    if idx in used_map[name]:
                        continue
                    iou, _ = mask_iou_and_dice(pmask, gmask)
                    if iou > best_iou:
                        best_iou, best_idx = iou, idx
                matched = best_idx >= 0 and best_iou >= th
                tp.append(int(matched))
                fp.append(int(not matched))
                if matched:
                    used_map[name].add(best_idx)
            aps[f"{th:.2f}"] = _ap101(tp, fp, total_c_gt)
        valid_aps = [v for v in aps.values() if v is not None]
        c_map50 = aps["0.50"]
        c_map50_95 = float(np.mean(valid_aps)) if valid_aps else None
        per_class[str(cid)] = {
            "gt_count": total_c_gt,
            "map50": c_map50,
            "map50_95": c_map50_95,
        }
        if c_map50 is not None:
            map50_list.append(c_map50)
        if c_map50_95 is not None:
            map50_95_list.append(c_map50_95)

    return {
        "score_threshold": score_threshold,
        "mask_iou_threshold": iou_threshold,
        "tp": tp_total,
        "fp": fp_total,
        "gt": gt_total,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mask_map50": float(np.mean(map50_list)) if map50_list else None,
        "mask_map50_95": float(np.mean(map50_95_list)) if map50_95_list else None,
        "mean_matched_mask_iou": float(np.mean(matched_ious)) if matched_ious else None,
        "mean_matched_dice": float(np.mean(matched_dices)) if matched_dices else None,
        "per_class": per_class,
    }


def segment_reference_agreement(
    predictions: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if predictions.keys() != reference.keys():
        raise ValueError("prediction and reference image names differ")
    mask_ious, mask_dices, area_errs, score_diffs = [], [], [], []
    ref_total, pred_total = 0, 0
    for name, ref_img in reference.items():
        pred_img = predictions[name]
        h, w = _image_shape(ref_img, pred_img)
        refs = [
            r
            for r in ref_img.get("results", [])
            if float(r.get("score", 1.0)) >= score_threshold
        ]
        preds = [
            p
            for p in pred_img.get("results", [])
            if float(p.get("score", 1.0)) >= score_threshold
        ]
        ref_total += len(refs)
        pred_total += len(preds)
        ref_masks = [_decode_mask(r, h, w) for r in refs]
        pred_masks = [_decode_mask(p, h, w) for p in preds]
        used: set[int] = set()
        for r_idx in sorted(
            range(len(refs)),
            key=lambda i: float(refs[i].get("score", 0.0)),
            reverse=True,
        ):
            r_item, r_mask = refs[r_idx], ref_masks[r_idx]
            best_iou, best_dice, best_p = 0.0, 0.0, -1
            for p_idx, (p_item, p_mask) in enumerate(zip(preds, pred_masks)):
                if p_idx in used or int(p_item.get("class_id", 0)) != int(
                    r_item.get("class_id", 0)
                ):
                    continue
                if {"x", "y", "width", "height"} <= r_item.keys() and {
                    "x",
                    "y",
                    "width",
                    "height",
                } <= p_item.keys():
                    if _box_iou(p_item, r_item) < 0.1:
                        continue
                iou, dice = mask_iou_and_dice(p_mask, r_mask)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou, best_dice, best_p = iou, dice, p_idx
            if best_p >= 0:
                used.add(best_p)
                mask_ious.append(best_iou)
                mask_dices.append(best_dice)
                r_area = max(float(r_mask.sum()), 1.0)
                p_area = float(pred_masks[best_p].sum())
                area_errs.append(abs(p_area - r_area) / r_area)
                score_diffs.append(
                    abs(
                        float(preds[best_p].get("score", 0.0))
                        - float(r_item.get("score", 0.0))
                    )
                )

    mi = np.asarray(mask_ious, dtype=float)
    md = np.asarray(mask_dices, dtype=float)
    ae = np.asarray(area_errs, dtype=float)
    sd = np.asarray(score_diffs, dtype=float)
    return {
        "images": len(reference),
        "reference_instances": ref_total,
        "prediction_instances": pred_total,
        "matched_instances": int(mi.size),
        "mask_iou_mean": float(mi.mean()) if mi.size else None,
        "mask_iou_median": float(np.median(mi)) if mi.size else None,
        "mask_iou_p10": float(np.quantile(mi, 0.10)) if mi.size else None,
        "mask_iou_ge_0_75": float((mi >= 0.75).mean()) if mi.size else None,
        "mask_iou_ge_0_90": float((mi >= 0.90).mean()) if mi.size else None,
        "mask_dice_mean": float(md.mean()) if md.size else None,
        "mask_area_rel_err_mean": float(ae.mean()) if ae.size else None,
        "score_mae": float(sd.mean()) if sd.size else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument(
        "--reference", type=Path, help="Optional FP32 result for INT8 mask agreement"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.ground_truth is None and args.reference is None:
        parser.error("at least one of --ground-truth or --reference is required")
    predictions = load_images(args.prediction)
    report: dict[str, Any] = {
        "task": "segment",
        "prediction": str(args.prediction),
        "num_images": len(predictions),
    }
    labels = load_images(args.ground_truth) if args.ground_truth else None
    if labels is not None:
        report["ground_truth"] = str(args.ground_truth)
        report["metrics"] = segment_metrics(
            predictions, labels, args.score_threshold, args.iou_threshold
        )
    if args.reference:
        reference = load_images(args.reference)
        report["reference"] = str(args.reference)
        if labels is not None:
            report["reference_metrics"] = segment_metrics(
                reference, labels, args.score_threshold, args.iou_threshold
            )
        report["reference_mask_agreement"] = segment_reference_agreement(
            predictions,
            reference,
            args.score_threshold,
            args.iou_threshold,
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
                "metrics": {k: v for k, v in metrics.items() if k != "per_class"}
                if metrics
                else None,
                "reference_mask_agreement": report.get("reference_mask_agreement"),
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
