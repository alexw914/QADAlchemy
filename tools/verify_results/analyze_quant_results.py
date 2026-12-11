#!/usr/bin/env python3
"""Analyze FP32 vs INT8 QDQ HybridRT JSON predictions and render score_miss / box_miss / class_miss galleries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FP32_COLOUR = (0, 0, 255)  # red thick
INT8_COLOUR = (255, 255, 0)  # cyan thin
GT_COLOUR = (0, 210, 0)  # green


def load_images(path: Path) -> dict[str, dict[str, Any]]:
    return {
        entry["file"]: entry
        for entry in json.loads(path.read_text(encoding="utf-8")).get("images", [])
    }


def box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    x1, y1 = max(float(a["x"]), float(b["x"])), max(float(a["y"]), float(b["y"]))
    x2 = min(float(a["x"]) + float(a["width"]), float(b["x"]) + float(b["width"]))
    y2 = min(float(a["y"]) + float(a["height"]), float(b["y"]) + float(b["height"]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (
        float(a["width"]) * float(a["height"])
        + float(b["width"]) * float(b["height"])
        - inter
    )
    return inter / union if union > 0 else 0.0


def filter_boxes(entry: dict[str, Any], threshold: float) -> list[dict[str, Any]]:
    return [
        b for b in entry.get("results", []) if float(b.get("score", 1.0)) >= threshold
    ]


def match_predictions(
    fp32_boxes: list[dict[str, Any]], int8_boxes: list[dict[str, Any]], match_iou: float
):
    same_cands = sorted(
        (
            (box_iou(a, b), i, j)
            for i, a in enumerate(fp32_boxes)
            for j, b in enumerate(int8_boxes)
            if int(a.get("class_id", 0)) == int(b.get("class_id", 0))
        ),
        reverse=True,
    )
    used_f, used_q, matched = set(), set(), []
    for iou_val, i, j in same_cands:
        if iou_val < match_iou:
            break
        if i not in used_f and j not in used_q:
            used_f.add(i)
            used_q.add(j)
            matched.append((i, j, iou_val))

    cross_cands = sorted(
        (
            (box_iou(a, b), i, j)
            for i, a in enumerate(fp32_boxes)
            for j, b in enumerate(int8_boxes)
            if i not in used_f
            and j not in used_q
            and int(a.get("class_id", 0)) != int(b.get("class_id", 0))
        ),
        reverse=True,
    )
    class_flips = []
    for iou_val, i, j in cross_cands:
        if iou_val < match_iou:
            break
        if i not in used_f and j not in used_q:
            used_f.add(i)
            used_q.add(j)
            class_flips.append((i, j, iou_val))

    unmatched_f = [i for i in range(len(fp32_boxes)) if i not in used_f]
    unmatched_q = [j for j in range(len(int8_boxes)) if j not in used_q]
    return matched, class_flips, unmatched_f, unmatched_q


def draw_boxes(
    canvas: np.ndarray,
    boxes: list[dict[str, Any]],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    for box in boxes:
        x1, y1 = int(round(float(box["x"]))), int(round(float(box["y"])))
        x2, y2 = (
            int(round(x1 + float(box["width"]))),
            int(round(y1 + float(box["height"]))),
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        score = box.get("score")
        label = f"c{box.get('class_id', 0)}" + (
            f":{float(score):.2f}" if score is not None else ""
        )
        cv2.putText(
            canvas,
            label,
            (x1, max(38, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def render_overlay(
    image_path: Path, fp32_boxes, int8_boxes, gt_boxes, banner: str, output_path: Path
) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        return
    if gt_boxes:
        draw_boxes(img, gt_boxes, GT_COLOUR, 4)
    draw_boxes(img, fp32_boxes, FP32_COLOUR, 3)
    draw_boxes(img, int8_boxes, INT8_COLOUR, 1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (25, 25, 25), -1)
    cv2.putText(
        img,
        banner,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32", type=Path, required=True, help="FP32 HybridRT prediction JSON"
    )
    parser.add_argument(
        "--int8", type=Path, required=True, help="INT8 QDQ HybridRT prediction JSON"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output analysis directory"
    )
    parser.add_argument(
        "--images", type=Path, help="Optional image directory for visual overlays"
    )
    parser.add_argument("--gt", type=Path, help="Optional ground-truth JSON")
    parser.add_argument("--fp32-conf", type=float, default=0.25)
    parser.add_argument("--int8-conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.60)
    parser.add_argument("--score-miss", type=float, default=0.05)
    parser.add_argument("--box-miss-iou", type=float, default=0.90)
    parser.add_argument(
        "--max-images",
        type=int,
        default=20,
        help="Max overlay images per miss category",
    )
    args = parser.parse_args()

    fp32_map = load_images(args.fp32)
    int8_map = load_images(args.int8)
    gt_map = load_images(args.gt) if args.gt else {}
    common_files = sorted(fp32_map.keys() & int8_map.keys())

    records: list[dict[str, Any]] = []
    img_sm = img_bm = img_cm = 0
    inst_fp32 = inst_int8 = inst_matched = inst_sm = inst_bm_iou = inst_un_f = (
        inst_un_q
    ) = inst_cm = 0

    for fname in common_files:
        f_boxes = filter_boxes(fp32_map[fname], args.fp32_conf)
        q_boxes = filter_boxes(int8_map[fname], args.int8_conf)
        matched, flips, un_f, un_q = match_predictions(f_boxes, q_boxes, args.match_iou)
        inst_fp32 += len(f_boxes)
        inst_int8 += len(q_boxes)
        inst_matched += len(matched)
        inst_cm += len(flips)
        inst_un_f += len(un_f)
        inst_un_q += len(un_q)

        s_diffs = [
            abs(float(f_boxes[i]["score"]) - float(q_boxes[j]["score"]))
            for i, j, _ in matched
        ]
        b_ious = [v for _, _, v in matched]
        n_sm = sum(d >= args.score_miss for d in s_diffs)
        n_bm_iou = sum(v < args.box_miss_iou for v in b_ious)
        inst_sm += n_sm
        inst_bm_iou += n_bm_iou

        has_sm = n_sm > 0
        has_bm = n_bm_iou > 0 or len(un_f) > 0 or len(un_q) > 0
        has_cm = len(flips) > 0
        img_sm += int(has_sm)
        img_bm += int(has_bm)
        img_cm += int(has_cm)

        if has_sm or has_bm or has_cm:
            records.append(
                {
                    "file": fname,
                    "n_fp32": len(f_boxes),
                    "n_int8": len(q_boxes),
                    "n_matched": len(matched),
                    "max_score_diff": round(max(s_diffs), 5) if s_diffs else 0.0,
                    "min_box_iou": round(min(b_ious), 5) if b_ious else 0.0,
                    "unmatched_fp32": len(un_f),
                    "unmatched_int8": len(un_q),
                    "class_flips": len(flips),
                    "score_miss": int(has_sm),
                    "box_miss": int(has_bm),
                    "class_miss": int(has_cm),
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    if records:
        with (args.output / "selected.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    total = max(len(common_files), 1)
    summary = {
        "fp32": str(args.fp32),
        "int8": str(args.int8),
        "images_total": len(common_files),
        "instances": {
            "fp32": inst_fp32,
            "int8": inst_int8,
            "matched": inst_matched,
            "score_miss": inst_sm,
            "box_miss_low_iou": inst_bm_iou,
            "unmatched_fp32": inst_un_f,
            "unmatched_int8": inst_un_q,
            "class_miss": inst_cm,
        },
        "images": {
            "score_miss": img_sm,
            "score_miss_rate": round(img_sm / total, 4),
            "box_miss": img_bm,
            "box_miss_rate": round(img_bm / total, 4),
            "class_miss": img_cm,
            "class_miss_rate": round(img_cm / total, 4),
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.images and args.images.is_dir():
        categories = [
            ("score_miss", "score_miss", lambda r: -float(r["max_score_diff"])),
            (
                "box_miss",
                "box_miss",
                lambda r: (
                    -(r["unmatched_fp32"] + r["unmatched_int8"]),
                    r["min_box_iou"],
                ),
            ),
            ("class_miss", "class_miss", lambda r: -int(r["class_flips"])),
        ]
        for cat_name, flag, sort_key in categories:
            sub = sorted((r for r in records if r[flag]), key=sort_key)[
                : args.max_images
            ]
            for rank, row in enumerate(sub, 1):
                fname = row["file"]
                img_path = args.images / fname
                if not img_path.is_file():
                    continue
                banner = f"{cat_name} #{rank} | dScore={row['max_score_diff']} minIoU={row['min_box_iou']} flips={row['class_flips']}"
                render_overlay(
                    img_path,
                    filter_boxes(fp32_map[fname], args.fp32_conf),
                    filter_boxes(int8_map[fname], args.int8_conf),
                    gt_map.get(fname, {}).get("results", []),
                    banner,
                    args.output / cat_name / f"{rank:02d}_{Path(fname).stem}.jpg",
                )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
