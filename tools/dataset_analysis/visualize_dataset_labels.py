#!/usr/bin/env python3
"""Render YOLO ground-truth boxes for selected dataset splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_io import IMAGE_SUFFIXES, load_dataset_yaml, read_yolo_labels


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML path")
    parser.add_argument(
        "--output", type=Path, required=True, help="Output visualization directory"
    )
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val", "test"), default=["val"]
    )
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--quality", type=int, default=88)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if args.max_side < 64 or not 50 <= args.quality <= 100:
        parser.error("Invalid preview size or JPEG quality")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output is not empty: {args.output}")
    return parser, args


def main():
    parser, args = parse_args()

    import cv2

    _, root, names = load_dataset_yaml(args.data)
    counts = {}
    for split in args.splits:
        image_root = root / split / "images"
        label_root = root / split / "labels"
        if not image_root.is_dir():
            parser.error(f"Image directory not found: {image_root}")
        images = sorted(
            p
            for p in image_root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        out_count = 0
        missing = 0
        for image_path in images:
            rel = image_path.relative_to(image_root)
            lbl_path = (label_root / rel).with_suffix(".txt")
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Could not read image: {image_path}")
            h, w = image.shape[:2]
            if lbl_path.is_file():
                for item in read_yolo_labels(lbl_path, w, h):
                    x1 = max(0, min(w - 1, round(item["box"][0])))
                    y1 = max(0, min(h - 1, round(item["box"][1])))
                    x2 = max(0, min(w - 1, round(item["box"][2])))
                    y2 = max(0, min(h - 1, round(item["box"][3])))
                    color = (70, 220, 70)
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    label = str(names.get(item["class_id"], item["class_id"]))
                    (tw, th), base = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                    )
                    top = max(0, y1 - th - base - 4)
                    cv2.rectangle(
                        image, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1
                    )
                    cv2.putText(
                        image,
                        label,
                        (x1 + 3, top + th + 1),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                missing += 1
            scale = min(1.0, args.max_side / max(h, w))
            if scale < 1.0:
                image = cv2.resize(
                    image,
                    (round(w * scale), round(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            dest = args.output / split / rel.with_suffix(".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(
                str(dest), image, [cv2.IMWRITE_JPEG_QUALITY, args.quality]
            ):
                raise RuntimeError(f"Could not write preview: {dest}")
            out_count += 1
            if out_count % 500 == 0:
                print(f"{split}: rendered {out_count}/{len(images)}", flush=True)
        counts[split] = {
            "images": len(images),
            "rendered": out_count,
            "missing_label_files": missing,
        }
    print(counts)


if __name__ == "__main__":
    main()
