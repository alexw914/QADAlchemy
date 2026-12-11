#!/usr/bin/env python3
"""Merge YOLO datasets and rank images by model/GT box agreement for val/test selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from yolo_io import (
    greedy_match_boxes,
    label_path,
    load_dataset_yaml,
    read_yolo_labels,
    resolve_split_images,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        required=True,
        help="One or more dataset YAML paths",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Trained FP32 .pt weights for ranking",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for selected dataset",
    )
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument(
        "--known-train",
        action="append",
        default=[],
        help="Optional dataset:split that trained this ranking model (repeatable).",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output is not empty: {args.output}")
    if (
        args.imgsz < 1
        or args.batch < 1
        or not 0 < args.conf < 1
        or not 0 < args.match_iou <= 1
    ):
        parser.error("Invalid inference parameters")
    if (
        min(args.val_fraction, args.test_fraction) < 0
        or args.val_fraction + args.test_fraction >= 1
    ):
        parser.error("Invalid split fractions")
    return parser, args


def read_dataset_records(data_yaml: Path):
    config, root, _ = load_dataset_yaml(data_yaml)
    rows = []
    for split in ("train", "val", "test"):
        for img in resolve_split_images(config, root, split):
            rows.append(
                {"image": img, "dataset": data_yaml.parent.name, "source_split": split}
            )
    if not rows:
        raise ValueError(f"No images in {data_yaml}")
    return config, rows


def quality_metrics(gt, pred, iou_threshold):
    matches, _, _ = greedy_match_boxes(gt, pred, iou_threshold)
    ious = [ov for _, _, ov in matches]
    n = len(ious)
    recall = n / len(gt) if gt else 0.0
    precision = n / len(pred) if pred else (1.0 if not gt else 0.0)
    mean_iou = sum(ious) / n if n else 0.0
    return {
        "quality_score": 0.45 * mean_iou + 0.30 * recall + 0.25 * precision
        if gt
        else 0.0,
        "gt_boxes": len(gt),
        "prediction_boxes": len(pred),
        "matched_boxes": n,
        "recall": recall,
        "precision": precision,
        "mean_matched_iou": mean_iou,
    }


def sha256_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser, args = parse_args()

    configs, records = [], []
    for yaml_path in args.datasets:
        yaml_path = yaml_path.resolve()
        if not yaml_path.is_file():
            parser.error(f"Dataset YAML not found: {yaml_path}")
        cfg, rows = read_dataset_records(yaml_path)
        configs.append(cfg)
        records.extend(rows)

    records = list({r["image"]: r for r in records}.values())
    names = configs[0].get("names")
    nc = int(configs[0].get("nc", len(names) if names else 1))
    for cfg in configs[1:]:
        cfg_nc = int(cfg.get("nc", len(cfg.get("names", [])) or 1))
        if cfg_nc != nc or (
            names is not None and cfg.get("names") is not None and cfg["names"] != names
        ):
            parser.error("Class definitions differ")

    import yaml
    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    bypath = {r["image"]: r for r in records}
    paths = list(bypath)
    scored = []
    chunk = max(args.batch, min(args.batch * 4, 128))
    for start in range(0, len(paths), chunk):
        batch = paths[start : start + chunk]
        stream = model.predict(
            source=[str(x) for x in batch],
            imgsz=args.imgsz,
            conf=args.conf,
            iou=0.7,
            device=args.device,
            batch=args.batch,
            stream=True,
            save=False,
            verbose=False,
        )
        for res in stream:
            img = Path(res.path).resolve()
            h, w = res.orig_shape
            gt = read_yolo_labels(label_path(img), w, h)
            pred = [
                {"class_id": int(c), "box": b}
                for b, c in zip(
                    res.boxes.xyxy.cpu().tolist(), res.boxes.cls.cpu().tolist()
                )
            ]
            row = bypath[img]
            row.update(quality_metrics(gt, pred, args.match_iou))
            row["label_count"] = len(gt)
            row["image_hash"] = sha256_digest(img)
            row["known_model_train"] = (
                f"{row['dataset']}:{row['source_split']}" in args.known_train
            )
            row["selection_split"] = "train"
            scored.append(row)
        done = min(start + len(batch), len(paths))
        if done % 500 < len(batch) or done == len(paths):
            print(f"Scored {done}/{len(paths)}", flush=True)

    groups = defaultdict(list)
    for row in scored:
        groups[row["image_hash"]].append(row)
    unique, duplicates = [], []
    for group in groups.values():
        group.sort(
            key=lambda r: (
                not r["known_model_train"],
                -r["quality_score"],
                str(r["image"]),
            )
        )
        unique.append(group[0])
        for dup in group[1:]:
            dup["selection_split"] = "duplicate_excluded"
        duplicates.extend(group[1:])

    eligible = [r for r in unique if not r["known_model_train"] and r["label_count"]]
    eligible.sort(
        key=lambda r: (-r["quality_score"], -r["mean_matched_iou"], str(r["image"]))
    )
    nv = round(len(eligible) * args.val_fraction)
    nt = round(len(eligible) * args.test_fraction)
    while nv + nt >= len(eligible) and nv + nt:
        if nt >= nv and nt:
            nt -= 1
        elif nv:
            nv -= 1
    for row in eligible[:nv]:
        row["selection_split"] = "val"
    for row in eligible[nv : nv + nt]:
        row["selection_split"] = "test"

    out = args.output.resolve()
    for split in ("train", "val", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
    for row in unique:
        split = row["selection_split"]
        rel = Path(row["dataset"]) / row["source_split"] / row["image"].name
        img_dest = out / split / "images" / rel
        lbl_dest = out / split / "labels" / rel.with_suffix(".txt")
        img_dest.parent.mkdir(parents=True, exist_ok=True)
        lbl_dest.parent.mkdir(parents=True, exist_ok=True)
        img_dest.symlink_to(row["image"])
        src_lbl = label_path(row["image"])
        if src_lbl.is_file():
            lbl_dest.symlink_to(src_lbl.resolve())

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "nc": nc,
                "names": names or {0: "package"},
            },
            sort_keys=False,
            allow_unicode=True,
        )
    )
    fields = [
        "dataset",
        "source_split",
        "image",
        "label_count",
        "prediction_boxes",
        "matched_boxes",
        "recall",
        "precision",
        "mean_matched_iou",
        "quality_score",
        "known_model_train",
        "selection_split",
        "image_hash",
    ]
    with (out / "selection.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(
            unique + duplicates,
            key=lambda x: (x["selection_split"], x["dataset"], str(x["image"])),
        ):
            writer.writerow({k: row.get(k) for k in fields})

    counts = Counter(r["selection_split"] for r in unique)
    src_counts = Counter((r["dataset"], r["selection_split"]) for r in unique)
    summary = {
        "weights": str(args.weights.resolve()),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "match_iou": args.match_iou,
        "known_train_sources": args.known_train,
        "source_images": len(records),
        "unique_images": len(unique),
        "exact_duplicates_excluded": len(duplicates),
        "split_counts": dict(counts),
        "source_split_counts": {
            f"{s}:{sp}": n for (s, sp), n in sorted(src_counts.items())
        },
        "selection_strategy": "Global ranking: top val fraction, next test fraction; known training sources and empty-label images stay in train.",
        "score": "0.45*mean matched IoU + 0.30*recall + 0.25*precision; class-aware greedy IoU matching",
        "evaluation_warning": "val/test are selected using this model; evaluating the same model on these sets is optimistic, not an unbiased benchmark.",
        "outputs": {
            "data_yaml": str(data_yaml),
            "selection_csv": str(out / "selection.csv"),
        },
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
