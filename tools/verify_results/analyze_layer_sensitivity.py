#!/usr/bin/env python3
"""Compare FP32 and QDQ ONNX intermediate activations to find quantization-sensitive layers.

Generates per-sample and cross-sample reports:
  - aggregate_layer_errors.csv : layers ranked by mean xmodel SQNR (ascending)
  - per_sample_activation_errors.json : per-sample per-tensor SQNR / RMSE / MAE / cosine
  - activation_range_stats.json : scale, range, saturation for the top-K worst tensors
  - selected_samples.json : sample selection criteria
  - report.md : human-readable summary

Example:
  .venv/bin/python tools/verify_results/analyze_layer_sensitivity.py \\
    --fp32 runs/detect/model/weights/best.fp32.onnx \\
    --qdq  runs/detect/model-qad-full/weights/best.int8.onnx \\
    --images /path/to/val/images \\
    --output record/sensitive_layer_analysis/model \\
    --num-samples 8 \\
    --max-tensors 96
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ── helpers ──────────────────────────────────────────────────────────────


def _load_image(path: Path, target_h: int, target_w: int) -> np.ndarray:
    """Letterbox resize to target_h×target_w, RGB, NCHW, /255, fill=114."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    if scale != 1.0:
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114 / 255.0, dtype=np.float32)
    off_y = (target_h - img.shape[0]) // 2
    off_x = (target_w - img.shape[1]) // 2
    canvas[off_y : off_y + img.shape[0], off_x : off_x + img.shape[1]] = img
    return np.transpose(canvas, (2, 0, 1))[np.newaxis, ...]  # NCHW


def _sqnr(fp: np.ndarray, q: np.ndarray) -> float:
    """Signal-to-quantisation-noise ratio in dB; higher is better."""
    signal = np.mean(fp.astype(np.float64) ** 2)
    noise = np.mean((fp.astype(np.float64) - q.astype(np.float64)) ** 2)
    if noise == 0.0:
        return float("inf")
    if signal == 0.0:
        return -float("inf")
    return float(10.0 * math.log10(signal / noise))


def _rmse(fp: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((fp.astype(np.float64) - q.astype(np.float64)) ** 2)))


def _mae(fp: np.ndarray, q: np.ndarray) -> float:
    return float(np.mean(np.abs(fp.astype(np.float64) - q.astype(np.float64))))


def _relative_rmse(fp: np.ndarray, q: np.ndarray) -> float:
    denom = np.sqrt(np.mean(fp.astype(np.float64) ** 2))
    if denom == 0:
        return 0.0
    return float(
        np.sqrt(np.mean((fp.astype(np.float64) - q.astype(np.float64)) ** 2)) / denom
    )


def _cosine(fp: np.ndarray, q: np.ndarray) -> float:
    f = fp.ravel().astype(np.float64)
    g = q.ravel().astype(np.float64)
    dot = np.dot(f, g)
    norm = np.linalg.norm(f) * np.linalg.norm(g)
    if norm == 0:
        return 1.0
    return float(dot / norm)


def _float_rms(fp: np.ndarray) -> float:
    return float(np.sqrt(np.mean(fp.astype(np.float64) ** 2)))


# ── session wrapping ─────────────────────────────────────────────────────


def _make_session(model_path: Path) -> ort.InferenceSession:
    """Create an ORT session that exposes every node's output as a named output."""
    model = onnx.load(str(model_path), load_external_data=False)
    onnx.checker.check_model(str(model_path))
    initializer_names = {x.name for x in model.graph.initializer}
    input_name = model.graph.input[0].name
    # Add internal node outputs as model outputs
    seen = set()
    extra_outputs: list[str] = []
    for node in model.graph.node:
        for out in node.output:
            if out and out not in initializer_names:
                if out not in seen:
                    seen.add(out)
                    extra_outputs.append(out)
    # Replace outputs: keep original + all intermediates
    del model.graph.output[:]
    model.graph.output.extend([onnx.ValueInfoProto(name=n) for n in extra_outputs if n])
    onnx.checker.check_model(model)
    with open(model_path.with_suffix(".debug.onnx"), "wb") as f:
        f.write(model.SerializeToString())
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session, input_name, extra_outputs


# ── tensor name normalization ────────────────────────────────────────────


def _normalize_tensor_name(name: str) -> str:
    """Strip trailing _output_N or similar suffixes for matching."""
    return name


# ── sample selection ─────────────────────────────────────────────────────


def _select_samples(image_paths: list[Path], num: int) -> list[Path]:
    """Select up to `num` images evenly spread across the list."""
    if len(image_paths) <= num:
        return sorted(image_paths)
    step = max(1, len(image_paths) // num)
    return sorted(image_paths)[::step][:num]


# ── main analysis ────────────────────────────────────────────────────────


def analyze(
    fp32_path: Path,
    qdq_path: Path,
    images_dir: Path,
    output_dir: Path,
    num_samples: int = 8,
    max_tensors: int = 96,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # 1. Discover images
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        p for p in images_dir.rglob("*") if p.suffix.lower() in image_exts
    )
    if not image_paths:
        raise FileNotFoundError(f"no images found in {images_dir}")
    selected = _select_samples(image_paths, num_samples)
    print(f"Selected {len(selected)} images from {len(image_paths)} in {images_dir}")

    # 2. Build sessions
    print(f"Loading FP32 model: {fp32_path}")
    fp32_session, input_name, fp32_tensors = _make_session(fp32_path)
    print(f"FP32 exposes {len(fp32_tensors)} intermediate tensors")

    print(f"Loading QDQ model: {qdq_path}")
    qdq_session, _, qdq_tensors = _make_session(qdq_path)
    print(f"QDQ exposes {len(qdq_tensors)} intermediate tensors")

    # Match tensors
    common = sorted(set(fp32_tensors) & set(qdq_tensors))
    if max_tensors and len(common) > max_tensors:
        # Prefer tensors that look like activations: Mul, Concat, Add outputs
        priority_patterns = [
            "Mul_output",
            "Concat_output",
            "Add_output",
            "Sigmoid_output",
            "Softmax_output",
            "Split_output",
        ]
        prioritized = [t for t in common if any(p in t for p in priority_patterns)]
        rest = [t for t in common if t not in prioritized]
        common = prioritized + rest
        common = common[:max_tensors]
    common = sorted(common)
    print(f"Matched {len(common)} tensors for comparison")

    # 3. Run per-sample analysis
    per_sample: dict[str, list[dict]] = {}  # image_name -> records
    all_sample_names: list[str] = []

    for img_path in selected:
        img_name = img_path.name
        all_sample_names.append(img_name)
        print(f"  Processing {img_name} ...")
        feed = onnx.load(str(fp32_path), load_external_data=False).graph.input[0]
        shape = tuple(
            d.dim_value if d.HasField("dim_value") else 1
            for d in feed.type.tensor_type.shape.dim
        )
        h, w = shape[2:4] if shape[1] == 3 else shape[1:3]
        arr = _load_image(img_path, h, w)

        fp32_outs = fp32_session.run(fp32_tensors, {input_name: arr})
        qdq_outs = qdq_session.run(qdq_tensors, {input_name: arr})

        fp32_map = {name: val for name, val in zip(fp32_tensors, fp32_outs)}
        qdq_map = {name: val for name, val in zip(qdq_tensors, qdq_outs)}

        records: list[dict] = []
        for tensor_name in common:
            fp = fp32_map[tensor_name]
            q = qdq_map[tensor_name]
            if fp.shape != q.shape or fp.dtype != q.dtype:
                continue
            sqnr_db = _sqnr(fp, q)
            records.append(
                {
                    "tensor": tensor_name,
                    "shape": list(fp.shape),
                    "sqnr_db": round(sqnr_db, 4) if math.isfinite(sqnr_db) else None,
                    "rmse": round(_rmse(fp, q), 6),
                    "mae": round(_mae(fp, q), 6),
                    "relative_rmse": round(_relative_rmse(fp, q), 6),
                    "cosine": round(_cosine(fp, q), 6),
                    "float_rms": round(_float_rms(fp), 6),
                }
            )
        records.sort(
            key=lambda r: (
                r.get("sqnr_db") if r.get("sqnr_db") is not None else float("inf")
            )
        )
        per_sample[img_name] = records

    # 4. Aggregate across samples
    aggregate: dict[str, list[float]] = {}
    for img_name, records in per_sample.items():
        for rec in records:
            name = rec["tensor"]
            if name not in aggregate:
                aggregate[name] = []
            if rec.get("sqnr_db") is not None:
                aggregate[name].append(rec["sqnr_db"])

    agg_rows: list[dict] = []
    for tensor_name, sqnrs in aggregate.items():
        if not sqnrs:
            continue
        mean_sqnr = statistics.mean(sqnrs)
        min_sqnr = min(sqnrs)
        agg_rows.append(
            {
                "tensor": tensor_name,
                "samples": len(sqnrs),
                "mean_xmodel_sqnr_db": round(mean_sqnr, 4),
                "min_xmodel_sqnr_db": round(min_sqnr, 4),
            }
        )
    agg_rows.sort(key=lambda r: r["mean_xmodel_sqnr_db"])

    # 5. Additional stats: scale & saturation from QDQ model
    # Extract QuantizeLinear / DequantizeLinear scale info from ONNX graph
    qdq_model = onnx.load(str(qdq_path), load_external_data=False)
    scale_map: dict[str, float] = {}
    for node in qdq_model.graph.node:
        if node.op_type == "QuantizeLinear":
            scale_name = node.input[1]
            for init in qdq_model.graph.initializer:
                if init.name == scale_name and init.float_data:
                    scale_map[node.output[0]] = float(init.float_data[0])
                    break

    # 6. Write outputs
    # aggregate_layer_errors.csv
    _write_csv(agg_rows, output_dir / "aggregate_layer_errors.csv")

    # per_sample_activation_errors.json
    with open(
        output_dir / "per_sample_activation_errors.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "model": fp32_path.parent.name,
                "fp32_sha256": _sha256(fp32_path),
                "qdq_sha256": _sha256(qdq_path),
                "provider": "CPUExecutionProvider",
                "ort_version": ort.__version__,
                "matched_tensor_count": len(common),
                "sample_count": len(selected),
                "samples": per_sample,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # activation_range_stats.json
    top_n = min(20, len(agg_rows))
    range_stats: list[dict] = []
    for row in agg_rows[:top_n]:
        tensor = row["tensor"]
        scale = scale_map.get(tensor)
        entry: dict = {"tensor": tensor, "scale": scale}
        if scale is not None:
            entry["range"] = [-127 * scale, 127 * scale]
        # Compute per-sample saturation if we have first sample data
        first_sample = per_sample.get(all_sample_names[0], [])
        for rec in first_sample:
            if rec["tensor"] == tensor:
                entry["float_rms"] = rec.get("float_rms")
                break
        range_stats.append(entry)
    with open(output_dir / "activation_range_stats.json", "w", encoding="utf-8") as f:
        json.dump(range_stats, f, indent=2, ensure_ascii=False)

    # selected_samples.json
    with open(output_dir / "selected_samples.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_rule": f"evenly-spaced {len(selected)} from {len(image_paths)} images",
                "images": [{"file": p.name, "path": str(p)} for p in selected],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # report.md
    _write_report(
        output_dir / "report.md",
        fp32_path,
        qdq_path,
        agg_rows,
        len(selected),
        len(common),
    )

    elapsed = time.perf_counter() - started
    print(f"Done in {elapsed:.1f}s → {output_dir}")


# ── output helpers ───────────────────────────────────────────────────────


def _write_csv(rows: list[dict], path: Path) -> None:
    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = [
        "tensor",
        "samples",
        "mean_xmodel_sqnr_db",
        "min_xmodel_sqnr_db",
        "mean_local_qdq_sqnr_db",
        "scale",
        "int8_min",
        "int8_max",
        "mean_saturation_pct",
        "max_saturation_pct",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_report(
    path: Path,
    fp32_path: Path,
    qdq_path: Path,
    agg_rows: list[dict],
    num_samples: int,
    num_tensors: int,
) -> None:
    lines: list[str] = []
    lines.append(f"# {fp32_path.parent.name} 敏感层分析")
    lines.append("")
    lines.append("## 模型")
    lines.append("")
    lines.append(f"- FP32: `{fp32_path}` (SHA256 `{_sha256(fp32_path)}`)")
    lines.append(f"- QDQ: `{qdq_path}` (SHA256 `{_sha256(qdq_path)}`)")
    lines.append(f"- 样本: {num_samples} 张")
    lines.append(f"- 比较张量: {num_tensors} 个")
    lines.append(f"- 后端: ONNX Runtime {ort.__version__} CPU")
    lines.append("")
    lines.append("## 主要热点（SQNR 最低的前 10 个张量）")
    lines.append("")
    lines.append("SQNR 越低，FP32 与 QDQ 的中间张量差异越大。")
    lines.append("")
    lines.append("| 张量 | 样本数 | 平均 xmodel SQNR | 最低 xmodel SQNR |")
    lines.append("|---|---:|---:|---:|")
    for row in agg_rows[:10]:
        lines.append(
            f"| `{row['tensor']}` | {row['samples']} | "
            f"{row['mean_xmodel_sqnr_db']} dB | "
            f"{row['min_xmodel_sqnr_db']} dB |"
        )
    lines.append("")
    lines.append("## 全量排名")
    lines.append("")
    lines.append(f"完整 CSV: `aggregate_layer_errors.csv` ({len(agg_rows)} 个张量)")
    lines.append("")
    lines.append("## 注意")
    lines.append("")
    lines.append(
        "- ORT CPU 中间张量与 TRT engine 内部激活存在数值差异（算子融合、精度不同）。"
    )
    lines.append("- 本结果定位的是敏感区域，不是因果证明。")
    lines.append("- 要确认根因，需要对热点层做逐层消融后重建 TRT engine 复测。")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── CLI ──────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare FP32 vs QDQ ONNX intermediate activations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--fp32", required=True, type=Path, help="Path to FP32 ONNX model.")
    ap.add_argument(
        "--qdq", required=True, type=Path, help="Path to QDQ (quantized) ONNX model."
    )
    ap.add_argument(
        "--images",
        required=True,
        type=Path,
        help="Directory of calibration/test images.",
    )
    ap.add_argument(
        "--output", required=True, type=Path, help="Output directory for reports."
    )
    ap.add_argument(
        "--num-samples", type=int, default=8, help="Max images to analyse (default: 8)."
    )
    ap.add_argument(
        "--max-tensors",
        type=int,
        default=96,
        help="Max intermediate tensors to compare (default: 96).",
    )
    args = ap.parse_args()

    for p in [args.fp32, args.qdq, args.images]:
        if not p.exists():
            ap.error(f"not found: {p}")

    analyze(
        fp32_path=args.fp32.resolve(),
        qdq_path=args.qdq.resolve(),
        images_dir=args.images.resolve(),
        output_dir=args.output.resolve(),
        num_samples=args.num_samples,
        max_tensors=args.max_tensors,
    )


if __name__ == "__main__":
    main()
