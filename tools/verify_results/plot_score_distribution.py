#!/usr/bin/env python3
"""Plot score distributions directly from HybridRT result JSON files.

Example:
  python tools/verify_results/plot_score_distribution.py \
    --series "FP32=record/hrt/predictions/model_fp32_trt.json" \
    --series "QDQ=record/hrt/predictions/model_qdq_trt.json" \
    --title "Model val" \
    --output record/score_distribution/model_val
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

COLORS = {"FP32": "#ff0000", "QDQ": "#00ffff"}
FALLBACK_COLORS = ("#2878b5", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2")


def load_scores(path: Path, class_id: int | None) -> tuple[list[float], int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    scores: list[float] = []
    for image in data.get("images", []):
        for box in image.get("results", []):
            if class_id is not None and int(box["class_id"]) != class_id:
                continue
            scores.append(float(box["score"]))
    return scores, len(data.get("images", []))


def bin_scores(scores: list[float], min_score: float, max_score: float, bins: int):
    values = [score for score in scores if min_score <= score <= max_score]
    counts = [0] * bins
    for score in values:
        index = min(bins - 1, int((score - min_score) / (max_score - min_score) * bins))
        counts[index] += 1
    centers = [
        min_score + (index + 0.5) * (max_score - min_score) / bins
        for index in range(bins)
    ]
    return values, centers, counts


def smooth_counts(counts: list[int], radius: int):
    smoothed = []
    for index in range(len(counts)):
        low = max(0, index - radius)
        high = min(len(counts), index + radius + 1)
        smoothed.append(sum(counts[low:high]) / (high - low))
    return smoothed


def xml(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def chart(
    title: str,
    series,
    min_score: float,
    max_score: float,
    bins: int,
    radius: int,
    output: Path,
    draw_min_score: float | None = None,
) -> list[tuple]:
    width, height = 1180, 680
    left, right = 100, 1080
    top, panel_h = 155, 440
    rows = []
    curves = []
    draw_min_score = (
        min_score if draw_min_score is None else max(min_score, draw_min_score)
    )
    fallback_idx = 0
    for label, predictions in series:
        scores, centers, counts = bin_scores(predictions, min_score, max_score, bins)
        rows.append((label, scores, counts))
        draw_counts = [
            count if center >= draw_min_score else 0
            for center, count in zip(centers, counts)
        ]
        color = COLORS.get(label)
        if color is None:
            color = FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)]
            fallback_idx += 1
        curves.append((label, draw_counts, color))
    smoothed = [
        (label, smooth_counts(counts, radius), color) for label, counts, color in curves
    ]
    ymax = max((max(values) for _, values, _ in smoothed), default=1) or 1
    ymax = max(5, math.ceil(ymax / 5) * 5)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,"Noto Sans CJK SC",sans-serif;fill:#202938}'
        ".title{font-size:24px;font-weight:bold}.lab{font-size:13px}.note{font-size:14px}</style>",
        f'<text x="590" y="38" text-anchor="middle" class="title">{xml(title)}：score 分布对比</text>',
        f'<text x="590" y="67" text-anchor="middle" class="note">'
        f"统计 score∈[{min_score:.2f},{max_score:.2f}]；仅绘制 score≥{draw_min_score:.2f}；"
        f"原始分箱宽度 {(max_score - min_score) / bins:.3f}；"
        f"图线为 {2 * radius + 1} 段居中移动平均</text>",
    ]
    for tick in range(5):
        y = top + panel_h - tick * panel_h / 4
        parts += [
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e3e8ed"/>',
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="lab">{ymax * tick / 4:.0f}</text>',
        ]
    for tick in range(6):
        value = min_score + tick * (max_score - min_score) / 5
        x = left + tick * (right - left) / 5
        parts += [
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + panel_h}" stroke="#f0f2f4"/>',
            f'<text x="{x:.1f}" y="{top + panel_h + 20}" text-anchor="middle" class="lab">{value:.2f}</text>',
        ]
    for _, values, color in smoothed:
        points = []
        for index, count in enumerate(values):
            score = min_score + (index + 0.5) * (max_score - min_score) / bins
            x = left + (score - min_score) / (max_score - min_score) * (right - left)
            y = top + panel_h - count / ymax * panel_h
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
    parts += [
        f'<line x1="{left}" y1="{top + panel_h}" x2="{right}" y2="{top + panel_h}" stroke="#536171"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + panel_h}" stroke="#536171"/>',
    ]
    legend_x = left + 12
    for label, counts, color in curves:
        parts += [
            f'<line x1="{legend_x}" y1="{top + 15}" x2="{legend_x + 25}" y2="{top + 15}" stroke="{color}" stroke-width="3"/>',
            f'<text x="{legend_x + 31}" y="{top + 20}" class="lab">{xml(label)} (n={sum(counts):,})</text>',
        ]
        legend_x += 220
    parts += [
        f'<text x="40" y="{top + panel_h / 2}" transform="rotate(-90 40 {top + panel_h / 2})" '
        f'text-anchor="middle" class="lab">检测框数量</text>',
        f'<text x="590" y="{height - 24}" text-anchor="middle" class="lab">score</text>',
        "</svg>",
    ]
    output.write_text("\n".join(parts), encoding="utf-8")
    return rows


def write_csv(
    output: Path,
    rows,
    min_score: float,
    max_score: float,
    bins: int,
    series_paths: dict[str, Path],
    class_id: int | None,
) -> None:
    with (output / "score_bins.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "series",
                "source",
                "class_id",
                "score_bin_start",
                "score_bin_end",
                "score_bin_center",
                "count",
            ]
        )
        for label, _scores, counts in rows:
            for index, count in enumerate(counts):
                low = min_score + index * (max_score - min_score) / bins
                high = low + (max_score - min_score) / bins
                writer.writerow(
                    [
                        label,
                        series_paths[label],
                        "all" if class_id is None else class_id,
                        f"{low:.4f}",
                        f"{high:.4f}",
                        f"{(low + high) / 2:.4f}",
                        count,
                    ]
                )
    with (output / "score_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "series",
                "source",
                "class_id",
                "included_scores",
                "mean_score",
                "median_score",
            ]
        )
        for label, scores, _counts in rows:
            values = sorted(scores)
            writer.writerow(
                [
                    label,
                    series_paths[label],
                    "all" if class_id is None else class_id,
                    len(values),
                    f"{sum(values) / len(values):.6f}" if values else "",
                    f"{values[len(values) // 2]:.6f}" if values else "",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--series",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="重复指定；直接传入 HRT result JSON，例如 FP32=path.json",
    )
    parser.add_argument("--title", default="HRT score")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for score distribution",
    )
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--max-score", type=float, default=1.0)
    parser.add_argument("--bins", type=int, default=75)
    parser.add_argument("--smooth-radius", type=int, default=2)
    args = parser.parse_args()
    if args.min_score < 0 or args.max_score <= args.min_score or args.bins <= 0:
        raise SystemExit("invalid score range or bins")

    series = []
    series_paths: dict[str, Path] = {}
    for item in args.series:
        label, separator, raw_path = item.partition("=")
        if not separator:
            label, raw_path = Path(item).stem, item
        path = Path(raw_path)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.exists():
            raise SystemExit(f"missing JSON: {path}")
        label = label.strip()
        if label in series_paths:
            raise SystemExit(f"duplicate series label: {label}")
        scores, _images = load_scores(path, args.class_id)
        series.append((label, scores))
        series_paths[label] = path

    args.output.mkdir(parents=True, exist_ok=True)
    rows = chart(
        args.title,
        series,
        args.min_score,
        args.max_score,
        args.bins,
        args.smooth_radius,
        args.output / "score_curves.svg",
    )
    write_csv(
        args.output,
        rows,
        args.min_score,
        args.max_score,
        args.bins,
        series_paths,
        args.class_id,
    )
    with (args.output / "README.md").open("w", encoding="utf-8") as handle:
        handle.write(f"# {args.title} score 分布\n\n")
        handle.write("生成命令中的 `--series`：\n\n")
        for label, path in series_paths.items():
            handle.write(f"- `{label}`：`{path}`\n")
        handle.write(
            "\n输出：`score_curves.svg`、`score_bins.csv`、`score_summary.csv`。\n"
        )
    print(f"wrote {args.output / 'score_curves.svg'}")


if __name__ == "__main__":
    main()
