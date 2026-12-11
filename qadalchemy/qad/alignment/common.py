"""Shared FP32-vs-INT8 alignment metrics, greedy matching, and per-class logit affine calibration."""

import math


def greedy_match(t_scores, s_scores, t_cls, s_cls, iou_matrix, iou_threshold):
    """Greedily pair teacher and student predictions given a precomputed (Nt, Ns) IoU matrix."""
    import numpy as np

    used = np.zeros(len(s_scores), dtype=bool)
    records = []
    for i in np.argsort(-t_scores):
        if len(s_scores):
            candidates = np.where(
                ~used & (iou_matrix[i] >= iou_threshold), iou_matrix[i], -1.0
            )
            j = int(candidates.argmax())
            if candidates[j] >= iou_threshold:
                used[j] = True
                records.append(
                    (t_scores[i], s_scores[j], float(candidates[j]), int(t_cls[i]))
                )
                continue
        records.append((t_scores[i], 0.0, 0.0, int(t_cls[i])))
    records.extend(
        (0.0, s_scores[j], 0.0, int(s_cls[j])) for j in np.flatnonzero(~used)
    )
    return records


def match_box_detections(teacher, student, iou_threshold):
    """Match horizontal-box detections shaped (N, >=6) with [x1, y1, x2, y2, conf, cls, ...]."""
    import numpy as np
    from ultralytics.utils.metrics import box_iou

    t_scores = teacher[:, 4].cpu().numpy()
    s_scores = student[:, 4].cpu().numpy()
    t_cls = teacher[:, 5].cpu().numpy().astype(int)
    s_cls = student[:, 5].cpu().numpy().astype(int)
    if len(teacher) and len(student):
        iou = box_iou(teacher[:, :4], student[:, :4])
        iou[teacher[:, 5:6] != student[:, 5].unsqueeze(0)] = 0
        iou_matrix = iou.cpu().numpy()
    else:
        iou_matrix = np.zeros((len(teacher), len(student)), dtype=np.float32)
    return greedy_match(t_scores, s_scores, t_cls, s_cls, iou_matrix, iou_threshold)


def wasserstein_1d(u, v):
    import numpy as np

    if u.size == 0 or v.size == 0:
        return 0.0 if (u.size == 0 and v.size == 0) else 1.0
    u_sorted = np.sort(u)
    v_sorted = np.sort(v)
    all_vals = np.concatenate((u_sorted, v_sorted))
    all_vals.sort(kind="mergesort")
    deltas = np.diff(all_vals)
    u_cdf = np.searchsorted(u_sorted, all_vals[:-1], side="right") / u_sorted.size
    v_cdf = np.searchsorted(v_sorted, all_vals[:-1], side="right") / v_sorted.size
    return float(np.sum(np.abs(u_cdf - v_cdf) * deltas))


def alignment_stats(t_pair, s_pair, ious, focus):
    import numpy as np

    keep = np.maximum(t_pair, s_pair) >= focus
    diff = np.abs(t_pair - s_pair)[keep]
    grid = np.arange(focus, 0.951, 0.05)
    if grid.size == 0 or abs(grid[0] - focus) > 1e-9:
        grid = np.concatenate(([focus], grid[grid > focus + 1e-9]))
    n_teacher = (t_pair[t_pair > 0][:, None] >= grid).sum(0)
    n_student = (s_pair[s_pair > 0][:, None] >= grid).sum(0)
    # Weight threshold count errors by teacher count to avoid jitter from tiny-sample high thresholds.
    denom = float(n_teacher.sum())
    count_err = float(np.abs(n_student - n_teacher).sum() / denom) if denom > 0 else 0.0
    matched = keep & (t_pair > 0) & (s_pair > 0)
    keep_count = max(int(keep.sum()), 1)
    only_teacher = int(((t_pair >= focus) & (s_pair == 0)).sum())
    only_student = int(((s_pair >= focus) & (t_pair == 0)).sum())
    return {
        "score_mae": float(diff.mean()) if diff.size else 0.0,
        "score_p95": float(np.quantile(diff, 0.95)) if diff.size else 0.0,
        "score_bias": float((s_pair - t_pair)[matched].mean())
        if matched.any()
        else 0.0,
        "wasserstein": wasserstein_1d(t_pair[t_pair >= focus], s_pair[s_pair >= focus]),
        "count_err": count_err,
        "match_iou75": float((matched & (ious >= 0.75)).sum() / keep_count),
        "match_iou90": float((matched & (ious >= 0.90)).sum() / keep_count),
        "matched_iou_mean": float(ious[matched].mean()) if matched.any() else 0.0,
        "unmatched": float(1 - matched.sum() / keep_count),
        "only_teacher": float(only_teacher),
        "only_student": float(only_student),
        "n_teacher": float(n_teacher[0]),
        "n_student": float(n_student[0]),
    }


def alignment_fitness(stats):
    return (
        1.0
        - stats["score_mae"]
        - stats["count_err"]
        - stats["wasserstein"]
        - 0.5 * (1.0 - stats["match_iou75"])
        - 0.25 * (1.0 - stats["match_iou90"])
    )


def fit_logit_affine(t_pair, s_pair, cls_pair, nc, focus, min_samples=30):
    """Fit per-class s' = sigmoid(a_c * logit(s) + b_c) on matched focus-region pairs."""
    import numpy as np
    import torch

    a_vec = [1.0] * nc
    b_vec = [0.0] * nc
    base_mask = (t_pair > 0) & (s_pair > 0) & (np.maximum(t_pair, s_pair) >= focus)
    for c in range(nc):
        mask = base_mask & (cls_pair == c)
        if int(mask.sum()) < min_samples:
            continue
        logits = torch.logit(
            torch.tensor(s_pair[mask], dtype=torch.float64).clamp(1e-6, 1 - 1e-6)
        )
        target = torch.tensor(t_pair[mask], dtype=torch.float64)
        log_a = torch.zeros((), dtype=torch.float64, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [log_a, b], lr=0.5, max_iter=200, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            loss = (torch.sigmoid(log_a.exp() * logits + b) - target).pow(2).mean()
            loss.backward()
            return loss

        optimizer.step(closure)
        a_c, b_c = float(log_a.detach().exp()), float(b.detach())
        if (
            math.isfinite(a_c)
            and math.isfinite(b_c)
            and 0.5 <= a_c <= 2.0
            and -1.0 <= b_c <= 1.0
        ):
            a_vec[c], b_vec[c] = a_c, b_c
    return a_vec, b_vec


def fold_logit_affine(model, a_vec, b_vec):
    """Fold per-class z'_c = a_c*z_c + b_c into cv3[-1] (a_c > 0 keeps per-channel INT8 weights exact)."""
    import torch

    with torch.no_grad():
        for branch in model.model[-1].cv3:
            conv = branch[-1]
            a_t = torch.tensor(
                a_vec, dtype=conv.weight.dtype, device=conv.weight.device
            )
            b_t = torch.tensor(
                b_vec, dtype=conv.weight.dtype, device=conv.weight.device
            )
            conv.weight.mul_(a_t.view(-1, 1, 1, 1))
            if conv.bias is not None:
                conv.bias.mul_(a_t).add_(b_t)
            quantizer = getattr(conv, "weight_quantizer", None)
            if (
                quantizer is not None
                and quantizer.is_enabled
                and getattr(quantizer, "amax", None) is not None
            ):
                if quantizer.amax.numel() == len(a_vec):
                    quantizer.amax = quantizer.amax * a_t.to(quantizer.amax).view_as(
                        quantizer.amax
                    )
                else:
                    quantizer.amax = quantizer.amax * a_t.max().to(quantizer.amax)
    return model


def has_nontrivial_affine(a_vec, b_vec, tol=1e-4):
    return any(abs(a - 1.0) > tol for a in a_vec) or any(abs(b) > tol for b in b_vec)


def get_alignment(task):
    import importlib

    if task not in {"detect", "obb", "segment", "pose"}:
        raise ValueError(f"alignment evaluation is not supported for task {task!r}")
    return importlib.import_module(f".{task}", __package__)
