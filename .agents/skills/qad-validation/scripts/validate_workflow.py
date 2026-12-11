"""Asynchronous QAD and HybridRT validation workflow."""

import json

EXPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "model_id": {"type": "string"},
        "task": {"type": "string"},
        "fp32_onnx": {"type": "string"},
        "qdq_onnx": {"type": "string"},
        "fp32_config": {"type": "string"},
        "qdq_config": {"type": "string"},
        "status": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": [
        "model_id",
        "task",
        "fp32_onnx",
        "qdq_onnx",
        "fp32_config",
        "qdq_config",
        "status",
    ],
}

HRT_SCHEMA = {
    "type": "object",
    "properties": {
        "model_id": {"type": "string"},
        "status": {"type": "string"},
        "fp32_pred": {"type": "string"},
        "qdq_pred": {"type": "string"},
        "compare_json": {"type": "string"},
        "score_dir": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": [
        "model_id",
        "status",
        "fp32_pred",
        "qdq_pred",
        "compare_json",
        "score_dir",
    ],
}

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "model_id": {"type": "string"},
        "status": {"type": "string"},
        "miss_summary": {"type": "string"},
        "sensitivity_report": {"type": "string"},
        "highlights": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["model_id", "status", "highlights"],
}


async def run_validation(args, *, agent, parallel, pipeline, phase, log):
    models = args.get("models") or []
    if not models:
        raise ValueError("Args['models'] must contain at least one model entry.")

    batch_dir = args.get("batch_dir", "record/validation_run")
    python_bin = args.get("python_bin", "python3")
    trtexec = args.get("trtexec", "trtexec")
    hrt_validate = args.get("hrt_validate", "")
    remote_host = args.get("remote_host", "")
    remote_workdir = args.get("remote_workdir", "")
    gpu_ids = args.get("gpu_ids") or ["0"]
    run_miss = bool(args.get("run_miss_analysis", True))
    run_sens = bool(args.get("run_sensitivity", False))

    exec_env = (
        f"On remote host `{remote_host}` inside `{remote_workdir}` (via ssh)"
        if remote_host
        else "In the current workspace root"
    )

    def _export_prompt(entry: dict) -> str:
        mid = entry["model_id"]
        return (
            f"Export FP32/QDQ ONNX and generate HybridRT TRT configs for {mid}.\n"
            f"{exec_env}, read `.agents/skills/qad-validation/references/export-and-config.md` and run:\n"
            f"1. Export FP32 ONNX from `{entry['fp32_weights']}` and QDQ ONNX from `{entry['qad_weights']}` "
            f"via `{python_bin} examples/export.py --task {entry['task']} --imgsz {entry.get('imgsz', 640)}` "
            f"into `{batch_dir}/{mid}/onnx/` (reuse existing files only if explicitly valid).\n"
            f"2. Write/update `{batch_dir}/{mid}/manifest.json` from entry `{json.dumps(entry, ensure_ascii=False)}` "
            f"with `fp32_engine`=`{batch_dir}/{mid}/engines/{mid}_fp32.engine` and "
            f"`qdq_engine`=`{batch_dir}/{mid}/engines/{mid}_qdq.engine`.\n"
            f"3. Run `{python_bin} tools/hrt/generate_model_configs.py --manifest {batch_dir}/{mid}/manifest.json "
            f"--output-dir {batch_dir}/hrt_configs` and verify the generated JSON schema.\n"
            "Return the exact paths and status (`ok` or `failed`) via `finish`."
        )

    def _hrt_prompt(item: dict, gpu_id: str) -> str:
        mid = item["model_id"]
        entry = next(m for m in models if m["model_id"] == mid)
        gt_flag = f"--gt {entry['gt']}" if entry.get("gt") else ""
        return (
            f"Run HybridRT TRT validation for {mid} on GPU {gpu_id}.\n"
            f"{exec_env}, read `.agents/skills/qad-validation/references/hrt-validation.md`:\n"
            f"1. Run preflight: `DRY_RUN=1 bash tools/hrt/run_hrt_validation.sh --task {item['task']} "
            f"--fp32-onnx {item['fp32_onnx']} --qdq-onnx {item['qdq_onnx']} "
            f"--fp32-config {item['fp32_config']} --qdq-config {item['qdq_config']} "
            f"--images {entry['images']} --output-dir {batch_dir}/{mid} --name {mid} {gt_flag}`.\n"
            f"2. Check if `{trtexec}` and `{hrt_validate or 'hrt-validate'}` exist and are executable. "
            f"If available, run with `CUDA_VISIBLE_DEVICES={gpu_id} PYTHON={python_bin} TRTEXEC={trtexec} "
            f"HRT_VALIDATE={hrt_validate}`. If missing, stop after DRY_RUN + synthetic contract check and report "
            f"`status='dry_run_only'` with the exact gap in `notes`.\n"
            "Return exact output paths via `finish`."
        )

    def _analysis_prompt(hrt_item: dict, exp_item: dict) -> str:
        mid = hrt_item["model_id"]
        entry = next(m for m in models if m["model_id"] == mid)
        gt_flag = f"--gt {entry['gt']}" if entry.get("gt") else ""
        return (
            f"Analyze validation artifacts for {mid}.\n"
            f"{exec_env}, read `.agents/skills/qad-validation/references/analysis.md`:\n"
            f"- Original status from HRT stage: `{hrt_item['status']}`.\n"
            f"- Inspect `{hrt_item['compare_json']}` and `{hrt_item['score_dir']}` if they exist.\n"
            f"- If predictions exist and `run_miss_analysis={run_miss}` (non-classify), run "
            f"`{python_bin} tools/verify_results/analyze_quant_results.py --fp32 {hrt_item['fp32_pred']} "
            f"--int8 {hrt_item['qdq_pred']} --images {entry['images']} "
            f"--output {batch_dir}/quant_result_analysis/{mid} {gt_flag} --max-images 10`.\n"
            f"- If `run_sensitivity={run_sens}`, run "
            f"`{python_bin} tools/verify_results/analyze_layer_sensitivity.py --fp32 {exp_item['fp32_onnx']} "
            f"--qdq {exp_item['qdq_onnx']} --images {entry['images']} "
            f"--output {batch_dir}/sensitive_layer_analysis/{mid}`.\n"
            "Return concise factual highlights and artifact paths via `finish`."
        )

    phase("export_and_config")
    exported = await parallel(
        models,
        lambda entry: agent(
            _export_prompt(entry),
            schema=EXPORT_SCHEMA,
            role=f"Export {entry['model_id']}",
            type_name="self",
        ),
    )
    log("Export phase completed:", [e["model_id"] for e in exported])

    phase("trt_hrt_validation")
    # Shard models by available GPU IDs so each GPU runs sequentially without OOM/contention.
    gpu_buckets = [[] for _ in gpu_ids]
    for idx, exp in enumerate(exported):
        gpu_buckets[idx % len(gpu_buckets)].append(exp)

    bucket_pairs = [(gpu_ids[i], b) for i, b in enumerate(gpu_buckets) if b]
    hrt_nested = await parallel(
        bucket_pairs,
        lambda pair: pipeline(
            pair[1],
            lambda exp: agent(
                _hrt_prompt(exp, pair[0]),
                schema=HRT_SCHEMA,
                role=f"HRT {exp['model_id']} (GPU {pair[0]})",
                type_name="self",
            ),
        ),
    )
    hrt_results = [item for sub in hrt_nested for item in sub]
    log("HRT phase completed:", [(r["model_id"], r["status"]) for r in hrt_results])

    phase("analyze_and_summarize")
    exp_by_id = {e["model_id"]: e for e in exported}
    analyses = await parallel(
        hrt_results,
        lambda h: agent(
            _analysis_prompt(h, exp_by_id[h["model_id"]]),
            schema=ANALYSIS_SCHEMA,
            role=f"Analyze {h['model_id']}",
            type_name="self",
        ),
    )

    summary = {
        "batch_dir": batch_dir,
        "exported": exported,
        "hrt": hrt_results,
        "analyses": analyses,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
