# 子代理验证编排

验证启动后，主 Agent 不直接在主上下文内逐条跑完长耗时命令，而是按阶段拆分给子代理执行并汇总返回的结构化结果。

## 1. 标准子代理角色

| 角色 | 职责范围 | 并发与工具要求 |
|---|---|---|
| `export-and-config` | 执行 `examples/export.py`（或 `qad-export`）导出 FP32/QDQ ONNX，检查 Q/DQ 节点，生成 manifest 与 HybridRT 配置（`generate_model_configs.py`），校验 `hrtc.cpp` 契约 | 可按模型并行；需 `EnableWriteTools=true`（或 `TypeName="self"`） |
| `trt-hrt-runner` | 执行 `DRY_RUN=1` 预检并运行 `tools/hrt/run_hrt_validation.sh` 完成 `trtexec` engine 构建、`hrt-validate` 推理与基础对比 | **同机同卡必须串行**（或显式绑定不同 `CUDA_VISIBLE_DEVICES`）；需 `EnableWriteTools=true` |
| `quant-analyst` | 运行 `compare_*_results.py`、`plot_score_distribution.py`、`analyze_quant_results.py`、`analyze_layer_sensitivity.py`，提炼精度差异与敏感层定位 | 可按任务完全并行；需 `EnableWriteTools=true`（写产物到 `record/`） |
| `validation-auditor` | 仅做配置/日志/产物核对与静态代码检查，不改动文件 | 可直接用内置 `research`（只读） |

## 2. 单任务 / 单阶段启动（`define_subagent` + `invoke_subagent`）

适合只验证单个模型，或只补跑某一个阶段（如只做层敏感度或只跑 `hrt-validate`）：

1. 若当前会话尚未定义专用子代理，先调用 `define_subagent`（`Name="qad-validator"`，`EnableWriteTools=true`，`SystemPrompt` 要求其严格读取对应参考文档、把产物落盘到 `record/<batch>/` 并仅返回紧凑 JSON 摘要）；也可直接复用内置 `self`。
2. 调用 `invoke_subagent` 时，`Prompt` 必须写明：
   - 本次任务的 `task`、`model_id`、权重/ONNX 路径、图片目录、可选 `gt`、输出目录 `record/<batch>/`；
   - 是否在本地或远端主机执行（如 `ssh gpu4090` 及可用 GPU 编号 `CUDA_VISIBLE_DEVICES`）；
   - 需要调用的具体参考文档（`references/export-and-config.md` / `references/hrt-validation.md` / `references/analysis.md`）；
   - 明确要求返回的 JSON 摘要字段（产物路径、核心指标、失败/未验证项）。
3. 发出 `invoke_subagent` 后无需轮询，结束当前回合或继续派发可并行的子代理，等待系统自动唤醒。

## 3. 多任务全流程启动（`run_workflow`）

多模型（例如 5 类任务全回归）或需要三阶段流水线执行时，调用 `run_workflow` 并指向 [scripts/validate_workflow.workflow](../scripts/validate_workflow.workflow)：

```json
{
  "ScriptPath": "/abs/path/to/QADAlchemy/.agents/skills/qad-validation/scripts/validate_workflow.workflow",
  "Description": "Run QAD export, HybridRT TRT validation, and result analysis across tasks",
  "Args": {
    "batch_dir": "record/validation_20261202",
    "remote_host": "gpu4090",
    "remote_workdir": "/root/WorkSpace/GithubProjects/QADAlchemy",
    "python_bin": ".venv/bin/python",
    "trtexec": "trtexec",
    "hrt_validate": "/path/to/hrt-validate",
    "gpu_ids": ["0", "1"],
    "run_miss_analysis": true,
    "run_sensitivity": true,
    "models": [
      {
        "model_id": "voc_detect",
        "task": "detect",
        "class_num": 20,
        "imgsz": 1280,
        "fp32_weights": "runs/detect/VOC0712-yolov8s2/weights/best.pt",
        "qad_weights": "runs/detect/VOC0712-yolov8s2-qad-full/weights/best.pt",
        "images": "dataset/VOC0712/val/images",
        "gt": ""
      }
    ]
  }
}
```

### 工作流阶段与返回契约

1. `phase("export_and_config")`：`parallel(models, ...)` 并行完成 ONNX 导出与 HybridRT 配置生成。
2. `phase("trt_hrt_validation")`：按 `gpu_ids` 分片（无多卡时退化为 `pipeline` 串行）执行 `run_hrt_validation.sh`（若未提供有效 `hrt_validate` / `trtexec`，子代理只执行 `DRY_RUN=1` 与契约校验并如实标记 `status="dry_run_only"`）。
3. `phase("analyze_and_summarize")`：`parallel` 拉起分析子代理执行 `plot_score_distribution.py`、`analyze_quant_results.py` 与 `analyze_layer_sensitivity.py`，统一返回结构化 JSON 供主 Agent 汇报或写入报告。
