---
name: qad-validation
description: 在 QADAlchemy (qadalchemy) 中通过子代理编排执行 FP32/INT8/FP8 QAD 模型的 ONNX 导出、HybridRT TensorRT 配置生成与推理验证、5 类任务精度一致性对比，以及 score 分布、错误案例和层敏感度分析。用户说“验证”“跑验证”“重新验证”“HRT 验证”“对比量化结果”或请求上述分析时使用。明确要求单元测试或代码检查时按对应任务执行。
---

# QAD 模型验证（子代理编排 · TensorRT + HybridRT）

从仓库根目录运行。本仓库仅支持与 ModelOpt 匹配的 TensorRT（不支持 TensorRT 8.6 与 OpenVINO），默认使用 Ultralytics `normal` 导出形式（已解码、无 NMS）并统一通过 HybridRT（`hrt-validate`）进行推理验证。

沿用当前会话中的任务类型（`detect` / `obb` / `segment` / `pose` / `classify`）、权重、数据集和输出目录；未指定目录时，临时验证产物统一写入 `record/<batch>/`（仓库已忽略，避免污染工作区）。只请求某阶段时复用已有产物，按需补齐缺失输入。

## 子代理执行模式（默认）

进入验证流程时，**主 Agent 负责输入校验、资源分配与最终汇总，具体执行直接通过子代理启动**，避免训练/推理日志和中间诊断报告挤占主会话上下文：

- **单任务 / 单阶段验证**：调用 `define_subagent`（`EnableWriteTools=true`，只读检查可用 `research`）+ `invoke_subagent`（或 `TypeName="self"`）启动对应角色子代理完成任务并回传结构化摘要。
- **多任务 / 多阶段全流程验证**：优先通过 `run_workflow` 执行 [scripts/validate_workflow.workflow](scripts/validate_workflow.workflow)（传入本次验证 `Args`），或按任务并行拉起多个 `invoke_subagent`。
- **GPU 互斥约束**：同一台 GPU 主机上的 `trtexec` 构建与 `hrt-validate` 推理必须串行（`pipeline`）或按卡号隔离（`CUDA_VISIBLE_DEVICES=0/1`）；ONNX 结构检查、配置生成与结果诊断分析可安全并行（`parallel`）。

| 阶段 / 主题 | 内容 | 操作指南 |
|---|---|---|
| 0. 子代理与编排 | 子代理角色定义、`invoke_subagent` / `run_workflow` 调度与输出 Schema | [子代理验证编排](references/subagent-workflow.md) |
| 1. 导出与配置 | FP32 / INT8 QDQ ONNX 导出、生成 HybridRT TensorRT 配置 | [导出与 HRT 配置](references/export-and-config.md) |
| 2. 推理与对比 | `trtexec` 构建 engine、`hrt-validate` 推理、5 类任务统一口径对比 | [HybridRT 验证流程](references/hrt-validation.md) |
| 3. 诊断与分析 | Score 分布、错误案例可视化、层敏感度分析、数据集分析与输出目录约定 | [结果分析与目录约定](references/analysis.md) |

每次验证需核对：FP32 与 QDQ 使用同一模型结构、同一输入尺寸与预处理、同一测试图片集；最终报告中明确记录输出路径、实际 split、缺失 GT 或未验证链路（例如缺少 `trtexec` / `hrt-validate` 时的受限范围）。
