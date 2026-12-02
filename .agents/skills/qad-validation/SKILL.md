---
name: qad-validation
description: 在 qad-toolkit 中执行 FP32/INT8 QAD 模型的 ONNX 导出、HybridRT TensorRT 配置生成与推理验证、5 类任务精度一致性对比，以及 score 分布、错误案例和层敏感度分析。用户说“验证”“跑验证”“重新验证”“HRT 验证”“对比量化结果”或请求上述分析时使用。明确要求单元测试或代码检查时按对应任务执行。
---

# QAD 模型验证（TensorRT + HybridRT）

从仓库根目录运行。本仓库仅支持与 ModelOpt 匹配的 TensorRT（不支持 TensorRT 8.6 与 OpenVINO），默认使用 Ultralytics `normal` 导出形式（已解码、无 NMS）并统一通过 HybridRT（`hrt-validate`）进行推理验证。

沿用当前会话中的任务类型（`detect` / `obb` / `segment` / `pose` / `classify`）、权重、数据集和输出目录；未指定目录时，临时验证产物统一写入 `record/<batch>/`（仓库已忽略，避免污染工作区）。只请求某阶段时复用已有产物，按需补齐缺失输入。

| 阶段 | 内容 | 操作指南 |
|---|---|---|
| 1. 导出与配置 | FP32 / INT8 QDQ ONNX 导出、生成 HybridRT TensorRT 配置 | [导出与 HRT 配置](references/export-and-config.md) |
| 2. 推理与对比 | `trtexec` 构建 engine、`hrt-validate` 推理、5 类任务统一口径对比 | [HybridRT 验证流程](references/hrt-validation.md) |
| 3. 诊断与分析 | Score 分布、错误案例可视化、层敏感度分析、数据集分析与输出目录约定 | [结果分析与目录约定](references/analysis.md) |

每次验证需核对：FP32 与 QDQ 使用同一模型结构、同一输入尺寸与预处理、同一测试图片集；报告中明确记录输出路径、实际 split、缺失 GT 或未验证链路（例如缺少 `trtexec` / `hrt-validate` 时的受限范围）。
