# QADAlchemy (`qad-alchemy`) 仓库规范

适用于仓库自有源码、脚本、配置和文档。仓库覆盖图像分类和目标检测的 FP32 训练、量化感知训练与蒸馏，以及 ONNX 导出。

## 代码与配置

- `qad_alchemy/cli/` 负责命令行入口（安装后暴露 `qad-train`、`qad-finetune`、`qad-export`），`examples/` 存放对应示例脚本（`train.py`、`qad.py`、`export.py`）；训练和导出实现分别放在 `qad_alchemy/qad/` 和 `qad_alchemy/export/`，通用逻辑放在 `qad_alchemy/utils/`，数据集辅助工具放在 `tools/`。
- QAD 和导出的任务实现分别放在 `qad_alchemy/qad/task/` 和 `qad_alchemy/export/task/`。QAD Trainer 集中放在 `qad_alchemy/qad/trainer/`。
- 修改 CLI 参数、默认值、任务支持或导出产物时，同步检查入口、`config/`、测试和 README。保持已有调用方式和 checkpoint 的兼容性，计划中的兼容性变更需明确记录。
- 对 Ultralytics 或 ModelOpt 内部接口的依赖集中在相关模块。修改这些接口的调用时，记录实际验证的依赖版本。涉及 checkpoint 字段时，同时检查写入、恢复和导出路径。
- 保持改动聚焦，沿用项目已有 Python 与 Bash 风格。测试和运行配置通过参数指定数据、权重和输出目录，机器路径及凭据保留在本地环境。

## 测试与验证

- 修改 Python 后执行 `python3 -m compileall -q qad_alchemy examples tools tests`。修改 Bash 后，对相关脚本逐个运行 `bash -n`。
- 修改 CLI 或配置时，运行 `python3 -m unittest discover -s tests -v`，并验证 `qad_alchemy.cli.{train,qad,export}` 与 `examples/{train,qad,export}.py` 的 `--help` 和参数解析。
- 修改训练、蒸馏、校准或分布式流程时，用小数据集跑通受影响任务，检查训练退出状态、指标和 checkpoint。修改多卡流程时增加至少双卡的验证。共用逻辑变化时覆盖检测和分类。
- 修改 checkpoint 或导出时，用受影响任务的已有权重和新生成的权重验证恢复及导出。检查实际产物、输入输出形状和固定样本的输出误差。涉及量化导出时同时检查 ONNX 的 Q/DQ 结构。
- 回归用例放在 `tests/`，优先使用小型构造数据。需要 GPU、模型或数据集的验证记录实际命令、依赖版本和结果。缺少条件时说明哪条链路未验证及原因。语法检查与单元测试只覆盖各自检查的部分。
- macOS 本机使用 `uv sync --python 3.12` 安装依赖，用 `uv run python tests/smoke_qad.py --device cpu --work-dir <新的输出目录>` 验证检测和分类链路。

### QAD 验证入口

在本仓库，单说“验证”“跑验证”“重新验证”“HRT 验证”，或请求导出 FP32/INT8 ONNX、生成 HybridRT 配置、对比 5 类任务量化结果、分析 score 分布、错误案例或层敏感度时，读取 `.agents/skills/qad-validation/SKILL.md` 并执行对应阶段。明确要求单元测试或代码检查时按指定范围执行。

### gpu4090 远程验证

- 固定验证目录为 `/root/WorkSpace/GithubProjects/QADAlchemy`。验证前同步本次源码，保留远程 `.venv/`、数据和训练产物。环境使用仓库内 `.venv` 与 `requirements.txt`。
- 使用 Python 3.12 和 CUDA 12.8 的 PyTorch wheel。当前锁定 `torch==2.11.0+cu128`、`torchvision==0.26.0+cu128`。Ultralytics 使用 PyPI 的官方发行版。首次在验证目录中执行以下命令。

  ```bash
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
  uv pip check --python .venv/bin/python
  ```

- 用户要求只安装环境或已有后台训练时，限于环境安装和依赖检查。安排训练、量化和导出验证前先确认有可用资源。

## 提交

- 经用户明确要求后提交或推送。提交和推送分别授权，保留已有提交历史。
- 标题使用 `<type>: <summary>`，采用英文动词开头，最多 72 字符，末尾省略句号。类型使用 `feat`、`fix`、`perf`、`chore`、`doc`、`test` 或 `ci`。性能改动在正文记录测试条件和前后数据。
- 每次提交围绕一个完整目的，同步纳入相关调用方、配置、测试和文档。较大改动在正文说明原因、兼容性影响、验证结果和未验证范围。
- 提交前审查工作区和暂存区，执行 `git diff --check` 和 `git diff --cached --check`。只暂存本次范围内的文件。数据集、模型权重、导出产物、训练输出、环境目录、缓存和凭据留在本地。
