# qad-toolkit 架构评审记录（2026-12-01）

## 范围

本次评审覆盖仓库全部代码（约 3000 行 Python）：`train.py` / `qad.py` / `export.py` 三个入口、`core/`（`qad`、`export`、`utils`）、`scripts/` 启动脚本、`tools/` 数据工具。

整体分层清晰（入口 → `core` 内部包 → JSON 配置启动脚本）。问题主要集中在三处：**与 Ultralytics 的耦合方式**、**参数和配置的流转**、**训练产出的 checkpoint 与导出之间的约定**。下面按严重程度排列。

---

## 一、核心设计问题

### 1. 深度侵入 Ultralytics 内部实现，升级容易出问题（高）

- `BaseQADTrainer` 用 mixin 继承 `DetectionTrainer` / `ClassificationTrainer`，改写了 `_model_train`、`_handle_nan_recovery`、`save_model`、`final_eval`、`validate` 等私有或半私有方法（`core/qad/base.py`）。
- 蒸馏在 `on_train_start` 回调里直接替换 `student.loss`，再用 forward pre-hook 加一个闭包里的 `features` 字典传中间特征，特征要靠 `pop` 的先后顺序才能对上（`core/qad/detect.py` 中 `setup_detect_distillation`，`core/qad/classify.py` 中 `setup_classify_distillation`）。验证、额外的 forward、DDP 等情况都可能让 hook 状态错乱。
- `install_dataloader_cleanup_fix()` 在运行时对 `InfiniteDataLoader.__init__/__del__` 打猴子补丁（`core/utils/common.py`）。
- `ensure_env()` 在运行时把上级目录的 `ultralytics` 源码插到 `sys.path` 和 `PYTHONPATH` 前面。实际用的是哪份 Ultralytics 取决于目录结构，没有版本锁定。
- `requirements.txt` 和代码对不上：缺少 `ultralytics`、`nvidia-modelopt`、`onnx`，却有用不到的 `timm`、`lmdb`，注释还写着 "FP32 classification training"。

**建议**：锁定 Ultralytics 和 ModelOpt 的版本；把蒸馏 loss 写成独立模块，由 trainer 显式调用，不要替换模型方法。

### 2. Trainer 类定义在函数里面（高）

`INT8QADTrainer` 写在 `run_detect_qad()` / `run_classify_qad()` 函数体内，参数通过闭包和类属性（`qad_args = args` 等）传进去，import 也全部放在函数里。

- 没法单独做单元测试，也没法复用或继承；
- 类属性是可变的全局状态，同一进程跑两次会互相污染；
- `run_detect_qad` 一个函数将近 300 行，混合了校准、auto 搜索、对齐评估、logit 仿射折叠、保存等多种职责。

### 3. 多卡调度靠环境变量和重新调用自身（中高）

`dispatch_qad_main` / `launch_qad_distributed`（`core/qad/common.py`）会用 `sys.argv` 重新拼命令、启动自身子进程，状态靠 `QAD_SEARCH_ONLY`、`QAD_AUTO_CONFIG`、`QAD_RESERVED_RUN` 三个环境变量传递。

- 追加的 `--device` / `--batch` / `--name` 依赖 argparse "后出现的覆盖前面的"这一行为，比较脆弱；
- auto 搜索在单卡上跑，用的是每卡 batch，和后面的多卡训练配置不一致；
- 流程分散在几个隐式的进程状态里，难以调试和复现。

---

## 二、Checkpoint 与导出的约定不统一

### 4. 自定义 QAD checkpoint 没有版本号，字段也不对称（高）

- 分类会写 `model_task: "classify"`，检测不写；
- 导出时只靠 `{"modelopt_state", "model_state_dict"}` 这两个键是否存在来判断是不是量化权重（`core/export/onnx.py` 中 `inspect_checkpoint`）；
- 没有 schema 版本，也不记录 imgsz、ModelOpt / Ultralytics 版本、logit 仿射是否已折叠等元数据（检测的这项信息另外写在 `*_alignment.json` 里）。

### 5. 任务类型靠目录名推断（中）

`infer_task_from_weights` 根据 `runs/detect/...` 这样的路径层级或旁边的 `args.yaml` 判断任务。权重文件一旦被移动或改名就会判断错。checkpoint 里有足够的信息，应该从 checkpoint 自身读取。

### 6. 加载 checkpoint 都用 `torch.load(weights_only=False)`（中）

有反序列化执行任意代码的风险（CLI 里虽然写了 "Trusted"，但没有任何限制）。而且导出时为了判断类型就要把整个 payload 加载一遍。

### 7. 导出层有很多硬编码，"可扩展"名不副实（中）

- 写死了 `strides == [8, 16, 32]`；NMS 部分写死了 `max_det=32`、`conf=0.25`、`iou=0.7`、`opset=17`；batch 固定为 1，不支持动态 shape（`core/export/detect.py`）。
- README 说"只要注册就能扩展 TFLite / OBB"，但 `export_model` 实际上是一串 `if task == ... / if backend != "onnx"`，并没有注册表。

---

## 三、配置与参数管理

### 8. 默认值分散在好几处，优先级不明确（中高）

默认值分别出现在 `core/utils/default.py`、argparse、`QAD_MODE_DEFAULTS` 的二次回填（`None` 表示"由模式决定"）、`scripts/config/*.json`，以及 `build_qad_trainer_cfg` 里写死的项（`amp=False`、`AdamW`、`cos_lr=True` 等）。最终生效的值很难推断，而且**最终配置没有完整落盘**（Ultralytics 的 `args.yaml` 记不下 QAD 专有参数）。

### 9. 一个扁平 CLI 承载所有任务的参数（中）

`qad.py` 把检测和分类的参数全放在一起，靠参数组区分，大部分参数只对某一个任务有效（如 `--kd-dfl`、`--align-*`、`--keep-strong-aug`），跨任务的合法性校验也不完整。

### 10. `_launch.sh` 在 bash 里嵌 Python，手工把 JSON 转成命令行参数（中）

- 里面对 `logit_calibration` 和 `BOOL_OPTIONAL` 做了特例处理。每新增一个布尔参数都要同时改两处，否则会悄悄生成错误的命令；
- Python 解释器默认指向 `$WORKSPACE/../.venv`，依赖外层目录结构；
- README 里的路径 `cv-qad-toolkit/...` 和仓库名 `qad-toolkit` 不一致。

---

## 四、工程质量

| 问题 | 说明 |
| --- | --- |
| 没有测试，也没有 CI | 深度依赖 Ultralytics 内部实现的代码，最需要回归测试 |
| `WORKSPACE = Path(__file__).parents[2]` | 输出目录绑在源码目录上，以包的形式安装后会失效；`tools/` 又反过来依赖 `core.utils`，形成双向耦合 |
| 没有打包配置 | 没有 `pyproject.toml`，入口只能在仓库根目录用相对 import 运行 |
| best 判定逻辑 | 检测蒸馏的 `validate` 里用 `fitness -= 2.0` 这种魔法数字做硬阈值惩罚，并直接改写 `best_fitness`，与 Ultralytics 自己的更新逻辑重叠，`save_qad_checkpoint` 里 `best_fitness == fitness` 的判断可能出错 |
| 校准 DataLoader 不一致 | 检测的校准 loader 没设 `num_workers`，也没有分布式 sampler，每个 rank 用同一个 seed 取到相同的数据；分类的校准 loader 却有 workers，两边实现不统一 |

---

## 五、改进路线（按优先级）

1. **锁定依赖**：补齐 `requirements.txt` / `pyproject.toml`（ultralytics、nvidia-modelopt、onnx 及版本），去掉 `ensure_env()` 对 `sys.path` 的注入。
2. **规范 checkpoint**：定义带版本号的 schema（task、imgsz、quant 配置、logit 仿射、各库版本），导出和任务推断都只读这个 schema。
3. **重构 Trainer**：把 `INT8QADTrainer` 移到模块顶层，参数显式注入；蒸馏 loss、对齐评估、logit 校准拆成独立模块。
4. **统一配置**：单一配置来源（dataclass / YAML，加上 CLI 覆盖），把最终生效的配置写到运行目录；废弃 `_launch.sh` 里的 JSON 转参数逻辑。
5. **导出注册表**：用 `(task, backend)` 注册表替代 if 分支，把 NMS 参数、opset、动态 shape 改成可配置。
6. **补测试**：一组最小的冒烟测试（小模型、几张图片跑通 train → qad → export），加上 CI。
