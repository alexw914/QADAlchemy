# VOC0712 与 Food-101 FP32 训练记录

| 参数 | VOC0712 目标检测 | Food-101 图像分类 |
| --- | --- | --- |
| 模型 | YOLOv8s（`config/models/yolov8s.yaml`） | ResNet18（`config/models/resnet18-cls.yaml`） |
| 数据入口 | `dataset/voc0712/data.yaml` | `dataset/food-101` |
| 配置 / 实际完成 epoch | 100 / 100 | 100 / 100 |
| 总 batch / 每卡 batch | 64 / 32 | 256 / 128 |
| 输入尺寸 `imgsz` | 1280 | 448 |
| GPU | `0,1` | `0,1` |
| `workers` | 8 | 8 |
| `seed` | 42 | 42 |
| AMP | 关闭 | 关闭 |
| `optimizer` | `auto` | `auto` |
| `patience` | 100 | 100 |
| 累计训练耗时 | 12635.2 秒（约 3 小时 30 分 35 秒） | 7671.38 秒（约 2 小时 7 分 51 秒） |

耗时取各自 `results.csv` 中第 100 个 epoch 的累计 `time`，单位为秒。其余配置以各自的 `args.yaml` 为准。

| 任务 | 历史运行目录（相对 `workspace/`） |
| --- | --- |
| VOC0712 | `runs/VOC0712-yolov8s/` |
| Food-101 | `runs/food-101-resnet18-cls/` |

两个目录均保存了 `args.yaml`、`results.csv`、`weights/best.pt`、`weights/last.pt` 和 `weights/best.fp32.onnx`。

## 测试集指标

### PyTorch FP32

使用 `workspace/evaluate_test.py` 加载各训练目录的 `weights/best.pt`，以 Ultralytics 在 `test` 分割上直接评估。评估使用单张 RTX 4090，batch 4。

| 测试集 | 输入尺寸 | 指标 | 结果文件 |
| --- | --- | --- | --- |
| VOC0712（4,952 张） | 1280×1280 | mAP50 72.66%，mAP50–95 46.76%，Precision 72.40%，Recall 65.91% | [metrics.json](../runs/VOC0712-yolov8s/test/metrics.json) |
| Food-101 官方 test（25,250 张） | 448×448 | Top-1 85.22%，Top-5 96.88% | [metrics.json](../runs/food-101-resnet18-cls/test/metrics.json) |

从仓库根目录复跑：

```bash
.venv/bin/python workspace/evaluate_test.py --device 1 --batch 4
```

### TensorRT / HybridRT FP32

下表采用现有对比报告中的原始 FP32 基线。两项评估均在 RTX 4090 上使用 TensorRT 8.6 / HybridRT，推理 batch 为 1。

| 测试集 | 测试图像 | 类别数 | 输入尺寸 | FP32 指标 |
| --- | ---: | ---: | --- | --- |
| VOC0712 | 4,952 | 20 | 1280×1280 | Precision 69.332%，Recall 77.036%，F1 72.981%，mAP50 73.548%，mAP50–95 45.886% |
| Food-101 官方 test | 25,250 | 101 | 448×448 | Top-1 准确率 83.30%（21,032 / 25,250） |

VOC0712 的 Precision、Recall 和 F1 采用置信度 ≥ 0.25、匹配 IoU ≥ 0.50。推理置信度下限为 0.001，NMS IoU 为 0.45。Food-101 的历史测试报告只记录了 Top-1。

来源：[VOC0712 FP32 基线报告](voc0712-yolov8s-fp32-vs-qat-vs-distill-report.md) · [Food-101 FP32 基线报告](food-101-resnet18-qat-report.md)

## 使用当前入口复跑

从仓库根目录运行。新实验分别输出到 `workspace/runs/detect/` 和 `workspace/runs/classify/`。

```bash
.venv/bin/python workspace/train.py --task detect \
  --data workspace/dataset/voc0712/data.yaml \
  --model workspace/config/models/yolov8s.yaml \
  --epochs 100 --batch 64 --imgsz 1280 --device 0,1 --workers 8 --seed 42

.venv/bin/python workspace/train.py --task classify \
  --data workspace/dataset/food-101 \
  --model workspace/config/models/resnet18-cls.yaml \
  --epochs 100 --batch 256 --imgsz 448 --device 0,1 --workers 8 --seed 42
```
