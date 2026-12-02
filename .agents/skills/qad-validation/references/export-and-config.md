# 导出与 HybridRT 配置

## 1. 导出 FP32 与 INT8 QDQ ONNX

使用包 CLI（`python3 -m qad_alchemy.cli.export` / `qad-export`）或示例入口 [examples/export.py](../../../../examples/export.py) 导出静态 `normal` 形式 ONNX（已解码、无 NMS，与 HybridRT `General*` 后处理匹配）：

```bash
# FP32 baseline
python3 examples/export.py --task <detect|obb|segment|pose|classify> \
  --weights <fp32.pt> --output <out>/model_fp32.onnx --imgsz <H>

# INT8 / FP8 QAD (ModelOpt QDQ)
python3 examples/export.py --task <detect|obb|segment|pose|classify> \
  --weights <qad.pt> --output <out>/model_qdq.onnx --imgsz <H>
```

导出后确认：
- FP32 与 QDQ 输入输出形状、名称一致；
- INT8 QDQ ONNX 包含标准 `QuantizeLinear` / `DequantizeLinear` 节点，FP8 QDQ ONNX 包含 `TRT_FP8QuantizeLinear` / `TRT_FP8DequantizeLinear` 节点，且均无 external data。

## 2. 准备验证 Manifest

编写 JSON manifest（如 `record/<batch>/manifest.json`），所有路径按参数显式传入，禁止硬编码业务数据集：

```json
{
  "models": {
    "demo_detect": {
      "task": "detect",
      "class_num": 20,
      "fp32_engine": "record/<batch>/engines/demo_detect_fp32.engine",
      "qdq_engine": "record/<batch>/engines/demo_detect_qdq.engine"
    },
    "demo_obb": {
      "task": "obb",
      "class_num": 15,
      "postprocess_conf": 0.01
    },
    "demo_segment": {
      "task": "segment",
      "class_num": 3,
      "mask_threshold": 0.5
    },
    "demo_pose": {
      "task": "pose",
      "class_num": 1,
      "keypoint_threshold": 0.5
    },
    "demo_classify": {
      "task": "classify",
      "classify_postprocess_type": "softmax"
    }
  }
}
```

可选覆盖字段：
- `preprocess`: 字典，覆盖模板默认预处理（如 `mean` / `std` / `resize_type` / `dst_image_format`）。
- `engine_config`: 字典，覆盖 TensorRT `engine.config`（如 `plugin_libraries`、`input_shapes`）。
- `nms_iou`（默认 `0.45`）、`postprocess_conf`（默认 `obb` 为 `0.01`，其余为 `0.001`）、`keypoint_num`（`GeneralYoloPose` 可自动推断，非必填）。

## 3. 生成 HybridRT 配置

```bash
python3 tools/hrt/generate_model_configs.py \
  --manifest record/<batch>/manifest.json \
  --output-dir record/<batch>/hrt_configs
```

### HybridRT 契约核对清单（对齐 `HybridRT/source/hrtc/hrtc.cpp`）

- 顶层键仅允许 `{"name", "version", "description", "algos"}`。
- `algos[*]` 键仅允许 `{"name", "config"}`，其中 `name` 须与 `hrt-validate --name` 一致（默认 `<model_id>_fp32` / `<model_id>_qdq`）。
- `config.engine` 必须是扁平对象，键仅允许 `{"engine_type", "config", "proto", "data"}`（不可包一层 `backends`），`engine_type` 固定 `"trt"`，`data` 指向 `.engine` 路径。
- 5 类任务默认映射（Ultralytics `normal` 导出）：

| 任务 | `postprocess.type` | 默认 `preprocess.resize_type` | 关键后处理参数 |
|---|---|---|---|
| `detect` | `GeneralDetect` | `letter_box` | `class_num`, `confidence_threshold`, `iou_threshold` |
| `obb` | `GeneralRotated` | `letter_box` | `class_num`, `confidence_threshold`, `iou_threshold` |
| `segment` | `GeneralYoloSegment` | `letter_box` | `class_num`, `mask_threshold` (0.5), `confidence_threshold`, `iou_threshold` |
| `pose` | `GeneralYoloPose` | `letter_box` | `class_num`, `keypoint_threshold` (0.5), `confidence_threshold`, `iou_threshold` |
| `classify` | `GeneralClassify` | `center_crop` | `classify_postprocess_type` (`softmax` 或 `none`) |
