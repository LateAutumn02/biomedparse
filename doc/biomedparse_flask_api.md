# BiomedParse 三维 NPZ 推理 HTTP API

## 运行策略

服务启动时不加载 BiomedParse 模型，不占用大块 GPU 显存。第一次收到 `/infer` 请求时才检测 GPU 空闲显存，并把模型加载到空闲显存最多的 GPU。

默认情况下，模型第一次加载后会常驻内存，后续请求复用模型，速度更快。需要每次推理后释放显存时，用 `UNLOAD_AFTER_REQUEST=1` 启动。

## 启动

```bash
PORT=7860 BiomedParse_runtime/tools/run_biomedparse_flask_server.sh
```

常用环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `7860` | 监听端口 |
| `DEVICE` | `auto` | `auto` 自动选空闲 GPU，也可指定 `cuda:0`、`cuda:1`、`cpu` |
| `MIN_FREE_MIB` | `0` | 自动选 GPU 时要求的最小空闲显存 |
| `SLICE_BATCH_SIZE` | `1` | 三维推理 slice batch |
| `AMP` | `bf16` | `bf16`、`fp16`、`none` |
| `UNLOAD_AFTER_REQUEST` | `0` | 设为 `1` 后每次推理结束卸载模型 |

示例：

```bash
MIN_FREE_MIB=12000 PORT=7860 BiomedParse_runtime/tools/run_biomedparse_flask_server.sh
```

## 状态接口

### 健康检查

```bash
curl http://服务器IP:7860/health
```

返回包含：

```json
{
  "status": "ok",
  "model_loaded": false,
  "model_device": null,
  "device_policy": "auto",
  "gpu_status": {
    "cuda_available": true,
    "gpus": [
      {"index": 0, "device": "cuda:0", "free_mib": 12000, "used_mib": 20000}
    ]
  }
}
```

### 模型状态

```bash
curl http://服务器IP:7860/model/status
```

### 卸载模型释放显存

```bash
curl -X POST http://服务器IP:7860/model/unload
```

## 推理接口

接口：

```text
POST /infer
```

只支持三维 `.npz`，文件必须包含 `imgs` 字段。输出 `.npz` 中 `segs` 是三维标签图，背景为 `0`，目标标签对应 `class_ids`。

### 服务器本地路径推理

```bash
curl -X POST http://服务器IP:7860/infer \
  -H 'Content-Type: application/json' \
  -d '{
    "npz_path": "dataset/3D_val_npz/CT_TotalSeg_cardiac_s1063.npz",
    "text": "heart",
    "class_ids": [1],
    "threshold": 0.5,
    "slice_batch_size": 1,
    "prompt_chunk_size": 0
  }'
```

### 上传文件推理

```bash
curl -X POST http://服务器IP:7860/infer \
  -F file=@case.npz \
  -F text='liver'
```

### 多目标推理

```bash
curl -X POST http://服务器IP:7860/infer \
  -F file=@case.npz \
  -F 'text_prompts=["liver","kidney"]' \
  -F 'class_ids=[1,2]' \
  -F prompt_chunk_size=1
```

`prompt_chunk_size=1` 会逐个文本提示推理，显存更低，但速度更慢。

## 成功返回

```json
{
  "request_id": "b1b0d9...",
  "input_path": "/path/to/case.npz",
  "output_path": "BiomedParse_runtime/api_outputs/preds/b1b0d9....npz",
  "download_url": "/result/b1b0d9...",
  "shape": [128, 512, 512],
  "class_ids": [1],
  "prompts": ["liver"],
  "label_voxels": {"1": 123456},
  "model_device": "cuda:1",
  "elapsed_sec": 31.2
}
```

下载结果：

```bash
curl -L -o result.npz http://服务器IP:7860/result/b1b0d9...
```

## 错误返回

所有错误都会返回结构化 JSON，调用方不需要猜原因。

示例：

```json
{
  "ok": false,
  "error": "ApiError",
  "detail": "No GPU has enough free memory. Best GPU is cuda:1 with 9000 MiB free.",
  "suggestion": "Retry later, lower prompt_chunk_size/slice_batch_size, or start service with --min-free-mib <= 9000.",
  "model_loaded": false,
  "model_device": null,
  "gpu_status": {
    "cuda_available": true,
    "gpus": [
      {"index": 0, "device": "cuda:0", "free_mib": 1000, "used_mib": 31000},
      {"index": 1, "device": "cuda:1", "free_mib": 9000, "used_mib": 23000}
    ]
  },
  "request": {
    "has_npz_path": true,
    "has_text": true,
    "threshold": 0.5,
    "slice_batch_size": 1,
    "prompt_chunk_size": 1
  }
}
```

常见错误：

| 错误 | 含义 | 处理 |
|---|---|---|
| `NPZ file not found` | 路径不存在 | 用绝对路径或 workspace 相对路径 |
| `Input npz must contain key 'imgs'` | 输入格式不对 | 换成三维 CVPR-style npz |
| `Only 3D npz is supported` | 不是三维影像 | 当前接口暂不支持二维 |
| `No GPU has enough free memory` | 自动选卡时显存不足 | 等 GPU 空闲，或降低 `MIN_FREE_MIB` |
| `CUDA out of memory during inference` | 推理中 OOM | 设置 `prompt_chunk_size=1`、`slice_batch_size=1`，减少 prompt 数 |
