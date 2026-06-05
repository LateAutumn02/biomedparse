# BiomedParse 粗分割服务

这个项目用于把 BiomedParse 接成三维医学影像粗分割服务。当前主要支持三维 `.npz` 影像输入，通过文本提示指定分割目标，并通过 HTTP API 返回粗分割结果。

项目定位：

- 输入：三维医学影像 `.npz`，目前要求包含 `imgs` 字段。
- 提示：文本分割目标，例如 `liver`、`kidney`、`lung lesion`。
- 输出：三维标签图 `.npz`，其中 `segs` 为分割结果。
- 用途：作为后续精分割、框提示、人工修正或其他模型后处理前的粗分割模块。

## 目录

| 路径 | 说明 |
|---|---|
| `biomedparse_flask_server.py` | Flask 后端入口 |
| `BiomedParse/` | BiomedParse 模型代码 |
| `BiomedParse_runtime/` | 权重、运行缓存、评估和 API 输出 |
| `dataset/` | 本地数据集 |
| `doc/biomedparse_flask_api.md` | HTTP API 接口文档 |
| `doc/` | 研究记录和问题分析文档 |

## 启动后端

默认启动方式：

```bash
PORT=7860 python biomedparse_flask_server.py
```

也可以使用封装脚本：

```bash
PORT=7860 BiomedParse_runtime/tools/run_biomedparse_flask_server.sh
```

服务启动时不会立刻加载模型。第一次调用 `/infer` 时，会检测 GPU 空闲显存，并把模型加载到空闲显存最多的 GPU。模型默认加载后常驻，后续请求复用。

常用参数：

```bash
MIN_FREE_MIB=12000 PORT=7860 python biomedparse_flask_server.py
```

如果希望每次推理后释放显存：

```bash
UNLOAD_AFTER_REQUEST=1 PORT=7860 BiomedParse_runtime/tools/run_biomedparse_flask_server.sh
```

## API

接口文档见：

[doc/biomedparse_flask_api.md](doc/biomedparse_flask_api.md)

常用接口：

| 接口 | 作用 |
|---|---|
| `GET /health` | 健康检查和 GPU 状态 |
| `GET /model/status` | 查看模型是否已加载、加载在哪张 GPU |
| `POST /model/unload` | 手动卸载模型释放显存 |
| `POST /infer` | 执行三维粗分割 |
| `GET /result/<request_id>` | 下载推理结果 |

## 示例

服务器本地路径推理：

```bash
curl -X POST http://服务器IP:7860/infer \
  -H 'Content-Type: application/json' \
  -d '{
    "npz_path": "dataset/3D_val_npz/CT_TotalSeg_cardiac_s1063.npz",
    "text": "heart",
    "class_ids": [1],
    "slice_batch_size": 1,
    "prompt_chunk_size": 1
  }'
```

上传文件推理：

```bash
curl -X POST http://服务器IP:7860/infer \
  -F file=@case.npz \
  -F text='liver'
```

返回结果中的 `output_path` 是服务器上的 `.npz` 文件路径，`download_url` 可用于下载。结果文件中 `segs` 是三维标签图。

## 说明

根目录 README 只保留项目目的和使用方式。实验进度、评估结果、研究方向和失败尝试统一写在 `doc/` 下，不写入根 README。
