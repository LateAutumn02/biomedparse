# BiomedParse 三维 NPZ 推理 HTTP API

## 启动

```bash
DEVICE=cuda:0 PORT=7860 BiomedParse_runtime/tools/run_biomedparse_flask_server.sh
```

服务默认监听 `0.0.0.0:7860`，只支持三维 `.npz` 影像，输入文件必须包含 `imgs` 字段。

## 健康检查

```bash
curl http://服务器IP:7860/health
```

## 本地路径推理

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

## 上传文件推理

```bash
curl -X POST http://服务器IP:7860/infer \
  -F file=@case.npz \
  -F text='liver'
```

多目标可以用数组：

```bash
curl -X POST http://服务器IP:7860/infer \
  -F file=@case.npz \
  -F 'text_prompts=["liver","kidney"]' \
  -F 'class_ids=[1,2]' \
  -F prompt_chunk_size=1
```

返回 JSON 中的 `output_path` 是服务器上的结果文件，`download_url` 可直接下载。结果 `.npz` 中 `segs` 是三维分割标签图，背景为 `0`，目标标签对应 `class_ids`。
