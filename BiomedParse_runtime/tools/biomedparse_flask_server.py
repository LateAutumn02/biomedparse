"""Flask HTTP API for BiomedParse 3D NPZ text-prompt inference."""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_file
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from werkzeug.utils import secure_filename


WORKSPACE = Path(__file__).resolve().parents[2]
BIO_ROOT = WORKSPACE / "BiomedParse"
sys.path.insert(0, str(BIO_ROOT))

from inference import merge_multiclass_masks, postprocess  # noqa: E402
from utils import process_input, process_output  # noqa: E402


DEFAULT_CHECKPOINT = WORKSPACE / "BiomedParse_runtime/biomedparse_v2.ckpt"
DEFAULT_OUTPUT_DIR = WORKSPACE / "BiomedParse_runtime/api_outputs"


def parse_prompts(payload) -> tuple[list[str], list[int]]:
    prompts = payload.get("text_prompts", None)
    if prompts is None:
        prompts = payload.get("texts", None)
    if prompts is None:
        prompts = payload.get("text", None)
    if prompts is None:
        raise ValueError("Missing text/texts/text_prompts.")

    if isinstance(prompts, str) and prompts.strip().startswith("["):
        prompts = json.loads(prompts)

    if isinstance(prompts, str):
        parts = [p.strip() for p in prompts.split("[SEP]")]
    elif isinstance(prompts, list):
        parts = [str(p).strip() for p in prompts]
    else:
        raise ValueError("text_prompts must be a string or a list of strings.")
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("At least one non-empty text prompt is required.")

    ids = payload.get("class_ids", None)
    if ids is None:
        ids = list(range(1, len(parts) + 1))
    elif isinstance(ids, str):
        ids = json.loads(ids) if ids.strip().startswith("[") else [x.strip() for x in ids.split(",")]
    if not isinstance(ids, list) or len(ids) != len(parts):
        raise ValueError("class_ids must be a list with the same length as text prompts.")
    return parts, [int(x) for x in ids]


def parse_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def load_model(checkpoint: Path, config_name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(BIO_ROOT / "configs/model"), job_name="biomedparse_api", version_base=None):
        cfg = compose(config_name=config_name)
    model = hydra.utils.instantiate(cfg, _convert_="object")
    model.load_pretrained(str(checkpoint))
    return model.eval()


class BiomedParseService:
    def __init__(
        self,
        checkpoint: Path,
        config_name: str,
        output_dir: Path,
        device: str,
        slice_batch_size: int,
        threshold: float,
        do_nms: bool,
        nms_iou_threshold: float,
        amp: str,
    ):
        self.output_dir = output_dir
        self.upload_dir = output_dir / "uploads"
        self.pred_dir = output_dir / "preds"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.pred_dir.mkdir(parents=True, exist_ok=True)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.slice_batch_size = slice_batch_size
        self.threshold = threshold
        self.do_nms = do_nms
        self.nms_iou_threshold = nms_iou_threshold
        self.amp = amp
        self.lock = threading.Lock()

        if not checkpoint.is_file():
            raise FileNotFoundError(str(checkpoint))
        self.model = load_model(checkpoint, config_name).to(self.device)

    def autocast_dtype(self):
        if self.amp == "bf16":
            return torch.bfloat16
        if self.amp == "fp16":
            return torch.float16
        return None

    def save_upload(self):
        uploaded = request.files.get("file")
        if uploaded is None:
            return None
        name = secure_filename(uploaded.filename or "input.npz")
        if not name.endswith(".npz"):
            raise ValueError("Uploaded file must end with .npz.")
        path = self.upload_dir / f"{uuid.uuid4().hex}_{name}"
        uploaded.save(path)
        return path

    def resolve_npz_path(self, payload):
        uploaded_path = self.save_upload()
        if uploaded_path is not None:
            return uploaded_path

        npz_path = payload.get("npz_path") or payload.get("image_path")
        if not npz_path:
            raise ValueError("Provide multipart file=@case.npz or JSON/form npz_path.")
        path = Path(npz_path).expanduser()
        if not path.is_absolute():
            path = WORKSPACE / path
        if not path.is_file():
            raise FileNotFoundError(str(path))
        if path.suffix != ".npz":
            raise ValueError("npz_path must point to a .npz file.")
        return path

    def infer(self, npz_path: Path, prompts: list[str], ids: list[int], options: dict):
        threshold = float(options.get("threshold", self.threshold))
        do_nms = parse_bool(options.get("do_nms"), self.do_nms)
        nms_iou_threshold = float(options.get("nms_iou_threshold", self.nms_iou_threshold))
        slice_batch_size = int(options.get("slice_batch_size", self.slice_batch_size))
        prompt_chunk_size = int(options.get("prompt_chunk_size", 0) or 0)

        data = np.load(npz_path, allow_pickle=True)
        if "imgs" not in data:
            raise ValueError("Input npz must contain key 'imgs'.")
        imgs_np = data["imgs"]
        if imgs_np.ndim != 3:
            raise ValueError(f"Only 3D npz is supported; expected imgs.ndim=3, got {imgs_np.ndim}.")

        started = time.time()
        with self.lock:
            pred = self._infer_locked(
                imgs_np=imgs_np,
                prompts=prompts,
                ids=ids,
                threshold=threshold,
                do_nms=do_nms,
                nms_iou_threshold=nms_iou_threshold,
                slice_batch_size=slice_batch_size,
                prompt_chunk_size=prompt_chunk_size,
            )

        request_id = uuid.uuid4().hex
        out_path = self.pred_dir / f"{request_id}.npz"
        np.savez_compressed(
            out_path,
            segs=pred.astype(np.int16, copy=False),
            text_prompts=np.array({str(i): p for i, p in zip(ids, prompts)}, dtype=object),
            class_ids=np.array(ids, dtype=np.int16),
        )

        result = {
            "request_id": request_id,
            "input_path": str(npz_path),
            "output_path": str(out_path),
            "download_url": f"/result/{request_id}",
            "shape": list(pred.shape),
            "class_ids": ids,
            "prompts": prompts,
            "elapsed_sec": round(time.time() - started, 3),
        }
        unique, counts = np.unique(pred, return_counts=True)
        result["label_voxels"] = {str(int(k)): int(v) for k, v in zip(unique, counts) if int(k) != 0}
        return result

    def _infer_locked(
        self,
        imgs_np: np.ndarray,
        prompts: list[str],
        ids: list[int],
        threshold: float,
        do_nms: bool,
        nms_iou_threshold: float,
        slice_batch_size: int,
        prompt_chunk_size: int,
    ):
        imgs, pad_width, padded_size, valid_axis = process_input(imgs_np, 512)
        imgs = imgs.to(self.device).int()
        autocast_dtype = self.autocast_dtype()

        with torch.inference_mode():
            if prompt_chunk_size > 0 and len(prompts) > prompt_chunk_size:
                pred_512 = self._infer_chunked(
                    imgs=imgs,
                    prompts=prompts,
                    ids=ids,
                    threshold=threshold,
                    slice_batch_size=slice_batch_size,
                    prompt_chunk_size=prompt_chunk_size,
                    autocast_dtype=autocast_dtype,
                )
            else:
                text = "[SEP]".join(prompts)
                input_tensor = {"image": imgs.unsqueeze(0), "text": [text]}
                if autocast_dtype is None:
                    output = self.model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)
                else:
                    with torch.autocast(device_type=self.device.type, dtype=autocast_dtype):
                        output = self.model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)

                mask_preds = output["predictions"]["pred_gmasks"]
                mask_preds = F.interpolate(
                    mask_preds.float(),
                    size=(512, 512),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                mask_preds = postprocess(
                    mask_preds,
                    output["predictions"]["object_existence"],
                    threshold=threshold,
                    do_nms=do_nms,
                    nms_iou_threshold=nms_iou_threshold,
                )
                pred_512 = merge_multiclass_masks(mask_preds, ids)

        pred = process_output(pred_512, pad_width, padded_size, valid_axis)
        del imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return pred

    def _infer_chunked(self, imgs, prompts, ids, threshold, slice_batch_size, prompt_chunk_size, autocast_dtype):
        n_slices = int(imgs.shape[0])
        best_prob = torch.full((n_slices, 512, 512), 0.5, dtype=torch.float32)
        pred_labels = torch.zeros((n_slices, 512, 512), dtype=torch.int16)

        for start in range(0, len(prompts), prompt_chunk_size):
            chunk_prompts = prompts[start : start + prompt_chunk_size]
            chunk_ids = ids[start : start + prompt_chunk_size]
            input_tensor = {"image": imgs.unsqueeze(0), "text": ["[SEP]".join(chunk_prompts)]}
            if autocast_dtype is None:
                output = self.model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)
            else:
                with torch.autocast(device_type=self.device.type, dtype=autocast_dtype):
                    output = self.model(input_tensor, mode="eval", slice_batch_size=slice_batch_size)

            mask_preds = output["predictions"]["pred_gmasks"]
            mask_preds = F.interpolate(
                mask_preds.float(),
                size=(512, 512),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            probs = postprocess(
                mask_preds,
                output["predictions"]["object_existence"],
                threshold=threshold,
                do_nms=False,
            ).detach().float().cpu()

            for local_idx, label_id in enumerate(chunk_ids):
                prob = probs[local_idx]
                update = prob > best_prob
                pred_labels[update] = int(label_id)
                best_prob[update] = prob[update]

            del input_tensor, output, mask_preds, probs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return pred_labels


def create_app(service: BiomedParseService):
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "device": str(service.device),
                "cuda_available": torch.cuda.is_available(),
            }
        )

    @app.post("/infer")
    def infer():
        try:
            if request.is_json:
                payload = request.get_json(force=True) or {}
            else:
                payload = dict(request.form)
                if "payload" in payload:
                    payload.update(json.loads(payload["payload"]))

            npz_path = service.resolve_npz_path(payload)
            prompts, ids = parse_prompts(payload)
            result = service.infer(npz_path=npz_path, prompts=prompts, ids=ids, options=payload)

            if str(payload.get("return_base64", "")).lower() in {"1", "true", "yes"}:
                with open(result["output_path"], "rb") as f:
                    result["npz_base64"] = base64.b64encode(f.read()).decode("ascii")
            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": type(exc).__name__, "detail": str(exc)}), 400

    @app.get("/result/<request_id>")
    def result(request_id):
        if not request_id.replace("_", "").replace("-", "").isalnum():
            return jsonify({"error": "invalid request_id"}), 400
        path = service.pred_dir / f"{request_id}.npz"
        if not path.is_file():
            return jsonify({"error": "not found"}), 404
        return send_file(path, as_attachment=True, download_name=f"{request_id}.npz")

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--slice-batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--disable-nms", action="store_true")
    parser.add_argument("--nms-iou-threshold", type=float, default=0.5)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    args = parser.parse_args()

    service = BiomedParseService(
        checkpoint=Path(args.checkpoint),
        config_name=args.config_name,
        output_dir=Path(args.output_dir),
        device=args.device,
        slice_batch_size=args.slice_batch_size,
        threshold=args.threshold,
        do_nms=not args.disable_nms,
        nms_iou_threshold=args.nms_iou_threshold,
        amp=args.amp,
    )
    app = create_app(service)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
