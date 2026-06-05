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


class ApiError(Exception):
    def __init__(self, message: str, status_code: int = 400, suggestion: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.suggestion = suggestion


def parse_prompts(payload) -> tuple[list[str], list[int]]:
    prompts = payload.get("text_prompts", None)
    if prompts is None:
        prompts = payload.get("texts", None)
    if prompts is None:
        prompts = payload.get("text", None)
    if prompts is None:
        raise ApiError(
            "Missing text/texts/text_prompts.",
            suggestion="Provide text='liver', text='liver[SEP]kidney', or text_prompts=['liver','kidney'].",
        )

    if isinstance(prompts, str) and prompts.strip().startswith("["):
        prompts = json.loads(prompts)

    if isinstance(prompts, str):
        parts = [p.strip() for p in prompts.split("[SEP]")]
    elif isinstance(prompts, list):
        parts = [str(p).strip() for p in prompts]
    else:
        raise ApiError("text_prompts must be a string or a list of strings.")
    parts = [p for p in parts if p]
    if not parts:
        raise ApiError("At least one non-empty text prompt is required.")

    ids = payload.get("class_ids", None)
    if ids is None:
        ids = list(range(1, len(parts) + 1))
    elif isinstance(ids, str):
        ids = json.loads(ids) if ids.strip().startswith("[") else [x.strip() for x in ids.split(",")]
    if not isinstance(ids, list) or len(ids) != len(parts):
        raise ApiError("class_ids must be a list with the same length as text prompts.")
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
    raise ApiError(f"Invalid boolean value: {value}", suggestion="Use true/false, 1/0, yes/no, or omit the field.")


def gpu_status():
    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpus": []}
    gpus = []
    for idx in range(torch.cuda.device_count()):
        try:
            free, total = torch.cuda.mem_get_info(idx)
            free_mib = int(free // 1024**2)
            total_mib = int(total // 1024**2)
            used_mib = total_mib - free_mib
        except Exception as exc:
            free_mib = total_mib = used_mib = None
            detail = str(exc)
        else:
            detail = ""
        gpus.append(
            {
                "index": idx,
                "device": f"cuda:{idx}",
                "name": torch.cuda.get_device_name(idx),
                "free_mib": free_mib,
                "used_mib": used_mib,
                "total_mib": total_mib,
                "detail": detail,
            }
        )
    return {"cuda_available": True, "gpus": gpus}


def select_device(device_policy: str, min_free_mib: int) -> torch.device:
    if device_policy == "cpu":
        return torch.device("cpu")
    if device_policy != "auto":
        return torch.device(device_policy)
    if not torch.cuda.is_available():
        return torch.device("cpu")

    status = gpu_status()["gpus"]
    valid = [gpu for gpu in status if gpu["free_mib"] is not None]
    if not valid:
        raise ApiError("CUDA is available but GPU memory status could not be read.", status_code=503)
    selected = max(valid, key=lambda gpu: gpu["free_mib"])
    if min_free_mib > 0 and selected["free_mib"] < min_free_mib:
        raise ApiError(
            f"No GPU has enough free memory. Best GPU is cuda:{selected['index']} with {selected['free_mib']} MiB free.",
            status_code=503,
            suggestion=f"Retry later, lower prompt_chunk_size/slice_batch_size, or start service with --min-free-mib <= {selected['free_mib']}.",
        )
    return torch.device(f"cuda:{selected['index']}")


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
        device_policy: str,
        slice_batch_size: int,
        threshold: float,
        do_nms: bool,
        nms_iou_threshold: float,
        amp: str,
        min_free_mib: int,
        unload_after_request: bool,
    ):
        if not checkpoint.is_file():
            raise FileNotFoundError(str(checkpoint))
        self.checkpoint = checkpoint
        self.config_name = config_name
        self.output_dir = output_dir
        self.upload_dir = output_dir / "uploads"
        self.pred_dir = output_dir / "preds"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.pred_dir.mkdir(parents=True, exist_ok=True)

        self.device_policy = device_policy
        self.device: torch.device | None = None
        self.model = None
        self.slice_batch_size = slice_batch_size
        self.threshold = threshold
        self.do_nms = do_nms
        self.nms_iou_threshold = nms_iou_threshold
        self.amp = amp
        self.min_free_mib = min_free_mib
        self.unload_after_request = unload_after_request
        self.lock = threading.Lock()

    def autocast_dtype(self):
        if self.amp == "bf16":
            return torch.bfloat16
        if self.amp == "fp16":
            return torch.float16
        return None

    def status(self):
        return {
            "model_loaded": self.model is not None,
            "model_device": str(self.device) if self.device is not None else None,
            "device_policy": self.device_policy,
            "checkpoint": str(self.checkpoint),
            "min_free_mib": self.min_free_mib,
            "gpu_status": gpu_status(),
        }

    def ensure_model_loaded(self):
        if self.model is not None:
            return
        self.device = select_device(self.device_policy, self.min_free_mib)
        try:
            self.model = load_model(self.checkpoint, self.config_name).to(self.device)
        except torch.cuda.OutOfMemoryError as exc:
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise ApiError(
                f"CUDA out of memory while loading model on {self.device}: {str(exc)[:300]}",
                status_code=503,
                suggestion="Retry after freeing GPU memory, set DEVICE to a freer GPU, or use --device cpu for CPU-only debugging.",
            ) from exc
        except Exception:
            self.model = None
            self.device = None
            raise

    def unload_model(self):
        loaded_device = str(self.device) if self.device is not None else None
        self.model = None
        self.device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"model_loaded": False, "previous_device": loaded_device, "gpu_status": gpu_status()}

    def save_upload(self):
        uploaded = request.files.get("file")
        if uploaded is None:
            return None
        name = secure_filename(uploaded.filename or "input.npz")
        if not name.endswith(".npz"):
            raise ApiError("Uploaded file must end with .npz.")
        path = self.upload_dir / f"{uuid.uuid4().hex}_{name}"
        uploaded.save(path)
        return path

    def resolve_npz_path(self, payload):
        uploaded_path = self.save_upload()
        if uploaded_path is not None:
            return uploaded_path

        npz_path = payload.get("npz_path") or payload.get("image_path")
        if not npz_path:
            raise ApiError("Provide multipart file=@case.npz or JSON/form npz_path.")
        path = Path(npz_path).expanduser()
        if not path.is_absolute():
            path = WORKSPACE / path
        if not path.is_file():
            raise ApiError(f"NPZ file not found: {path}", status_code=404, suggestion="Use an absolute path or a path relative to the workspace root.")
        if path.suffix != ".npz":
            raise ApiError("npz_path must point to a .npz file.")
        return path

    def infer(self, npz_path: Path, prompts: list[str], ids: list[int], options: dict):
        threshold = float(options.get("threshold", self.threshold))
        do_nms = parse_bool(options.get("do_nms"), self.do_nms)
        nms_iou_threshold = float(options.get("nms_iou_threshold", self.nms_iou_threshold))
        slice_batch_size = int(options.get("slice_batch_size", self.slice_batch_size))
        prompt_chunk_size = int(options.get("prompt_chunk_size", 0) or 0)

        data = np.load(npz_path, allow_pickle=True)
        if "imgs" not in data:
            raise ApiError("Input npz must contain key 'imgs'.", suggestion="Current API supports CVPR-style 3D npz files with an imgs array.")
        imgs_np = data["imgs"]
        if imgs_np.ndim != 3:
            raise ApiError(f"Only 3D npz is supported; expected imgs.ndim=3, got {imgs_np.ndim}.")

        started = time.time()
        with self.lock:
            self.ensure_model_loaded()
            try:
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
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise ApiError(
                    f"CUDA out of memory during inference on {self.device}: {str(exc)[:300]}",
                    status_code=503,
                    suggestion="Retry with prompt_chunk_size=1, slice_batch_size=1, fewer prompts, or call /model/unload and retry when another GPU is freer.",
                ) from exc
            finally:
                if self.unload_after_request:
                    self.unload_model()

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
            "model_device": str(self.device) if self.device is not None else None,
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
        if self.device is None or self.model is None:
            raise ApiError("Model is not loaded.", status_code=500)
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
                **service.status(),
            }
        )

    @app.get("/model/status")
    def model_status():
        return jsonify(service.status())

    @app.post("/model/unload")
    def model_unload():
        with service.lock:
            return jsonify(service.unload_model())

    @app.post("/infer")
    def infer():
        payload = {}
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
        except ApiError as exc:
            return jsonify(error_payload(exc, payload, service)), exc.status_code
        except Exception as exc:
            return jsonify(error_payload(exc, payload, service)), 500

    @app.get("/result/<request_id>")
    def result(request_id):
        if not request_id.replace("_", "").replace("-", "").isalnum():
            return jsonify({"error": "invalid request_id"}), 400
        path = service.pred_dir / f"{request_id}.npz"
        if not path.is_file():
            return jsonify({"error": "not found"}), 404
        return send_file(path, as_attachment=True, download_name=f"{request_id}.npz")

    return app


def error_payload(exc: Exception, payload: dict, service: BiomedParseService):
    body = {
        "ok": False,
        "error": type(exc).__name__,
        "detail": str(exc),
        "model_loaded": service.model is not None,
        "model_device": str(service.device) if service.device is not None else None,
        "gpu_status": gpu_status(),
        "request": {
            "has_npz_path": bool(payload.get("npz_path") or payload.get("image_path")),
            "has_text": any(k in payload for k in ("text", "texts", "text_prompts")),
            "threshold": payload.get("threshold"),
            "slice_batch_size": payload.get("slice_batch_size"),
            "prompt_chunk_size": payload.get("prompt_chunk_size"),
        },
    }
    if isinstance(exc, ApiError) and exc.suggestion:
        body["suggestion"] = exc.suggestion
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--config-name", default="biomedparse_3D")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-free-mib", type=int, default=0)
    parser.add_argument("--unload-after-request", action="store_true")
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
        device_policy=args.device,
        slice_batch_size=args.slice_batch_size,
        threshold=args.threshold,
        do_nms=not args.disable_nms,
        nms_iou_threshold=args.nms_iou_threshold,
        amp=args.amp,
        min_free_mib=args.min_free_mib,
        unload_after_request=args.unload_after_request,
    )
    app = create_app(service)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
