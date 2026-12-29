"""Cross-platform OCR backends for ocr-service.

Supports:
- ``mlx``: original Apple Silicon MLX backend (PP-OCRv6 via mlx4ocr)
- ``rapidocr-onnx``: RapidOCR PP-OCRv5 on ONNX Runtime (CPU, 0 VRAM)
- ``rapidocr-torch``: RapidOCR PP-OCRv5 on PyTorch (AMD ROCm / CUDA GPU)
"""

from __future__ import annotations

import gc
import logging
import os
import sys
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class OCRBackend(Protocol):
    def predict_pruned(self, image: np.ndarray, *, word_boxes: bool = False) -> dict[str, object]: ...
    def close(self) -> None: ...


def resolve_backend_name() -> str:
    default = "mlx" if sys.platform == "darwin" else "rapidocr-torch"
    return os.environ.get("OCR_BACKEND", default).strip().lower()


def _quad_to_xyxy(quad: object) -> list[float]:
    arr = np.asarray(quad, dtype=np.float64)
    xs = arr[:, 0]
    ys = arr[:, 1]
    return [
        round(float(xs.min()), 2),
        round(float(ys.min()), 2),
        round(float(xs.max()), 2),
        round(float(ys.max()), 2),
    ]


class MlxBackend:
    """Original macOS Apple Silicon backend backed by mlx4ocr."""

    def __init__(self, variant: str) -> None:
        from mlx4ocr import PP_OCRv6
        from mlx4ocr.output import to_paddlex_res

        self._to_paddlex_res = to_paddlex_res
        self._ocr = PP_OCRv6.from_hub(variant)

    def predict_pruned(self, image: np.ndarray, *, word_boxes: bool = False) -> dict[str, object]:
        result = self._ocr.predict(image, char_boxes=word_boxes).result
        return self._to_paddlex_res(result, word_boxes=word_boxes)

    def close(self) -> None:
        self._ocr.close()


class RapidOCRBackend:
    """RapidOCR PP-OCRv5 backend supporting both ONNX (CPU) and PyTorch (ROCm/CUDA GPU)."""

    def __init__(self, engine: str, variant: str) -> None:
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

        self._engine_name = engine
        use_torch = engine in ("torch", "rapidocr-torch", "gpu", "rocm")
        engine_type = EngineType.TORCH if use_torch else EngineType.ONNXRUNTIME

        v = variant.strip().lower()
        model_type = ModelType.MOBILE if v in ("tiny", "small", "mobile") else ModelType.SERVER

        params: dict[str, object] = {
            "Global.use_cls": False,
            "Det.engine_type": engine_type,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": model_type,
            "Rec.engine_type": engine_type,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": model_type,
        }

        if use_torch:
            import torch

            if torch.cuda.is_available():
                params["EngineConfig.torch.use_cuda"] = True
                params["EngineConfig.torch.gpu_id"] = int(os.environ.get("OCR_GPU_ID", "0"))
                logger.info("RapidOCR Torch backend initialized on GPU: %s (%s)",
                            torch.cuda.get_device_name(0), model_type.value)
            else:
                logger.warning("RapidOCR Torch requested GPU, but no CUDA/ROCm device available; using CPU")
                params["EngineConfig.torch.use_cuda"] = False
        else:
            threads = int(os.environ.get("OCR_CPU_THREADS", "8"))
            if threads > 0:
                params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
            logger.info("RapidOCR ONNX backend initialized on CPU (threads=%d, %s)",
                        threads, model_type.value)

        # 允许通过本地目录覆盖模型路径，避免离线启动时访问网络
        model_dir = os.environ.get("OCR_MODEL_DIR", "").strip()
        if model_dir:
            mdir = Path(model_dir)
            ext = "pth" if use_torch else "onnx"
            det_file = mdir / f"ch_PP-OCRv5_det_{model_type.value}.{ext}"
            rec_file = mdir / f"ch_PP-OCRv5_rec_{model_type.value}.{ext}"
            dict_file = mdir / "ppocrv5_dict.txt"
            if det_file.exists():
                params["Det.model_path"] = str(det_file)
            if rec_file.exists():
                params["Rec.model_path"] = str(rec_file)
            if use_torch and dict_file.exists():
                params["Rec.rec_keys_path"] = str(dict_file)

        self._ocr = RapidOCR(params=params)

    def predict_pruned(self, image: np.ndarray, *, word_boxes: bool = False) -> dict[str, object]:
        res = self._ocr(
            image,
            return_word_box=word_boxes,
            return_single_char_box=word_boxes,
        )
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)

        rec_polys: list[list[list[int]]] = []
        rec_boxes: list[list[float]] = []
        rec_texts: list[str] = []
        rec_scores: list[float] = []
        dt_scores: list[float] = []

        if boxes is not None and txts is not None and len(txts) > 0:
            for idx, (poly, text) in enumerate(zip(boxes, txts)):
                poly_int = [[round(float(pt[0])), round(float(pt[1]))] for pt in poly]
                rec_polys.append(poly_int)
                rec_boxes.append(_quad_to_xyxy(poly))
                rec_texts.append(str(text))
                score = round(float(scores[idx]), 6) if scores is not None and idx < len(scores) else 1.0
                rec_scores.append(score)
                dt_scores.append(score)

        pruned: dict[str, object] = {
            "input_path": None,
            "page_index": None,
            "dt_polys": rec_polys,
            "dt_scores": dt_scores,
            "rec_texts": rec_texts,
            "rec_scores": rec_scores,
            "rec_polys": rec_polys,
            "rec_boxes": rec_boxes,
            "text_rec_score_thresh": 0.0,
        }

        if word_boxes:
            word_results = getattr(res, "word_results", None) or ()
            text_word: list[list[str]] = []
            text_word_boxes: list[list[list[float]]] = []
            for idx in range(len(rec_texts)):
                line_words: list[str] = []
                line_boxes: list[list[float]] = []
                raw_line = word_results[idx] if idx < len(word_results) else ()
                if isinstance(raw_line, (list, tuple)):
                    for item in raw_line:
                        if not isinstance(item, (list, tuple)) or len(item) < 3:
                            continue
                        ch_text, _ch_score, ch_quad = item[0], item[1], item[2]
                        if ch_quad is None:
                            continue
                        line_words.append(str(ch_text))
                        line_boxes.append(_quad_to_xyxy(ch_quad))
                text_word.append(line_words)
                text_word_boxes.append(line_boxes)
            pruned["text_word"] = text_word
            pruned["text_word_boxes"] = text_word_boxes

        return pruned

    def close(self) -> None:
        self._ocr = None
        gc.collect()


def default_loader() -> OCRBackend:
    backend = resolve_backend_name()
    variant = os.environ.get("OCR_VARIANT", "medium")
    if backend == "mlx":
        return MlxBackend(variant)
    if backend in ("rapidocr-torch", "torch", "gpu", "rocm"):
        return RapidOCRBackend("torch", variant)
    if backend in ("rapidocr-onnx", "onnx", "cpu"):
        return RapidOCRBackend("onnx", variant)
    raise ValueError(f"Unsupported OCR_BACKEND: {backend!r}")


def after_unload_cleanup() -> None:
    backend = resolve_backend_name()
    if backend == "mlx":
        try:
            import mlx.core as mx

            mx.clear_cache()
        except ImportError:
            pass
    elif backend in ("rapidocr-torch", "torch", "gpu", "rocm"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
    gc.collect()
