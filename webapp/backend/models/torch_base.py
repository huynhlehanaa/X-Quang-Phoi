"""Lớp cơ sở cho các mô hình PyTorch (DenseNet121, MBRANet): nạp checkpoint, đổi thứ tự nhãn,
áp ngưỡng, Grad-CAM cho các bệnh nghi nhất và trả kết quả cùng định dạng với EfficientNetAGCNN._predict.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import LABELS, LABELS_VI, PROJECT_DIR, TOP_K_HEATMAPS, WEIGHTS_DIR
from .base import BaseChestModel, log
from .torch_utils import checkpoint_exists, configure_torch_threads, resolve_checkpoint, decode_to_rgb, heat_png_data_url, load_checkpoint


class TorchChestModel(BaseChestModel):
    weights_subdir: str = ""              # thư mục con trong backend/weights/
    checkpoint_name: str = ""             # tên thư mục / file checkpoint tải từ Kaggle (không đuôi)
    model_detail: str = ""
    model_labels: list[str] = LABELS      # thứ tự đầu ra của mô hình (có thể khác LABELS)
    default_thresholds: dict[str, float] = {}

    def __init__(self, weights_dir=None, project_dir=None):
        super().__init__()
        wd = Path(weights_dir or WEIGHTS_DIR) / self.weights_subdir
        pd = Path(project_dir or PROJECT_DIR)
        n = self.checkpoint_name
        # Ưu tiên backend/weights/<model>/..., sau đó tới thư mục gốc dự án (nơi đặt file tải từ Kaggle)
        self.candidates = [wd / n, wd / f"{n}.pth", wd / f"{n}.pt", pd / n, pd / f"{n}.pth", pd / f"{n}.pt"]
        self.thresholds = np.array([self.default_thresholds.get(l, 0.5) for l in LABELS], "float32")

    # ------------------------------------------------------------------
    def checkpoint_path(self) -> Path:
        for c in self.candidates:
            r = resolve_checkpoint(c)
            if r is not None:
                return r
        return self.candidates[0]

    def required_files(self):
        return [self.checkpoint_path()]

    def build_model(self, checkpoint: dict):
        raise NotImplementedError

    def preprocess(self, rgb: np.ndarray):
        """RGB uint8 (H, W, 3) -> tensor (1, 3, 224, 224) đúng như transform đánh giá của notebook."""
        raise NotImplementedError

    def gradcams(self, rgb: np.ndarray, x, class_indices: list[int]):
        """-> (logits (1, 14) của mô hình, [heat map 224x224 trong [0, 1] theo toạ độ ẢNH GỐC cho từng lớp])."""
        raise NotImplementedError

    def after_load(self, checkpoint: dict):
        pass

    # ------------------------------------------------------------------
    def load(self):
        import torch

        configure_torch_threads()
        path = self.checkpoint_path()
        log(f"[{self.key}] nạp checkpoint {path}")
        ck = load_checkpoint(path)
        if not isinstance(ck, dict) or "model_state_dict" not in ck:
            raise RuntimeError(f"{path} không phải checkpoint của notebook (thiếu model_state_dict)")
        model = self.build_model(ck)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)          # chỉ cần gradient theo feature map cho Grad-CAM
        self.model = model
        missing = [l for l in LABELS if l not in self.model_labels]
        if missing:
            raise RuntimeError(f"Mô hình thiếu nhãn {missing}")
        self.idx = np.array([self.model_labels.index(l) for l in LABELS])     # vị trí LABELS[i] trong đầu ra mô hình
        self.after_load(ck)
        del ck
        # khởi động (lần gọi đầu chậm)
        dummy = np.full((256, 256, 3), 128, np.uint8)
        with torch.no_grad():
            self.model(self.preprocess(dummy))

    # ------------------------------------------------------------------
    def _predict(self, image_bytes: bytes) -> dict:
        import torch

        t0 = time.perf_counter()
        rgb = decode_to_rgb(image_bytes)
        h0, w0 = rgb.shape[:2]
        x = self.preprocess(rgb)
        with torch.no_grad():
            logits = self.model(x)
        prob_model = torch.sigmoid(logits)[0].float().numpy()
        prob = prob_model[self.idx]                                           # theo thứ tự LABELS
        order = np.argsort(-prob)

        top = [int(k) for k in order[:TOP_K_HEATMAPS]]
        _, cams = self.gradcams(rgb, x, [int(self.idx[k]) for k in top])
        heatmaps = {LABELS[k]: heat_png_data_url(cam) for k, cam in zip(top, cams)}

        labels = [{
            "key": LABELS[k],
            "vi": LABELS_VI[LABELS[k]],
            "prob": round(float(prob[k]), 6),
            "threshold": round(float(self.thresholds[k]), 4),
            "positive": bool(prob[k] >= self.thresholds[k]),
        } for k in order]
        self.last_debug = {"prob": prob}
        return {
            "model": self.key,
            "model_name": self.display_name,
            "model_detail": self.model_detail,
            "auc_macro": self.auc_macro,
            "auc_split": self.auc_split,
            "threshold_note": self.threshold_note,
            "labels": labels,
            "positives": [l for l in labels if l["positive"]],
            "is_no_finding": not any(l["positive"] for l in labels),
            "heatmaps": heatmaps,
            "crops": [],
            "grid": None,
            "original_size": [int(w0), int(h0)],
            "timing_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def normalize01(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    lo, hi = float(cam.min()), float(cam.max())
    return (cam - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cam)
