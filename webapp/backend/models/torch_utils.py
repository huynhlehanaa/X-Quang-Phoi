"""Tiện ích chung cho các mô hình PyTorch (DenseNet121, MBRANet).

Checkpoint tải từ Kaggle có thể ở 2 dạng:
  * file .pth / .pt bình thường (zip do torch.save tạo), hoặc
  * THƯ MỤC đã giải nén của file đó (data.pkl, data/0, data/1, ..., byteorder, version, .data/...).
torch.load không đọc thẳng thư mục -> đóng gói lại thành zip (ZIP_STORED) trong bộ nhớ rồi mới nạp.
"""
from __future__ import annotations

import base64
import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .base import InvalidImage

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_checkpoint(candidates) -> Path:
    """Trả về ứng viên đầu tiên tồn tại (file hoặc thư mục có data.pkl); không có -> ứng viên đầu tiên."""
    candidates = [Path(c) for c in candidates]
    for c in candidates:
        if c.is_file() or (c.is_dir() and (c / "data.pkl").is_file()):
            return c
    return candidates[0]


def resolve_checkpoint(path: Path) -> Path | None:
    """File .pth/.pt; thư mục torch.save đã giải nén (có data.pkl); hoặc thư mục chứa ĐÚNG MỘT file .pth/.pt
    (cách Kaggle Model tải về, vd. best_model_densenet121/best_model.pth) -> đường dẫn nạp được, không có -> None."""
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        if (path / "data.pkl").is_file():
            return path
        files = sorted([*path.glob("*.pth"), *path.glob("*.pt")])
        if len(files) == 1:
            return files[0]
    return None


def checkpoint_exists(path: Path) -> bool:
    return resolve_checkpoint(path) is not None


def _zip_directory(folder: Path) -> io.BytesIO:
    prefix = folder.name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for root, _dirs, files in os.walk(folder):
            for name in sorted(files):
                full = Path(root) / name
                rel = full.relative_to(folder).as_posix()
                zf.write(full, f"{prefix}/{rel}")
    buf.seek(0)
    return buf


def load_checkpoint(path: Path):
    import torch

    path = Path(path)
    src = _zip_directory(path) if path.is_dir() else str(path)
    # weights_only=False: checkpoint của notebook chứa history, training_config, ... (file do chính dự án tạo ra)
    return torch.load(src, map_location="cpu", weights_only=False)


def decode_to_rgb(image_bytes: bytes) -> np.ndarray:
    """Bytes ảnh -> ảnh RGB uint8 (H, W, 3), giống PIL Image.open(...).convert('RGB') trong notebook."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InvalidImage("Không đọc được tệp ảnh (chỉ hỗ trợ PNG, JPG, JPEG).")
    if img.dtype != np.uint8:                                   # ảnh 16 bit -> 8 bit theo min-max
        img = img.astype("float32")
        img = (255.0 * (img - img.min()) / max(float(img.max() - img.min()), 1e-6)).round().astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if min(img.shape[:2]) < 32:
        raise InvalidImage("Ảnh quá nhỏ để phân tích.")
    return img


def to_tensor(rgb224: np.ndarray):
    """RGB uint8 224x224 -> tensor (1, 3, 224, 224) đã chuẩn hoá ImageNet (ToTensor + Normalize)."""
    import torch

    x = (rgb224.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


def heat_png_data_url(heat: np.ndarray) -> str:
    """Heat map [0, 1] -> PNG RGBA (bảng màu JET, độ trong suốt theo heat) dạng data URL (cùng kiểu EfficientNet)."""
    h = np.clip(heat / max(float(heat.max()), 1e-6), 0.0, 1.0)
    color = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip((h - 0.15) / 0.85, 0.0, 1.0) * 215.0
    rgba = np.dstack([color, alpha.astype(np.uint8)])
    ok, png = cv2.imencode(".png", rgba)
    assert ok
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")


def place_on_frame(cam224: np.ndarray, frame: tuple[int, int, int, int], out_size: int = 224) -> np.ndarray:
    """Heat map tính trên vùng ảnh đã cắt giữa (CenterCrop) -> đặt lại vào khung vuông out_size phủ toàn ảnh gốc.

    frame = (x0, y0, w, h) của vùng cắt tính theo phân số ảnh gốc [0, 1]. Phần ảnh ngoài vùng cắt có heat = 0.
    Frontend vẽ heat map co giãn lên toàn ảnh hiển thị, nên phải trả về heat theo toạ độ ảnh gốc.
    """
    x0, y0, w, h = frame
    out = np.zeros((out_size, out_size), np.float32)
    X0, Y0 = int(round(x0 * out_size)), int(round(y0 * out_size))
    W, H = max(1, int(round(w * out_size))), max(1, int(round(h * out_size)))
    W, H = min(W, out_size - X0), min(H, out_size - Y0)
    out[Y0:Y0 + H, X0:X0 + W] = cv2.resize(cam224.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return out


def configure_torch_threads():
    import torch

    n = int(os.environ.get("TORCH_NUM_THREADS", "0") or 0)
    if n > 0:
        torch.set_num_threads(n)
