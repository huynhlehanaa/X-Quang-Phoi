"""Danh sách mô hình của hệ thống: EfficientNet-B0 (TensorFlow), DenseNet121 và MBRANet (PyTorch).

Thêm mô hình mới: viết lớp kế thừa BaseChestModel (TensorFlow, xem efficientnet_agcnn.py) hoặc
TorchChestModel (PyTorch, xem densenet_mgscse.py / mbranet.py) rồi đăng ký vào MODELS.
Frontend đọc GET /api/models nên không phải sửa giao diện (chỉ cần thêm nút nếu muốn thứ tự riêng).
"""
import threading

from .base import BaseChestModel
from .densenet_mgscse import DenseNet121MGSCSE
from .efficientnet_agcnn import EfficientNetAGCNN
from .mbranet import MBRANetModel

MODELS: dict[str, BaseChestModel] = {
    "densenet": DenseNet121MGSCSE(),
    "mbranet": MBRANetModel(),
    "efficientnet": EfficientNetAGCNN(),
}


def load_all_in_background() -> threading.Thread:
    """Nạp lần lượt từng mô hình trong một luồng nền (mô hình nào xong trước dùng được trước)."""
    def _run():
        # PyTorch nạp nhanh (vài giây) -> nạp trước; EfficientNet (TensorFlow) chậm hơn -> nạp sau cùng
        for key in sorted(MODELS, key=lambda k: k == "efficientnet"):
            MODELS[key].load_safely()

    t = threading.Thread(target=_run, name="model-loader", daemon=True)
    t.start()
    return t
