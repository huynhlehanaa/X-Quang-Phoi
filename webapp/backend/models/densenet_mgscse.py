"""DenseNet121 + MGSCSE + LCD (notebook `DenseNet121.ipynb`, "Method 2").

Kiến trúc chép nguyên từ notebook (cell 16-18):
  timm densenet121 (num_classes=0, global_pool="")
    -> MGSCSE (Multi-scale Group Spatial Channel SE, nhóm 32 kênh, reduction 4) chèn ngay sau norm1
       của mọi DenseLayer trong denseblock3 (24) và denseblock4 (16) = 40 module
    -> AdaptiveAvgPool -> LabelCorrelationHead (LCD, projection_depth=1) -> 14 logit
Tiền xử lý đánh giá: Resize(256) cạnh ngắn -> CenterCrop(224) -> ToTensor -> Normalize ImageNet.
Ngưỡng: tối ưu MCC từng bệnh trên validation (best_thresholds.npy). Grad-CAM: denseblock4, ảnh full-frame 224x224.
Kết quả test NIH ChestX-ray14 (25 596 ảnh): AUC-ROC macro 0.7806 (val tốt nhất 0.8081, epoch 12).
"""
from __future__ import annotations

import numpy as np

from .base import log
from .torch_base import TorchChestModel, normalize01

# Thứ tự nhãn đầu ra của notebook DenseNet (KHÁC thứ tự alphabet của LABELS)
DENSENET_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
# best_thresholds.npy (output notebook, theo thứ tự DENSENET_LABELS)
DENSENET_THRESHOLDS = [0.65, 0.46, 0.72, 0.63, 0.61, 0.56, 0.19, 0.73, 0.41, 0.64, 0.55, 0.34, 0.48, 0.24]
IMG_SIZE = 224


def _build_classes():
    """Định nghĩa các lớp của notebook (import torch/timm muộn để server khởi động nhanh)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from timm import create_model

    try:
        from timm.layers import trunc_normal_
    except ImportError:                                   # timm cũ
        from timm.models.layers import trunc_normal_

    class MultiScaleGroupSpatialChannelSE(nn.Module):
        def __init__(self, channels, groups=1, reduction=4):
            super().__init__()
            assert groups > 0, "groups must be greater than 0"
            assert channels % groups == 0, f"Channels ({channels}) must be divisible by groups ({groups})"
            self.channels = channels
            self.groups = groups
            self.group_size = channels // groups
            hidden_channels = max(self.group_size // reduction, 1)
            self.hidden_channels = hidden_channels
            self.normalization = nn.InstanceNorm2d(channels)
            self.spatial_conv_3x3 = nn.Conv2d(2 * groups, groups, kernel_size=3, stride=1, padding=1, groups=groups, bias=True)
            self.spatial_conv_7x7 = nn.Conv2d(2 * groups, groups, kernel_size=7, stride=1, padding=3, groups=groups, bias=True)
            self.spatial_fusion = nn.Conv2d(2 * groups, groups, kernel_size=1, stride=1, padding=0, groups=groups, bias=True)
            self.spatial_sigmoid = nn.Sigmoid()
            self.channel_pool = nn.AdaptiveAvgPool2d(1)
            self.channel_fc1 = nn.Conv2d(channels, groups * hidden_channels, kernel_size=1, groups=groups, bias=True)
            self.channel_relu = nn.ReLU(inplace=True)
            self.channel_fc2 = nn.Conv2d(groups * hidden_channels, channels, kernel_size=1, groups=groups, bias=True)
            self.channel_sigmoid = nn.Sigmoid()

        def forward(self, x):
            b, c, h, w = x.shape
            assert c == self.channels, f"Expected {self.channels} channels, got {c}"
            norm_x = self.normalization(x)
            norm_groups = norm_x.reshape(b, self.groups, self.group_size, h, w)
            avg_pool = norm_groups.mean(dim=2)
            max_pool = norm_groups.amax(dim=2)
            spatial_descriptor = torch.stack([avg_pool, max_pool], dim=2).reshape(b, 2 * self.groups, h, w)
            spatial_attention_3x3 = self.spatial_sigmoid(self.spatial_conv_3x3(spatial_descriptor))
            spatial_attention_7x7 = self.spatial_sigmoid(self.spatial_conv_7x7(spatial_descriptor))
            multi_scale_features = torch.stack([spatial_attention_3x3, spatial_attention_7x7], dim=2)
            multi_scale_features = multi_scale_features.reshape(b, 2 * self.groups, h, w)
            spatial_attention = self.spatial_sigmoid(self.spatial_fusion(multi_scale_features)).unsqueeze(2)
            channel_attention = self.channel_pool(norm_x)
            channel_attention = self.channel_fc1(channel_attention)
            channel_attention = self.channel_relu(channel_attention)
            channel_attention = self.channel_fc2(channel_attention)
            channel_attention = self.channel_sigmoid(channel_attention)
            channel_attention = channel_attention.reshape(b, self.groups, self.group_size, 1, 1)
            input_groups = x.reshape(b, self.groups, self.group_size, h, w)
            output_groups = input_groups * spatial_attention + input_groups * channel_attention
            return output_groups.reshape(b, c, h, w)

    class LabelCorrelationHead(nn.Module):
        def __init__(self, num_features, num_classes, projection_dim=0, projection_depth=1, attn_dim=1):
            super().__init__()
            self.num_classes = num_classes
            self.dim = attn_dim
            if projection_dim == 0:
                projection_dim = num_features
            projection_layers = []
            for i in range(projection_depth):
                projection_layers.append(nn.Linear(num_features if i == 0 else projection_dim, projection_dim))
                projection_layers.append(nn.BatchNorm1d(projection_dim))
                projection_layers.append(nn.ReLU(inplace=True))
            self.projection = nn.Sequential(*projection_layers)
            self.qk = nn.Linear(projection_dim, num_classes * 2 * attn_dim, bias=False)
            self.sigmoid = nn.Sigmoid()
            self.gamma = nn.Parameter(torch.zeros(num_classes), requires_grad=True)
            self.fc = nn.Linear(num_features, num_classes)
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        def calc_correlated_logits(self, features, logits):
            b, c = features.shape
            projected_features = self.projection(features)
            q, k = self.qk(projected_features).chunk(2, dim=-1)
            q = q.reshape(b, self.num_classes, self.dim)
            k = k.reshape(b, self.num_classes, self.dim)
            attn = torch.bmm(q, k.transpose(1, 2))
            diagonal_mask = torch.eye(self.num_classes, device=attn.device, dtype=torch.bool).unsqueeze(0)
            attn = attn.masked_fill(diagonal_mask, 0.0)
            denom = attn.abs().max(dim=-1, keepdim=True)[0].clamp_min(1e-8)
            attn = attn / denom
            probabilities = self.sigmoid(logits)
            return torch.bmm(attn, probabilities.unsqueeze(-1)).squeeze(-1)

        def forward(self, features):
            logits = self.fc(features)
            return logits + self.gamma * self.calc_correlated_logits(features, logits)

    def bnact_attn_forward(self, x):
        """BatchNorm2d (như gốc) rồi attention ngay sau đó — thay forward của norm1 (notebook cell 17)."""
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.add_(1)
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum
        if self.training:
            bn_training = True
        else:
            bn_training = self.running_mean is None and self.running_var is None
        x = F.batch_norm(
            x,
            self.running_mean if not self.training or self.track_running_stats else None,
            self.running_var if not self.training or self.track_running_stats else None,
            self.weight, self.bias, bn_training, exponential_average_factor, self.eps,
        )
        return self.attn(x)

    def insert_attn_forward_fn(module, attn, insert_after="bn1"):
        if insert_after != "bn1":
            raise NotImplementedError("Chỉ hỗ trợ chèn sau bn1 (norm1) như notebook.")
        target_module = module.norm1
        if hasattr(target_module, "attn"):
            raise RuntimeError("Attention has already been inserted into this module.")
        if not isinstance(target_module, nn.BatchNorm2d):
            raise TypeError(f"Target module must be nn.BatchNorm2d, got {type(target_module).__name__}")
        target_module.add_module("attn", attn)
        target_module.forward = bnact_attn_forward.__get__(target_module, target_module.__class__)

    class DenseNet121_MGSCSE_LCD(nn.Module):
        def __init__(self, num_classes=14, pretrained=False, memory_efficient=False, group_size=32):
            super().__init__()
            self.num_classes = num_classes
            self.group_size = group_size
            self.backbone = create_model("densenet121", pretrained=pretrained, num_classes=0,
                                         global_pool="", memory_efficient=memory_efficient)
            self.num_features = self.backbone.num_features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.insert_attention_modules(blocks=[3, 4])
            self.fc = LabelCorrelationHead(num_features=self.num_features, num_classes=num_classes, projection_depth=1)

        def insert_attention_modules(self, blocks):
            from timm.models.densenet import DenseLayer

            inserted = 0
            block_counts = {block: 0 for block in blocks}
            for name, module in list(self.backbone.named_modules()):
                if not isinstance(module, DenseLayer):
                    continue
                target_block = next((b for b in blocks if f"denseblock{b}." in name), None)
                if target_block is None:
                    continue
                channels = module.norm1.num_features
                assert channels % self.group_size == 0
                attention = MultiScaleGroupSpatialChannelSE(channels=channels, groups=channels // self.group_size, reduction=4)
                insert_attn_forward_fn(module=module, attn=attention, insert_after="bn1")
                inserted += 1
                block_counts[target_block] += 1
            assert inserted == 40, f"Expected 40 MGSCSE modules, but inserted {inserted}."
            assert block_counts.get(3, 0) == 24 and block_counts.get(4, 0) == 16, block_counts
            self.num_attention_modules = inserted

        def forward(self, x):
            features = self.backbone.forward_features(x)
            features = torch.flatten(self.pool(features), start_dim=1)
            return self.fc(features)

    return DenseNet121_MGSCSE_LCD


class DenseNet121MGSCSE(TorchChestModel):
    key = "densenet"
    display_name = "DenseNet121"
    description = ("DenseNet121 + MGSCSE (attention không gian đa tỉ lệ + kênh theo nhóm, chèn vào denseblock3-4) "
                   "+ LCD (đầu tương quan nhãn); ngưỡng tối ưu MCC từng bệnh chọn trên validation.")
    model_detail = "DenseNet121 + MGSCSE + LCD (Label Correlation Head)"
    auc_macro = 0.7806
    auc_split = "test"
    threshold_note = "ngưỡng tối ưu MCC riêng từng bệnh (chọn trên validation)"
    weights_subdir = "densenet"
    checkpoint_name = "best_model_densenet121"
    model_labels = DENSENET_LABELS
    default_thresholds = dict(zip(DENSENET_LABELS, DENSENET_THRESHOLDS))

    def build_model(self, checkpoint):
        labels = checkpoint.get("labels")
        if labels is not None and list(labels) != DENSENET_LABELS:
            log(f"[{self.key}] checkpoint ghi thứ tự nhãn khác notebook -> dùng thứ tự của checkpoint: {labels}")
            self.model_labels = list(labels)
        Model = _build_classes()
        return Model(num_classes=len(self.model_labels), pretrained=False, memory_efficient=False, group_size=32)

    def after_load(self, checkpoint):
        from ..config import LABELS

        thr_file = next((p for p in (self.checkpoint_path().parent / "best_thresholds.npy",
                                     self.candidates[0].parent / "best_thresholds.npy") if p.is_file()), None)
        if thr_file is not None:
            thr = np.load(thr_file).astype("float32")
            if len(thr) == len(self.model_labels):
                log(f"[{self.key}] dùng ngưỡng từ {thr_file}")
                self.thresholds = thr[self.idx]
                return
        thr = dict(zip(DENSENET_LABELS, DENSENET_THRESHOLDS))
        self.thresholds = np.array([thr[l] for l in LABELS], "float32")

    # ---- tiền xử lý ----------------------------------------------------
    def preprocess(self, rgb):
        import torchvision.transforms as T
        from PIL import Image

        if not hasattr(self, "_tf_eval"):
            norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            self._tf_eval = T.Compose([T.Resize(int(IMG_SIZE / 0.875)), T.CenterCrop(IMG_SIZE), T.ToTensor(), norm])
            self._tf_cam = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), norm])
        return self._tf_eval(Image.fromarray(rgb))[None]

    # ---- Grad-CAM (notebook: compute_gradcam trên denseblock4, ảnh full-frame) ----
    def gradcams(self, rgb, x, class_indices):
        import cv2
        import torch
        from PIL import Image

        target = self.model.backbone.features.denseblock4
        store = {}
        handle = target.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
        try:
            with torch.enable_grad():
                xc = self._tf_cam(Image.fromarray(rgb))[None].requires_grad_(True)
                logits = self.model(xc)
                act = store["act"]
                cams = []
                for n, c in enumerate(class_indices):
                    grads = torch.autograd.grad(logits[0, c], act, retain_graph=n < len(class_indices) - 1)[0]
                    w = grads.mean(dim=(2, 3), keepdim=True)
                    cam = torch.relu((w * act).sum(dim=1)[0]).detach().numpy()
                    cam = normalize01(cam)
                    cams.append(cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR))
        finally:
            handle.remove()
        return logits.detach(), cams
