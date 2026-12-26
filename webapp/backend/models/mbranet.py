"""MBRANet — ResNet50 + Contrast-Gated Coordinate Attention + Adaptive BiFPN + 4 nhánh CSRA + Weighted Decision Fusion
(notebook `MBRANet_BiFPN_CA.ipynb`).

Kiến trúc chép nguyên từ notebook (cell 9-14):
  ResNet50 (torchvision) với CABottleneck: Contrast-Gated CA sau bn3, trước phép cộng residual (16 block)
    -> C2..C5 -> Adaptive BiFPN (chiếu 1x1+BN về 256 kênh, 1 lớp BiFPN, fast normalized fusion) -> P2..P5
    -> MFC: 4 nhánh CSRA (lambda 0.5 / 0.4 / 0.3 / 0.1, T = 1) -> Weighted Decision Fusion (4 trọng số học được)
Tiền xử lý đánh giá: Resize((256, 256)) -> CenterCrop(224) -> ToTensor -> Normalize ImageNet; ngưỡng 0.5.
Grad-CAM (cell 19): Grad-CAM trên đầu vào của từng nhánh CSRA, gộp theo |trọng số WDF| đã chuẩn hoá.
Checkpoint tốt nhất: epoch 14, AUC-ROC macro VALIDATION 0.8390; trên tập TEST 0.8151 (giá trị web hiển thị).
"""
from __future__ import annotations

import numpy as np

from .base import log
from .torch_base import TorchChestModel, normalize01
from .torch_utils import place_on_frame

IMG_SIZE = 224
RESIZE = 256
CA_REDUCTION = 32
FPN_CHANNELS = 256
# vùng CenterCrop 224 trong ảnh đã Resize((256, 256)), theo phân số ảnh gốc: (x0, y0, w, h)
CROP_FRAME = ((RESIZE - IMG_SIZE) / 2 / RESIZE, (RESIZE - IMG_SIZE) / 2 / RESIZE, IMG_SIZE / RESIZE, IMG_SIZE / RESIZE)


def _build_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models.resnet import ResNet

    class ContrastGatedCoordinateAttention(nn.Module):
        def __init__(self, inp, reduction=32):
            super().__init__()
            hidden = max(8, inp // reduction)
            self.conv1 = nn.Conv2d(inp, hidden, kernel_size=1)
            self.bn1 = nn.BatchNorm2d(hidden)
            self.act = nn.Hardswish()
            self.conv_h = nn.Conv2d(hidden, inp, kernel_size=1)
            self.conv_w = nn.Conv2d(hidden, inp, kernel_size=1)
            gate_shape = (1, inp, 1, 1)
            self.pool_bias_h = nn.Parameter(torch.full(gate_shape, -2.0))
            self.pool_bias_w = nn.Parameter(torch.full(gate_shape, -2.0))
            self.pool_scale_h = nn.Parameter(torch.zeros(gate_shape))
            self.pool_scale_w = nn.Parameter(torch.zeros(gate_shape))
            self.context_h = nn.Parameter(torch.zeros(hidden, 1, 3))
            self.context_w = nn.Parameter(torch.zeros(hidden, 1, 3))

        @staticmethod
        def _pool_direction(x, dim, bias, scale):
            average = x.mean(dim=dim, keepdim=True)
            peak = x.amax(dim=dim, keepdim=True)
            contrast = (peak - average).tanh()
            mix = torch.sigmoid(bias + scale * contrast).to(average.dtype)
            return torch.lerp(average, peak, mix)

        def forward(self, x):
            height, width = x.shape[-2:]
            x_h = self._pool_direction(x, 3, self.pool_bias_h, self.pool_scale_h)
            x_w = self._pool_direction(x, 2, self.pool_bias_w, self.pool_scale_w)
            pooled = torch.cat((x_h, x_w.transpose(2, 3)), dim=2)
            encoded = self.act(self.bn1(self.conv1(pooled))).squeeze(-1)
            y_h, y_w = encoded.split((height, width), dim=2)
            y_h = y_h + F.conv1d(y_h, self.context_h, padding=1, groups=y_h.size(1))
            y_w = y_w + F.conv1d(y_w, self.context_w, padding=1, groups=y_w.size(1))
            a_h = torch.sigmoid(self.conv_h(y_h.unsqueeze(-1)))
            a_w = torch.sigmoid(self.conv_w(y_w.unsqueeze(2)))
            return x * a_h * a_w

    class CABottleneck(nn.Module):
        expansion = 4

        def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1,
                     norm_layer=None):
            super().__init__()
            if norm_layer is None:
                norm_layer = nn.BatchNorm2d
            width = int(planes * (base_width / 64.0)) * groups
            self.conv1 = nn.Conv2d(inplanes, width, kernel_size=1, bias=False)
            self.bn1 = norm_layer(width)
            self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=dilation, groups=groups,
                                   bias=False, dilation=dilation)
            self.bn2 = norm_layer(width)
            self.conv3 = nn.Conv2d(width, planes * self.expansion, kernel_size=1, bias=False)
            self.bn3 = norm_layer(planes * self.expansion)
            self.ca = ContrastGatedCoordinateAttention(inp=planes * self.expansion, reduction=CA_REDUCTION)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            out = self.ca(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            return self.relu(out)

    class FastNormalizedFusion(nn.Module):
        """w_i = ReLU(alpha_i); output = sum(w_i * x_i) / (sum(w_i) + epsilon)."""

        def __init__(self, num_inputs, epsilon=1e-4):
            super().__init__()
            self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))
            self.epsilon = epsilon

        def forward(self, features):
            assert len(features) == len(self.weights)
            weights = F.relu(self.weights)
            normalized_weights = weights / (weights.sum() + self.epsilon)
            output = 0
            for i, feature in enumerate(features):
                output = output + normalized_weights[i] * feature
            return output

    class DepthwiseSeparableConv(nn.Module):
        def __init__(self, channels=256, kernel_size=3):
            super().__init__()
            padding = kernel_size // 2
            self.depthwise = nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=1, padding=padding,
                                       groups=channels, bias=False)
            self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(channels)
            self.activation = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.activation(self.bn(self.pointwise(self.depthwise(x))))

    class BiFPNLayer(nn.Module):
        def __init__(self, channels=256, epsilon=1e-4):
            super().__init__()
            self.channels = channels
            self.fuse_p4_td = FastNormalizedFusion(num_inputs=2, epsilon=epsilon)
            self.fuse_p3_td = FastNormalizedFusion(num_inputs=2, epsilon=epsilon)
            self.fuse_p2_td = FastNormalizedFusion(num_inputs=2, epsilon=epsilon)
            self.fuse_p3_out = FastNormalizedFusion(num_inputs=3, epsilon=epsilon)
            self.fuse_p4_out = FastNormalizedFusion(num_inputs=3, epsilon=epsilon)
            self.fuse_p5_out = FastNormalizedFusion(num_inputs=2, epsilon=epsilon)
            self.conv_p4_td = DepthwiseSeparableConv(channels)
            self.conv_p3_td = DepthwiseSeparableConv(channels)
            self.conv_p2_td = DepthwiseSeparableConv(channels)
            self.conv_p3_out = DepthwiseSeparableConv(channels)
            self.conv_p4_out = DepthwiseSeparableConv(channels)
            self.conv_p5_out = DepthwiseSeparableConv(channels)

        @staticmethod
        def upsample_to(x, reference):
            return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

        @staticmethod
        def downsample_to(x, reference):
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
            if x.shape[-2:] != reference.shape[-2:]:
                x = F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)
            return x

        def forward(self, features):
            p2_in, p3_in, p4_in, p5_in = features
            p4_td = self.conv_p4_td(self.fuse_p4_td([p4_in, self.upsample_to(p5_in, p4_in)]))
            p3_td = self.conv_p3_td(self.fuse_p3_td([p3_in, self.upsample_to(p4_td, p3_in)]))
            p2_out = self.conv_p2_td(self.fuse_p2_td([p2_in, self.upsample_to(p3_td, p2_in)]))
            p3_out = self.conv_p3_out(self.fuse_p3_out([p3_in, p3_td, self.downsample_to(p2_out, p3_in)]))
            p4_out = self.conv_p4_out(self.fuse_p4_out([p4_in, p4_td, self.downsample_to(p3_out, p4_in)]))
            p5_out = self.conv_p5_out(self.fuse_p5_out([p5_in, self.downsample_to(p4_out, p5_in)]))
            return p2_out, p3_out, p4_out, p5_out

    class AdaptiveBiFPN(nn.Module):
        def __init__(self, in_channels=(256, 512, 1024, 2048), out_channels=256, num_repeats=1, epsilon=1e-4):
            super().__init__()
            self.in_channels = tuple(in_channels)
            self.out_channels = out_channels
            self.num_repeats = num_repeats
            self.projections = nn.ModuleList([
                nn.Sequential(nn.Conv2d(in_ch, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                              nn.BatchNorm2d(out_channels))
                for in_ch in in_channels
            ])
            self.bifpn_layers = nn.ModuleList([BiFPNLayer(channels=out_channels, epsilon=epsilon)
                                               for _ in range(num_repeats)])

        def forward(self, features):
            outputs = tuple(projection(feature) for projection, feature in zip(self.projections, features))
            for bifpn_layer in self.bifpn_layers:
                outputs = bifpn_layer(outputs)
            return outputs

    class CSRA(nn.Module):
        """Class-Specific Residual Attention: z = W_k^T sum(softmax(T W_k^T X) X) + lambda * W_k^T AvgPool(X)."""

        def __init__(self, in_channels=256, num_classes=14, lam=0.5, temperature=1.0):
            super().__init__()
            self.in_channels = in_channels
            self.num_classes = num_classes
            self.lam = lam
            self.temperature = temperature
            self.fc = nn.Linear(in_channels, num_classes, bias=False)

        def forward(self, x):
            B, C, H, W = x.shape
            assert C == self.in_channels
            features = x.flatten(2)
            attention_scores = torch.einsum("kc,bcn->bkn", self.fc.weight, features)
            attention = torch.softmax(attention_scores * self.temperature, dim=-1)
            attended_features = torch.einsum("bkn,bcn->bkc", attention, features)
            attention_logits = (attended_features * self.fc.weight.unsqueeze(0)).sum(dim=-1)
            global_logits = self.fc(x.mean(dim=(2, 3)))
            return attention_logits + self.lam * global_logits

    class MultiFeatureClassification(nn.Module):
        def __init__(self, in_channels=256, num_classes=14, lambdas=(0.5, 0.4, 0.3, 0.1), temperature=1.0):
            super().__init__()
            self.lambdas = list(lambdas)
            self.csra_branches = nn.ModuleList([
                CSRA(in_channels=in_channels, num_classes=num_classes, lam=lam, temperature=temperature)
                for lam in lambdas
            ])

        def forward(self, features):
            return [csra(feature) for feature, csra in zip(features, self.csra_branches)]

    class WeightedDecisionFusion(nn.Module):
        def __init__(self, num_branches=4, init_weight=1.0):
            super().__init__()
            self.num_branches = num_branches
            self.weights = nn.Parameter(torch.full((num_branches,), float(init_weight)))

        def forward(self, branch_logits):
            return sum(self.weights[i] * branch_logits[i] for i in range(self.num_branches))

    class MBRANet(nn.Module):
        def __init__(self, backbone, fpn, mfc, decision_fusion, num_classes=14):
            super().__init__()
            self.backbone = backbone
            self.fpn = fpn
            self.mfc = mfc
            self.decision_fusion = decision_fusion
            self.num_classes = num_classes

        def forward(self, x, return_features=False):
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            f1 = self.backbone.layer1(x)
            f2 = self.backbone.layer2(f1)
            f3 = self.backbone.layer3(f2)
            f4 = self.backbone.layer4(f3)
            pyramid_features = self.fpn((f1, f2, f3, f4))
            branch_logits = self.mfc(pyramid_features)
            fused_logits = self.decision_fusion(branch_logits)
            if return_features:
                return {"logits": fused_logits, "branch_logits": branch_logits,
                        "backbone_features": (f1, f2, f3, f4), "fpn_features": pyramid_features}
            return fused_logits

    def build(num_classes=14):
        backbone = ResNet(block=CABottleneck, layers=[3, 4, 6, 3], num_classes=1000)
        fpn = AdaptiveBiFPN(out_channels=FPN_CHANNELS, num_repeats=1)
        mfc = MultiFeatureClassification(in_channels=FPN_CHANNELS, num_classes=num_classes,
                                         lambdas=(0.5, 0.4, 0.3, 0.1), temperature=1.0)
        fusion = WeightedDecisionFusion(num_branches=4, init_weight=1.0)
        return MBRANet(backbone=backbone, fpn=fpn, mfc=mfc, decision_fusion=fusion, num_classes=num_classes)

    return build


class MBRANetModel(TorchChestModel):
    key = "mbranet"
    display_name = "MBRANet"
    description = ("MBRANet: ResNet50 + Contrast-Gated Coordinate Attention, Adaptive BiFPN (P2-P5), "
                   "4 nhánh CSRA đa tỉ lệ gộp bằng Weighted Decision Fusion; ngưỡng 0.5.")
    model_detail = "ResNet50 + Contrast-Gated CA + Adaptive BiFPN + 4 nhánh CSRA + Weighted Decision Fusion"
    auc_macro = 0.8151                 # AUC-ROC macro trên tập TEST (validation: 0.8390, ghi trong checkpoint)
    auc_split = "test"
    threshold_note = "ngưỡng chung 0.5 cho mọi bệnh"
    weights_subdir = "mbranet"
    checkpoint_name = "best_mbranet_bifpn_contrast_gated_ca"
    default_thresholds = {}            # 0.5 cho mọi bệnh (TEST_THRESHOLD của notebook)
    ARCHITECTURE = "MBRANet BiFPN + Contrast-Gated CA"

    def build_model(self, checkpoint):
        arch = checkpoint.get("architecture")
        if arch is not None and arch != self.ARCHITECTURE:
            raise RuntimeError(f"Checkpoint là {arch!r}, cần {self.ARCHITECTURE!r}")
        classes = checkpoint.get("classes")
        if classes is not None:
            self.model_labels = list(classes)
        return _build_classes()(num_classes=len(self.model_labels))

    def after_load(self, checkpoint):
        thr = float(checkpoint.get("threshold", 0.5))
        self.thresholds = np.full(len(self.idx), thr, "float32")
        # best_macro_auc trong checkpoint là AUC trên VALIDATION -> chỉ ghi log, web hiển thị AUC test (auc_macro)
        val_auc = checkpoint.get("best_macro_auc")
        val_txt = f"{float(val_auc):.4f}" if val_auc is not None else "?"
        log(f"[{self.key}] epoch {checkpoint.get('epoch')}, val macro AUC {val_txt}, test macro AUC {self.auc_macro}, ngưỡng {thr}")

    def preprocess(self, rgb):
        import torchvision.transforms as T
        from PIL import Image

        if not hasattr(self, "_tf_eval"):
            self._tf_eval = T.Compose([
                T.Resize((RESIZE, RESIZE)), T.CenterCrop((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        return self._tf_eval(Image.fromarray(rgb))[None]

    # ---- Grad-CAM đa nhánh (notebook cell 19: generate_multiscale_gradcam) ----
    def gradcams(self, rgb, x, class_indices):
        import torch
        import torch.nn.functional as F

        branches = self.model.mfc.csra_branches
        feats = [None] * len(branches)
        handles = [b.register_forward_pre_hook(lambda m, inp, i=i: feats.__setitem__(i, inp[0]))
                   for i, b in enumerate(branches)]
        w = self.model.decision_fusion.weights.detach().abs()
        w = w / (w.sum() + 1e-8)
        try:
            with torch.enable_grad():
                logits = self.model(x.detach().clone().requires_grad_(True))
                cams = []
                for n, c in enumerate(class_indices):
                    grads = torch.autograd.grad(logits[0, c], feats, retain_graph=n < len(class_indices) - 1)
                    fused = torch.zeros((1, 1) + tuple(x.shape[-2:]))
                    for i, (f, g) in enumerate(zip(feats, grads)):
                        cam = (g.mean(dim=(2, 3), keepdim=True) * f).sum(dim=1, keepdim=True)
                        cam = _normalize_cam(F.relu(cam))
                        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
                        fused = fused + w[i] * cam
                    fused = _normalize_cam(F.relu(fused))[0, 0].detach().numpy()
                    cams.append(place_on_frame(normalize01(fused), CROP_FRAME))
        finally:
            for h in handles:
                h.remove()
        return logits.detach(), cams


def _normalize_cam(cam):
    lo = cam.amin(dim=(2, 3), keepdim=True)
    hi = cam.amax(dim=(2, 3), keepdim=True)
    return (cam - lo) / (hi - lo + 1e-8)
