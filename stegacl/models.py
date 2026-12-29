"""Dual-architecture CNN classifiers (VGG-19-BN & ResNet-18) for CIFAR-10 and GTSRB + frozen surrogate wrapper."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from .utils import dataset_stats, extract_state_dict, sha256_file

_VGG19_CFG_E: Tuple[Any, ...] = (
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, 256, "M",
    512, 512, 512, 512, "M",
    512, 512, 512, 512, "M",
)


def _make_vgg_layers(cfg: Sequence[Any] = _VGG19_CFG_E, batch_norm: bool = True) -> nn.Sequential:
    layers: List[nn.Module] = []
    in_ch = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(in_ch, int(v), kernel_size=3, padding=1)
            if batch_norm:
                layers.extend([conv, nn.BatchNorm2d(int(v)), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv, nn.ReLU(inplace=True)])
            in_ch = int(v)
    return nn.Sequential(*layers)


def _init_vgg_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2.0 / n))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            m.weight.data.normal_(0, 0.01)
            m.bias.data.zero_()


class VGG19BNClassifier(nn.Module):
    """VGG-19-BN with 3x3 stride-1 stem; supports CIFAR-10 (32x32) and GTSRB (64x64)."""

    def __init__(self, num_classes: int = 10, image_size: int = 32):
        super().__init__()
        self.arch_name = "vgg19_bn"
        self.image_size = int(image_size)
        self.features = _make_vgg_layers(_VGG19_CFG_E, batch_norm=True)
        self.use_adapt_pool = self.image_size != 32
        self.pool = nn.AdaptiveAvgPool2d((2, 2)) if self.use_adapt_pool else nn.Identity()
        in_features = 512 * 4 if self.use_adapt_pool else 512
        self.classifier = nn.Linear(in_features, int(num_classes))
        _init_vgg_weights(self)

    def forward_features_and_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(self.features(x))
        feat_vec = feat.reshape(feat.size(0), -1)
        logits = self.classifier(feat_vec)
        return feat_vec, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(x)
        return logits

    def extract_layer_features(self, x: torch.Tensor, layer_indices: Sequence[int] = (26, 39, 52)) -> Dict[int, torch.Tensor]:
        target_set = set(int(i) for i in layer_indices)
        max_idx = max(target_set)
        out: Dict[int, torch.Tensor] = {}
        h = x
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in target_set:
                out[idx] = h.reshape(h.size(0), -1)
            if idx >= max_idx:
                break
        return out

    def forward_multilayer_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        maps: List[torch.Tensor] = []
        h = x
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in (26, 39, 52):
                maps.append(h)
        return maps

    def last_conv_layer(self) -> nn.Conv2d:
        return [m for m in self.features if isinstance(m, nn.Conv2d)][-1]


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class _ResNet18Backbone(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.linear = nn.Linear(512, int(num_classes))

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: List[nn.Module] = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)


class ResNet18Classifier(nn.Module):
    """CIFAR/GTSRB-adapted ResNet-18 (3x3 stride-1 stem, zero initial MaxPool)."""

    def __init__(self, num_classes: int = 10, image_size: int = 32):
        super().__init__()
        self.arch_name = "resnet18"
        self.image_size = int(image_size)
        self.backbone = _ResNet18Backbone(num_classes=num_classes)

    def forward_features_and_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.backbone
        out = F.relu(b.bn1(b.conv1(x)))
        out = b.layer1(out)
        out = b.layer2(out)
        out = b.layer3(out)
        out = b.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1)) if self.image_size != 32 else F.avg_pool2d(out, 4)
        feat_vec = out.reshape(out.size(0), -1)
        logits = b.linear(feat_vec)
        return feat_vec, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(x)
        return logits

    def forward_multilayer_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        b = self.backbone
        out = F.relu(b.bn1(b.conv1(x)))
        g1 = b.layer1(out)
        g2 = b.layer2(g1)
        g3 = b.layer3(g2)
        g4 = b.layer4(g3)
        return [g2, g3, g4]

    def last_conv_layer(self) -> nn.Conv2d:
        return self.backbone.layer4[-1].conv2


class DenseNet121Classifier(nn.Module):
    """CIFAR/GTSRB-adapted DenseNet-121 (3x3 stride-1 stem, zero initial MaxPool)."""

    def __init__(self, num_classes: int = 10, image_size: int = 32):
        super().__init__()
        self.arch_name = "densenet121"
        self.image_size = int(image_size)
        m = tv_models.densenet121(weights=None)
        m.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.features.pool0 = nn.Identity()
        m.classifier = nn.Linear(m.classifier.in_features, int(num_classes))
        self.backbone = m

    def forward_features_and_logits(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = F.relu(self.backbone.features(x), inplace=False)
        out = F.adaptive_avg_pool2d(feat, (1, 1)).reshape(x.size(0), -1)
        return out, self.backbone.classifier(out)

    def forward_multilayer_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        maps: List[torch.Tensor] = []
        h = x
        for name, mod in self.backbone.features.named_children():
            h = mod(h)
            if name in ("denseblock2", "denseblock3", "denseblock4"):
                maps.append(h)
        return maps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(x)
        return logits

    def last_conv_layer(self) -> nn.Conv2d:
        return [m for m in self.backbone.features.modules() if isinstance(m, nn.Conv2d)][-1]


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NonInvStegoUNet(nn.Module):
    """Non-invertible residual U-Net matched to HiNet's ~4.05M parameter budget."""

    def __init__(self, in_ch: int = 6, base: int = 70):
        super().__init__()
        self.enc1 = _ConvBlock(in_ch, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.bott = _ConvBlock(base * 4, base * 4)
        self.dec3 = _ConvBlock(base * 8, base * 2)
        self.dec2 = _ConvBlock(base * 4, base)
        self.dec1 = _ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, 3, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, cover_01: torch.Tensor, trigger_01: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cover_01, trigger_01], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        bt = self.bott(e3)
        d3 = self.dec3(torch.cat([bt, e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        delta = torch.tanh(self.head(d1)) * 0.25
        return (cover_01 + delta).clamp(0.0, 1.0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_classifier(
    arch: str,
    num_classes: int = 10,
    image_size: int = 32,
    device: Optional[torch.device] = None,
) -> nn.Module:
    a = arch.strip().lower()
    if a in ("vgg19_bn", "vgg19_bn_gtsrb", "vgg19"):
        model: nn.Module = VGG19BNClassifier(num_classes=num_classes, image_size=image_size)
    elif a in ("resnet18", "resnet18_cifar", "resnet18_gtsrb"):
        model = ResNet18Classifier(num_classes=num_classes, image_size=image_size)
    elif a in ("densenet121", "densenet121_cifar"):
        model = DenseNet121Classifier(num_classes=num_classes, image_size=image_size)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    if device is not None:
        model = model.to(device)
    return model


def load_classifier_weights(model: nn.Module, ckpt_path: str | Path, device: torch.device) -> Dict[str, Any]:
    raw = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd, key_used = extract_state_dict(raw, strip_module=True, strip_tmp_var=False)
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError:
        if hasattr(model, "backbone"):
            if any(k.startswith("backbone.") for k in sd):
                stripped = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
                model.backbone.load_state_dict(stripped, strict=True)
            else:
                model.backbone.load_state_dict(sd, strict=True)
        else:
            raise
    return {"path": str(ckpt_path), "sha256": sha256_file(ckpt_path), "state_dict_key": key_used}


class FrozenSurrogateEnsemble(nn.Module):
    """Frozen clean surrogate wrapper taking [0, 1] tensors and applying dataset normalization."""

    def __init__(
        self,
        models: Sequence[nn.Module],
        dataset: str = "cifar10",
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        mean, std = dataset_stats(dataset)
        dev = device or next(models[0].parameters()).device
        self.models = nn.ModuleList(list(models)).to(dev)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32, device=dev).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True):
        # Always keep BatchNorm running stats strictly frozen.
        return super().train(False)

    def normalize(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01 - self.mean.to(x01.device, x01.dtype)) / self.std.to(x01.device, x01.dtype)

    def forward_features_and_logits(self, x01: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        xn = self.normalize(x01)
        feats: List[torch.Tensor] = []
        logits_sum: Optional[torch.Tensor] = None
        for m in self.models:
            m.eval()
            f, lg = m.forward_features_and_logits(xn)
            feats.append(f)
            logits_sum = lg if logits_sum is None else (logits_sum + lg)
        assert logits_sum is not None
        return feats, logits_sum / float(len(self.models))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        _, mean_logits = self.forward_features_and_logits(x01)
        return mean_logits

    def forward_multilayer(self, x01: torch.Tensor, layer_indices: Sequence[int] = (26, 39, 52)) -> Dict[int, torch.Tensor]:
        xn = self.normalize(x01)
        m = self.models[0]
        m.eval()
        if hasattr(m, "extract_layer_features"):
            return m.extract_layer_features(xn, layer_indices=layer_indices)
        f, _ = m.forward_features_and_logits(xn)
        return {0: f}

