"""Self-contained 16-block HiNet INN + device-agnostic Haar DWT/IWT compatible with SDriBA checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.init as init

from .utils import extract_state_dict, sha256_file


def _init_weights_zero_last(conv: nn.Conv2d, scale: float = 0.0) -> None:
    init.kaiming_normal_(conv.weight, a=0, mode="fan_in")
    conv.weight.data *= scale
    if conv.bias is not None:
        conv.bias.data.zero_()


class ResidualDenseBlockOut(nn.Module):
    """5-layer dense block matching SDriBA's ResidualDenseBlock_out state_dict keys exactly."""

    def __init__(self, in_ch: int, out_ch: int, bias: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 32, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(in_ch + 32, 32, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(in_ch + 64, 32, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(in_ch + 96, 32, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(in_ch + 128, out_ch, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(inplace=True)
        _init_weights_zero_last(self.conv5, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1))


class INVBlock(nn.Module):
    """Invertible affine coupling block matching SDriBA's INV_block state_dict keys (r, y, f)."""

    def __init__(self, clamp: float = 2.0, in_1: int = 3, in_2: int = 3):
        super().__init__()
        self.split_len1 = in_1 * 4
        self.split_len2 = in_2 * 4
        self.clamp = float(clamp)
        self.r = ResidualDenseBlockOut(self.split_len1, self.split_len2)
        self.y = ResidualDenseBlockOut(self.split_len1, self.split_len2)
        self.f = ResidualDenseBlockOut(self.split_len2, self.split_len1)

    def e(self, s: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.clamp * 2.0 * (torch.sigmoid(s) - 0.5))

    def forward(self, x: torch.Tensor, rev: bool = False) -> torch.Tensor:
        x1 = x.narrow(1, 0, self.split_len1)
        x2 = x.narrow(1, self.split_len1, self.split_len2)
        if not rev:
            t2 = self.f(x2)
            y1 = x1 + t2
            s1, t1 = self.r(y1), self.y(y1)
            y2 = self.e(s1) * x2 + t1
        else:
            s1, t1 = self.r(x1), self.y(x1)
            y2 = (x2 - t1) / self.e(s1)
            t2 = self.f(y2)
            y1 = x1 - t2
        return torch.cat((y1, y2), 1)


class HiNet(nn.Module):
    """16-block Invertible Neural Network matching SDriBA/HiNet checkpoint keys (inv1..inv16)."""

    def __init__(self, num_blocks: int = 16, clamp: float = 2.0, init_scale: float = 0.01):
        super().__init__()
        self.num_blocks = int(num_blocks)
        for idx in range(1, self.num_blocks + 1):
            setattr(self, f"inv{idx}", INVBlock(clamp=clamp))
        # Apply small Gaussian initialization matching SDriBA's init_model helper
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.normal_(m.weight, 0.0, init_scale)
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor, rev: bool = False) -> torch.Tensor:
        indices = range(1, self.num_blocks + 1) if not rev else range(self.num_blocks, 0, -1)
        out = x
        for idx in indices:
            out = getattr(self, f"inv{idx}")(out, rev=rev)
        return out


class HaarDWT(nn.Module):
    """Device-agnostic 2D Haar Discrete Wavelet Transform (matches SDriBA's dwt_init exactly)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        x_ll = x1 + x2 + x3 + x4
        x_hl = -x1 - x2 + x3 + x4
        x_lh = -x1 + x2 - x3 + x4
        x_hh = x1 - x2 - x3 + x4
        return torch.cat((x_ll, x_hl, x_lh, x_hh), dim=1)


class HaarIWT(nn.Module):
    """Device-agnostic 2D Haar Inverse Discrete Wavelet Transform (matches SDriBA's iwt_init on CPU & CUDA)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.size()
        out_c = ch // 4
        x1 = x[:, 0:out_c, :, :] / 2.0
        x2 = x[:, out_c:out_c * 2, :, :] / 2.0
        x3 = x[:, out_c * 2:out_c * 3, :, :] / 2.0
        x4 = x[:, out_c * 3:out_c * 4, :, :] / 2.0
        out = torch.zeros((bsz, out_c, h * 2, w * 2), dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
        out[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
        out[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
        out[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
        return out


def build_hinet_and_dwt(device: torch.device, num_blocks: int = 16) -> Tuple[HiNet, HaarDWT, HaarIWT]:
    return HiNet(num_blocks=num_blocks).to(device), HaarDWT().to(device), HaarIWT().to(device)


def load_hinet_checkpoint(
    ckpt_path: Optional[str | Path],
    device: torch.device,
    num_blocks: int = 16,
) -> Tuple[HiNet, HaarDWT, HaarIWT, Optional[torch.Tensor], Dict[str, Any]]:
    """Build HiNet + DWT/IWT and optionally load SDriBA or StegaCL adapted weights."""
    net, dwt, iwt = build_hinet_and_dwt(device=device, num_blocks=num_blocks)
    if ckpt_path is None:
        return net, dwt, iwt, None, {"path": None, "sha256": None, "state_dict_key": "random_init"}
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"HiNet checkpoint not found: {p}")
    raw = torch.load(str(p), map_location=device, weights_only=False)
    sd, key_used = extract_state_dict(raw, strip_module=True, strip_tmp_var=True)
    net.load_state_dict(sd, strict=True)
    trig: Optional[torch.Tensor] = None
    if isinstance(raw, dict):
        for tk in ("trigger_tensor", "trigger_01"):
            if tk in raw and isinstance(raw[tk], torch.Tensor):
                trig = raw[tk].detach().to(device)
                if trig.dim() == 4:
                    trig = trig.squeeze(0)
                break
    info = {"path": str(p), "sha256": sha256_file(p), "state_dict_key": key_used}
    return net, dwt, iwt, trig, info

