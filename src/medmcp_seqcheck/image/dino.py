"""Frozen DINOv2-S slice encoder + linear heads: series class (7) and T1 contrast (2).

Matches the evaluated configuration (dino-seq experiment, 2026-12-02): 16 slices per RAS
plane from the central 60 %, per-slice robust normalisation, 224 px, CLS + mean patch
token per slice; the heads read the mean of 8 evenly spaced axial slices.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from medmcp_seqcheck.image.volume import Volume

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_N_SLICES = 16
_SIZE = 224


class Head(nn.Module):
    """Standardise features, then one linear layer (as trained)."""

    def __init__(self, d_in: int, n_out: int) -> None:
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.net = nn.Linear(d_in, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.net((x - self.mu) / self.sd)


def _norm_slice(s: np.ndarray) -> np.ndarray:
    fg = s[s > s.min()] if (s > s.min()).mean() > 0.01 else s.ravel()
    if fg.size == 0:
        return np.zeros_like(s)
    lo, hi = np.percentile(fg, [0.5, 99.5])
    if hi <= lo:
        return np.zeros_like(s)
    return np.clip((s - lo) / (hi - lo), 0, 1)


def _square(s: np.ndarray, sp2: tuple[float, float], size: int) -> np.ndarray:
    h_mm, w_mm = s.shape[0] * sp2[0], s.shape[1] * sp2[1]
    scale = size / max(h_mm, w_mm)
    h, w = max(1, round(h_mm * scale)), max(1, round(w_mm * scale))
    t = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    out = torch.zeros(size, size)
    y0, x0 = (size - h) // 2, (size - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = t
    return out.numpy()


def axial_stack(vol: Volume, n: int = _N_SLICES, frac: float = 0.6) -> np.ndarray:
    """(n, 224, 224) axial slices in [0, 1], quantised to 8 bit as during training."""
    data, sp = vol.data, vol.spacing
    length = data.shape[2]
    lo, hi = (1 - frac) / 2 * (length - 1), (1 + frac) / 2 * (length - 1)
    idx = np.round(np.linspace(lo, hi, n)).astype(int) if length > 1 else np.zeros(n, int)
    out = np.zeros((n, _SIZE, _SIZE), np.float32)
    for j, k in enumerate(idx):
        s = np.rot90(data[:, :, k])
        out[j] = _square(_norm_slice(s), (float(sp[1]), float(sp[0])), _SIZE)
    return np.round(out * 255) / 255


@dataclass
class DinoResult:
    """Prediction for one series."""

    series_class: str
    probabilities: dict[str, float]
    p_contrast: float


class DinoClassifier:
    """DINOv2-S (frozen) with the stack's trained heads."""

    def __init__(self, encoder_dir: str, head_dir: str, device: str | None = None) -> None:
        from transformers import AutoModel

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with open(os.path.join(head_dir, "config.json")) as fh:
            self.config = json.load(fh)
        sd = torch.load(os.path.join(head_dir, "head.pt"), map_location="cpu", weights_only=True)
        self.classes: list[str] = self.config["classes"]
        self.cls_head = Head(sd["d_in"], len(self.classes))
        self.cls_head.load_state_dict(sd["cls"])
        self.con_head = Head(sd["d_in"], 2)
        self.con_head.load_state_dict(sd["contrast"])
        self.cls_head.to(self.device).eval()
        self.con_head.to(self.device).eval()
        self.encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True)
        self.encoder.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def _encode(self, slices: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(slices).to(self.device).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - self.mean) / self.std).to(self.dtype)
        h = self.encoder(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).float()

    @torch.inference_mode()
    def predict(self, vol: Volume) -> DinoResult:
        """Series class probabilities and P(post-contrast | T1-weighted)."""
        feats = self._encode(axial_stack(vol))
        k = np.round(np.linspace(0, _N_SLICES - 1, int(self.config["nslices"]))).astype(int)
        x = feats[torch.as_tensor(k, device=feats.device)].mean(0, keepdim=True)
        p = torch.softmax(self.cls_head(x), -1)[0].cpu().numpy()
        pc = float(torch.softmax(self.con_head(x), -1)[0, 1])
        top = self.classes[int(p.argmax())]
        return DinoResult(
            top, {c: round(float(v), 4) for c, v in zip(self.classes, p, strict=True)}, pc
        )
