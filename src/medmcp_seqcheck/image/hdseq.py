"""HD-SEQ-ID inference, ported to current PyTorch/MONAI and without FSL.

Faithful to neuroAI-HD/HD-SEQ-ID (commit 3b687f1, script `hd_seq_id`):
  3D volume (4D: first and last volume separately)
  -> FSL `robustfov -b 100` (here: `robustfov_crop`, a line-by-line port of FSL bet2/robustfov.cc)
  -> slice at the intensity centre of mass along voxel axis 3 (no reorientation)
  -> MONAI Resize((200,200,1)) (area) + NormalizeIntensity (z-score)
  -> 5 torchvision ResNet-18 (1-channel conv1, 9 classes), majority vote (monai VoteEnsemble).

Changes against the original: weights are loaded with ``torch.load(weights_only=True)``;
MONAI's removed ``AddChannel`` is replaced by adding the channel axis directly; the mean
softmax of the five models is returned as well (the original only votes).
"""

from __future__ import annotations

import glob
import os

import numpy as np
import scipy.ndimage
import torch
import torch.nn as nn
import torchvision
from monai.transforms import NormalizeIntensity, Resize, VoteEnsemble

LABELS = {
    0: "T2star-DSCrelated",
    1: "T1",
    2: "T2",
    3: "CT1",
    4: "FLAIR",
    5: "ADC",
    6: "SWI",
    7: "Low-B-DWI",
    8: "High-B-DWI",
}
CLASSES = [LABELS[i] for i in range(9)]


# ---------------------------------------------------------------- robustfov port
def _is_int_image(vol: np.ndarray) -> bool:
    vmax, vmin = float(vol.max()), float(vol.min())
    if vmax > vmin and vmax - vmin < 1.0:
        return False
    v = vol[vol > 1e-8]
    if v.size == 0:
        return True
    return float(np.mean(np.abs(v - np.round(v)))) < 1e-5


def _percentile(x: np.ndarray, p: float) -> float:
    """Newimage percentile: sorted values, index int(p*n), clamped."""
    s = np.sort(x, axis=None)
    i = min(max(int(p * s.size), 0), s.size - 1)
    return float(s[i])


def robustfov_crop(data: np.ndarray, affine: np.ndarray, zooms, brainsize: float = 100.0):
    """Port of FSL `robustfov -b <brainsize> -r roi` (bet2/robustfov.cc).

    Returns (roi_volume_float32, (x0, x1, y0, y1, z0, z1) half-open in NIfTI voxel indices, dim).
    """
    vol = np.asarray(data, dtype=np.float32).copy()
    if vol.min() > 0:  # cope with images set in a negative range (all voxels > 0 here)
        vol = vol - vol.min()
    is_int = _is_int_image(vol)

    # FSL newimage stores neurological (det>0) images x-flipped ("radiological" voxel order).
    lin = np.asarray(affine, dtype=float)[:3, :3]
    flip_x = np.linalg.det(lin) > 0
    if flip_x:
        vol = vol[::-1]
        lin = lin.copy()
        lin[:, 0] *= -1
    nx, ny, nz = vol.shape
    xmax, ymax, zmax = nx - 1, ny - 1, nz - 1
    vox = np.asarray(zooms[:3], dtype=float)
    zvec = np.linalg.inv(lin) @ np.array([0.0, 0.0, 1.0]) * vox
    a = np.abs(zvec)
    dim = 0
    if a[2] > a[1] and a[2] > a[0]:
        dim = 3 if zvec[2] > 0 else -3
    if a[1] > a[2] and a[1] > a[0]:
        dim = 2 if zvec[1] > 0 else -2
    if a[0] > a[2] and a[0] > a[1]:
        dim = 1 if zvec[0] > 0 else -1
    if dim == 0:
        raise ValueError("Cannot determine direction of S-I")
    ax = abs(dim) - 1
    n = vol.shape[ax]
    qdim = float(vox[ax])
    nslicevox = vol.size // n
    # per-slice stats indexed by "superior-up" coordinate k (k=0 bottom ... k=n-1 top)
    slices = np.moveaxis(vol, ax, 0)
    if dim < 0:
        slices = slices[::-1]
    nzsum = np.zeros(n)
    frac = np.zeros(n)
    for k in range(n):
        s = slices[k]
        nz_ = float(np.count_nonzero((s > 0) & (s < s.max() + 1)))
        nzsum[k] = nz_
        if nz_ > 0:
            p1 = _percentile(s, 1 - 0.99 * nz_ / nslicevox)
            p99 = _percentile(s, 1 - 0.01 * nz_ / nslicevox)
            thresh = 0.1 * (p99 - p1) + p1
            f = float(np.count_nonzero(s >= thresh)) / nz_
            if is_int and (p99 - p1 < 5):
                f = 0.85
            frac[k] = f
        else:
            frac[k] = 1.0
    minchange = 0.3
    gap = int(np.floor(3.0 / qdim + 0.5 + 0.5))  # MISCMATHS::round(3.0/qdim+0.5)
    minlen = gap
    brainlen = int(np.floor(brainsize / qdim + 0.5))
    minvoxfraction = 0.02
    if abs(dim) == 1:
        minvox = int(np.floor(ymax * zmax * minvoxfraction + 0.5))
    elif abs(dim) == 2:
        minvox = int(np.floor(xmax * zmax * minvoxfraction + 0.5))
    else:
        minvox = int(np.floor(xmax * ymax * minvoxfraction + 0.5))
    qmax = n - 1
    qbest = -1
    # robustfov.cc stores the per-slice values in a ColumnVector of length n+1 (rowmax =
    # |qend-qstart|+1), so its frac(q+1) is the value of slice q-1 in this 0-based array.
    for q in range(qmax - gap, (brainlen * 2) // 3 - 1, -1):
        baseval = frac[q + gap - 1]
        if nzsum[q - 1] > minvox and frac[q - 1] < baseval - minchange:
            stable = all(
                frac[q0 - 1] < baseval - minchange for q0 in range(q, q - minlen - 1, -1) if q0 >= 1
            )
            if stable:
                qbest = q
                break
    if qbest < 0:
        qbest = qmax
    adjust = brainlen - qbest if qbest - brainlen < 0 else 0
    size = brainlen - adjust
    if dim > 0:
        lo = max(qbest - brainlen, 0)
    else:
        lo = (n - 1) - qbest
    hi = lo + size  # half-open, newimage index along ax
    hi = min(hi, n)
    bounds = [[0, nx], [0, ny], [0, nz]]
    bounds[ax] = [lo, hi]
    roi = vol[bounds[0][0] : bounds[0][1], bounds[1][0] : bounds[1][1], bounds[2][0] : bounds[2][1]]
    if flip_x:
        roi = roi[::-1]
        bounds[0] = [nx - bounds[0][1], nx - bounds[0][0]]
    return np.ascontiguousarray(roi), tuple(b for pair in bounds for b in pair), dim


def cm_slice(roi: np.ndarray) -> int:
    """Slice through the intensity centre of mass along axis 2.

    Weighted by absolute intensity: signed images (phase, QSM) would otherwise put the
    centre outside the volume. Non-negative images are unchanged.
    """
    weights = np.abs(np.asarray(roi, dtype=np.float64))
    if not weights.any():
        return roi.shape[2] // 2
    cm = scipy.ndimage.center_of_mass(weights)
    return int(min(max(round(cm[2]), 0), roi.shape[2] - 1))


def preprocess(vol3d, affine, zooms, brainsize=100.0):
    roi, bounds, dim = robustfov_crop(vol3d, affine, zooms, brainsize)
    k = cm_slice(roi)
    sl = roi[:, :, k]
    x = torch.as_tensor(sl, dtype=torch.float32)[None, :, :, None]  # AddChannel -> (1,X,Y,1)
    x = Resize((200, 200, 1))(x)
    x = NormalizeIntensity()(x)
    x = torch.as_tensor(x).squeeze(-1)  # (1,200,200)
    info = {
        "robustfov_bounds": bounds,
        "si_dim": dim,
        "cm_slice_roi": k,
        "cm_slice_orig": k + (bounds[4] if abs(dim) == 3 else 0),
        "roi_shape": roi.shape,
    }
    return x, info


# ---------------------------------------------------------------- model
def _resnet18() -> nn.Module:
    net = torchvision.models.resnet18(num_classes=9)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    net.fc = nn.Linear(in_features=512, out_features=9, bias=True)
    return net


class HDSeqID:
    def __init__(self, weights_dir: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        files = sorted(glob.glob(os.path.join(weights_dir, "*.pth")))
        if len(files) != 5:
            raise FileNotFoundError(
                f"HD-SEQ-ID needs 5 fold weights in {weights_dir}, found {len(files)}"
            )
        self.models = []
        for f in files:
            m = _resnet18()
            m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True), strict=True)
            self.models.append(m.to(self.device).eval())
        self.vote = VoteEnsemble(num_classes=9)

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        xb = x.unsqueeze(0).to(self.device)  # (1,1,200,200)
        logits = [m(xb)[0] for m in self.models]
        votes = [lg.argmax() for lg in logits]
        label = int(self.vote(votes).cpu())
        prob = torch.stack([torch.softmax(lg, 0) for lg in logits]).mean(0).cpu().numpy()
        return LABELS[label], prob, [LABELS[int(v)] for v in votes]
