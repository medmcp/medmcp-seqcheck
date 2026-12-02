"""Load one MRI series as a 3D volume: DICOM folder (via dcm2niix) or NIfTI file.

Every image check works on the closest canonical (RAS) orientation: HD-SEQ-ID was 0.67
correct on sagittally stored IXI volumes as written and 0.996 after reorientation.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass

import nibabel as nib
import numpy as np

_SKIP_SUFFIXES = ("_ph", "_ADC", "_ROI", "_Eq_", "_real", "_imaginary")


@dataclass
class Volume:
    """A 3D series in canonical RAS orientation."""

    data: np.ndarray  # float32, (x, y, z)
    affine: np.ndarray
    spacing: np.ndarray  # mm per voxel along x, y, z
    source: str

    @property
    def extent_mm(self) -> np.ndarray:
        """Physical size along each axis."""
        return np.asarray(self.data.shape[:3]) * self.spacing

    @property
    def min_extent_mm(self) -> float:
        """Smallest physical size: under ~100 mm the series is a slab, not a whole brain."""
        return float(self.extent_mm.min())


def _dcm2niix() -> str:
    found = shutil.which("dcm2niix")
    if found:
        return found
    try:
        import dcm2niix  # pyright: ignore[reportMissingTypeStubs]

        return str(dcm2niix.bin)  # pyright: ignore[reportUnknownMemberType]
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("dcm2niix is not installed") from exc


def dicom_to_nifti(dicom_dir: str, out_dir: str) -> str:
    """Convert one DICOM series folder with dcm2niix; return the main NIfTI path."""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [_dcm2niix(), "-z", "y", "-b", "y", "-ba", "y", "-f", "%s_%d", "-o", out_dir, dicom_dir],
        check=False,
        capture_output=True,
        timeout=900,
    )
    files = glob.glob(os.path.join(out_dir, "*.nii.gz"))
    main = [f for f in files if not any(s in os.path.basename(f) for s in _SKIP_SUFFIXES)]
    if not (main or files):
        raise RuntimeError(f"dcm2niix produced no image for {dicom_dir}")
    return max(main or files, key=os.path.getsize)


def _pick_3d(data: np.ndarray, bvals: np.ndarray | None) -> np.ndarray:
    """4D to 3D: DWI = mean of the highest-b volumes; else first of 1-2, mean of 1.. above."""
    if data.ndim == 3:
        return data
    data = data.reshape((*data.shape[:3], -1))
    n = data.shape[3]
    if n == 1:
        return data[..., 0]
    if bvals is not None and len(bvals) == n and bvals.max() > 0:
        return data[..., bvals >= bvals.max() - 50].mean(-1)
    if n == 2:
        return data[..., 0]
    return data[..., 1:].mean(-1)


def load_volume(nifti_path: str) -> Volume:
    """Read a NIfTI file, reduce 4D to 3D, reorient to closest canonical RAS."""
    img = nib.load(nifti_path)  # pyright: ignore[reportPrivateImportUsage]
    stem = nifti_path[:-7] if nifti_path.endswith(".nii.gz") else os.path.splitext(nifti_path)[0]
    bvals = None
    if os.path.exists(stem + ".bval"):
        try:
            bvals = np.loadtxt(stem + ".bval").ravel()
        except ValueError:
            bvals = None
    data = np.asarray(np.asanyarray(img.dataobj), dtype=np.float32)  # pyright: ignore[reportAttributeAccessIssue]
    data = _pick_3d(data, bvals)
    canon = nib.as_closest_canonical(nib.Nifti1Image(data, img.affine))  # pyright: ignore[reportPrivateImportUsage,reportAttributeAccessIssue]
    vol = np.nan_to_num(np.asarray(canon.dataobj, dtype=np.float32))
    spacing = np.sqrt((canon.affine[:3, :3] ** 2).sum(0))
    return Volume(vol, np.asarray(canon.affine), spacing, nifti_path)
