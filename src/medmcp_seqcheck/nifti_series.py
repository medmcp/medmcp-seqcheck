# pyright: basic
"""NIfTI series: find them, and label them from their JSON sidecar with the DICOM header rules.

A NIfTI file is one series. When a dcm2niix/BIDS sidecar (same name, ``.json``) is next
to it, the acquisition fields in it (TR/TE/TI in seconds, flip angle, ScanningSequence,
ImageType, contrast/bolus fields) go through the same rules as ``classify_series``.
Without a sidecar, weighting and contrast start as ``unknown``. The file name (or the BIDS
suffix) is used like a series description: weak evidence that the images cross-check.

dcm2niix and BIDS write each echo of a multi-echo series to its own file (``_e2``,
``echo-2``). The echo times of the sibling files (same name without the echo entity, same
folder) are collected, so each echo file is labelled as part of a multi-echo series.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from medmcp_dicom.tools._series_rules import (  # pyright: ignore[reportPrivateUsage]
    SeriesHeader,
    finish,
    label_series,
)

NIFTI_SUFFIXES = (".nii.gz", ".nii")
# dcm2niix side products and label maps: never a series of their own.
_SKIP_NAME = re.compile(
    r"(_ph|_ADC|_ROI\d*|_Eq_\d*|_real|_imaginary|_mask|_seg|_dseg|_label\w*|_probseg)$", re.I
)
# MedMCP file convention: tools name derivatives ``<stem>[_space-X][_label-X]_desc-<method>...``
# beside their source, and one-mask-per-structure sets go in ``<stem>_desc-<method>/``.
_DERIVED = re.compile(r"_desc-", re.I)
_CONTRAST_KEYS = (
    "ContrastBolusAgent", "ContrastBolusIngredient", "ContrastBolusRoute",
    "ContrastBolusVolume", "ContrastBolusTotalDose", "ContrastBolusIngredientConcentration",
)  # fmt: skip
_GYRO_MHZ_PER_T = 42.577


def _stem(p: Path) -> str:
    n = p.name
    for s in NIFTI_SUFFIXES:
        if n.endswith(s):
            return n[: -len(s)]
    return n


def is_nifti(p: Path) -> bool:
    """True for ``.nii``/``.nii.gz`` files."""
    return p.name.endswith(NIFTI_SUFFIXES)


def _looks_like_label_map(p: Path) -> bool:
    """Integer volume with a handful of values: a segmentation, not an image."""
    try:
        img = nib.load(str(p))  # pyright: ignore[reportPrivateImportUsage]
        dtype = img.get_data_dtype()  # pyright: ignore[reportAttributeAccessIssue]
        if not np.issubdtype(dtype, np.integer):
            return False
        # One middle slice is enough and avoids reading the whole volume twice.
        proxy = img.dataobj  # pyright: ignore[reportAttributeAccessIssue]
        mid = proxy.shape[2] // 2 if len(proxy.shape) > 2 else 0
        sample = np.asarray(proxy[:, :, mid] if len(proxy.shape) > 2 else proxy[:])
        return len(np.unique(sample)) <= 16
    except Exception:
        return False


def find_nifti(root: Path) -> list[Path]:
    """NIfTI series under ``root`` (or ``root`` itself).

    Side products, masks and MedMCP derivatives (``_desc-`` in a file or folder name) are skipped.
    """
    if root.is_file():
        return [root] if is_nifti(root) else []
    found: list[Path] = []
    for dirpath, dirnames, names in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and not _DERIVED.search(d)
        )
        for name in sorted(names):
            p = Path(dirpath) / name
            if not is_nifti(p) or _SKIP_NAME.search(_stem(p)) or _DERIVED.search(_stem(p)):
                continue
            if _looks_like_label_map(p):
                continue
            found.append(p)
    return found


def sidecar_of(p: Path) -> Path | None:
    """The JSON sidecar next to a NIfTI file, if present."""
    j = p.with_name(_stem(p) + ".json")
    return j if j.is_file() else None


def _ms(v: Any) -> float | None:
    """BIDS times are in seconds; the rules work in milliseconds."""
    if isinstance(v, list) and v:
        v = v[0]  # pyright: ignore[reportUnknownVariableType]
    try:
        return float(v) * 1000.0  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        return None


def _float(v: Any) -> float | None:
    if isinstance(v, list) and v:
        v = v[0]  # pyright: ignore[reportUnknownVariableType]
    try:
        return float(v)  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        return None


def _codes(v: Any) -> list[str]:
    """dcm2niix writes multi-valued codes as ``GR_IR``; BIDS may give a list."""
    if isinstance(v, list):
        return [str(x).upper() for x in v if str(x)]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    if not v:
        return []
    return [s for s in re.split(r"[_\\\s]+", str(v).upper()) if s]


def header_from_sidecar(meta: dict[str, Any], name_hint: str) -> SeriesHeader:
    """A ``SeriesHeader`` from sidecar fields; the file name stands in for a description."""
    desc = str(meta.get("SeriesDescription") or "")
    h = SeriesHeader(
        description=desc or name_hint,
        protocol=str(meta.get("ProtocolName") or ""),
        scanning_sequence=_codes(meta.get("ScanningSequence")),
        sequence_variant=_codes(meta.get("SequenceVariant")),
        scan_options=_codes(meta.get("ScanOptions")),
        sequence_name=str(meta.get("SequenceName") or meta.get("PulseSequenceName") or ""),
        acquisition_type=str(meta.get("MRAcquisitionType") or ""),
        tr_ms=_ms(meta.get("RepetitionTime")),
        te_ms=_ms(meta.get("EchoTime")),
        ti_ms=_ms(meta.get("InversionTime")),
        flip_deg=_float(meta.get("FlipAngle")),
    )
    field_t = _float(meta.get("MagneticFieldStrength"))
    if field_t:
        h.field_t = field_t
    else:
        freq = _float(meta.get("ImagingFrequency"))
        if freq:
            h.field_t, h.field_from = round(freq / _GYRO_MHZ_PER_T, 2), " (from ImagingFrequency)"
    it = meta.get("ImageType")
    if isinstance(it, list) and it:
        h.image_types = [[str(x).upper() for x in it]]  # pyright: ignore[reportUnknownVariableType]
    for k in _CONTRAST_KEYS:
        v = meta.get(k)
        if v not in (None, ""):
            h.contrast_tags[k] = str(v)  # pyright: ignore[reportArgumentType]
    return h


_ECHO_ENTITY = re.compile(r"(_e\d+(?=_|$)|_echo-\d+)")


def _echo_siblings_te_ms(p: Path) -> list[float]:
    """Echo times (ms) of every echo file of the series ``p`` belongs to (sidecars only)."""
    stem = _stem(p)
    if not _ECHO_ENTITY.search(stem):
        return []
    key = _ECHO_ENTITY.sub("", stem)
    tes: set[float] = set()
    for j in p.parent.glob("*.json"):
        if _ECHO_ENTITY.sub("", j.stem) != key:
            continue
        try:
            te = _ms(json.loads(j.read_text()).get("EchoTime"))
        except (OSError, ValueError, AttributeError):
            continue
        if te is not None and te > 0:
            tes.add(round(te, 3))
    return sorted(tes)


def _name_hint(p: Path) -> str:
    """BIDS entities and suffix read like a description (``ce-gd``, ``T1w`` ...)."""
    return _stem(p).replace("_", " ").replace("-", " ")


def label_nifti(p: Path, root: Path) -> dict[str, Any]:
    """One series row in the same shape as ``classify_series`` gives for DICOM."""
    side = sidecar_of(p)
    meta: dict[str, Any] = {}
    if side is not None:
        try:
            loaded = json.loads(side.read_text())
            if isinstance(loaded, dict):
                meta = loaded  # pyright: ignore[reportUnknownVariableType]
        except (OSError, ValueError):
            meta = {}
    # Without a sidecar only the file name can say anything; the rules read it as a
    # description (weak evidence, flagged as such).
    hint = _name_hint(p)
    h = header_from_sidecar(meta, hint) if meta else SeriesHeader(description=hint)
    if meta:
        h.echo_times = _echo_siblings_te_ms(p) or ([h.te_ms] if h.te_ms else [])
        echo_no = _float(meta.get("EchoNumber"))
        h.echo_numbers = [int(echo_no)] if echo_no else []
    lab = label_series(h)
    finish(lab)
    rel = str(p.relative_to(root)) if root.is_dir() else p.name
    reasons = list(lab.review_reasons)
    if not meta:
        reasons.append("NIfTI without a JSON sidecar: no acquisition fields to read")
    return {
        "series_uid": rel,
        "series_number": meta.get("SeriesNumber"),
        "series_description": str(meta.get("SeriesDescription") or ""),
        "file": rel,
        "source": "nifti+sidecar" if meta else "nifti",
        "weighting": lab.weighting,
        "weighting_detail": lab.weighting_detail,
        "echo_times_ms": h.echo_times,
        "contrast": lab.contrast,
        "derived": lab.derived,
        "review_reasons": reasons,
        "patient": rel.split(os.sep)[0] if os.sep in rel else "—",
        "study_date": None,
        "path": str(p),
    }
