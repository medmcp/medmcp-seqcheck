"""check_series_images: image second opinion on MRI series weighting and contrast."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import pydicom

from medmcp_seqcheck.combine import WHOLE_BRAIN_MIN_MM, ImageVotes, decide
from medmcp_seqcheck.image.volume import Volume, dicom_to_nifti, load_volume
from medmcp_seqcheck.models import load_models
from medmcp_seqcheck.nifti_series import find_nifti, label_nifti

_DEFAULT_MAX_SERIES = 60


def _series_files(root: Path, wanted: set[str]) -> dict[str, list[Path]]:
    """Files of the wanted series (headers only, no pixel data)."""
    out: dict[str, list[Path]] = {}
    for dirpath, _, names in os.walk(root):
        for name in names:
            p = Path(dirpath) / name
            try:
                ds = pydicom.dcmread(  # pyright: ignore[reportUnknownMemberType]
                    str(p), stop_before_pixels=True, specific_tags=["SeriesInstanceUID"]
                )
            except Exception:
                continue
            uid = str(ds.get("SeriesInstanceUID", ""))
            if uid in wanted:
                out.setdefault(uid, []).append(p)
    return out


def _link_series(files: list[Path], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        os.symlink(f.resolve(), dest / f"{i:06d}.dcm")


def _votes(vol: Volume) -> tuple[ImageVotes, dict[str, Any]]:
    dino, hdseq = load_models()
    whole = vol.min_extent_mm >= WHOLE_BRAIN_MIN_MM
    d = dino.predict(vol)
    from medmcp_seqcheck.image import hdseq as hd

    x, _info = hd.preprocess(  # pyright: ignore[reportUnknownMemberType]
        vol.data, vol.affine, tuple(float(s) for s in vol.spacing)
    )
    h_label, h_prob, _ = hdseq.predict(x)
    h_p = float(h_prob[hd.CLASSES.index(h_label)])
    votes = ImageVotes(
        whole_brain=whole,
        dino_class=d.series_class,
        dino_p_contrast=d.p_contrast if d.series_class in ("T1", "T1C") else None,
        hdseq_class=h_label,
        hdseq_prob=h_p,
    )
    detail = {
        "dino": {
            "class": d.series_class,
            "confidence": max(d.probabilities.values()),
            "p_contrast": round(d.p_contrast, 4) if votes.dino_p_contrast is not None else None,
        },
        "hdseqid": {"class": h_label, "probability": round(h_p, 4)},
        "whole_brain": whole,
        "smallest_extent_mm": round(vol.min_extent_mm, 1),
    }
    return votes, detail


def _select(
    series: list[dict[str, Any]], scope: str, uids: set[str] | None
) -> list[dict[str, Any]]:
    if uids:
        return [s for s in series if s["series_uid"] in uids]
    # Localizers are never worth a check; other derived series (resampled, reformatted)
    # still carry the acquisition's contrast and are checked.
    usable = [s for s in series if s.get("weighting_detail") != "localizer"]
    if scope == "all":
        return usable
    return [
        s
        for s in usable
        if (
            (s["weighting"] == "T1w" and s["contrast"] == "unknown")
            or s["weighting"] == "unknown"
            or any("description" in r for r in s["review_reasons"])
        )
    ]


def check_series_images(
    root_dir: Path,
    scope: Literal["open", "all"] = "open",
    series_uids: list[str] | None = None,
    max_series: int = _DEFAULT_MAX_SERIES,
) -> dict[str, Any]:
    """Check MRI series weighting and contrast on the images, for DICOM and NIfTI series.

    Only call this tool when the user wants series selected or confirmed by contrast or
    weighting and the header labels (``classify_series``) left them open, or when the user
    asks for an image check. Not needed for series whose header already decides.

    Labels each series from its header first: DICOM headers (same rules as
    ``classify_series``) or, for NIfTI files, the JSON sidecar next to them (same rules;
    without a sidecar weighting and contrast start as ``unknown``). Then runs two image
    models on the selected series: the stack's
    DINOv2 probe and HD-SEQ-ID. For T1-weighted series, a header ``unknown`` contrast
    becomes ``yes``/``no`` only when both image models agree confidently on a whole-brain
    volume; otherwise it stays ``unknown`` and the series is flagged. Image models never
    decide contrast on slabs (smallest extent under 100 mm), spine or body. Reads pixel
    data; writes only temporary files that are deleted afterwards.

    Args:
        root_dir: Folder with DICOM files and/or NIfTI files (``.nii``/``.nii.gz``, searched
            recursively; masks and dcm2niix side products are skipped), or one NIfTI file.
        scope: ``open`` (default): only series the header left open (T1w with unknown
            contrast, unknown weighting, weighting from the description only). ``all``:
            every MR series except localizers.
        series_uids: Check exactly these series, overriding ``scope``: SeriesInstanceUID for
            DICOM, the file path relative to ``root_dir`` for NIfTI.
        max_series: Stop after this many series (about 1-2 s each on a GPU); the rest
            are listed as not checked.

    Returns:
        Dict with ``summary``, ``series`` (header, dino, hdseqid and final labels with
        reasons per checked series), ``not_checked`` and ``_render``.
    """
    from medmcp_dicom.tools.classify_series import classify_series

    root = Path(root_dir)
    if not root.exists():
        raise ValueError(f"root_dir does not exist: {root_dir}")
    flat: list[dict[str, Any]] = []
    n_dicom = 0
    if root.is_dir():
        header = classify_series(root)
        n_dicom = int(header["summary"]["mr_series"])
        flat = [
            {**s, "patient": p["patient_id"], "study_date": st["study_date"], "source": "dicom"}
            for p in header["patients"]
            for st in p["studies"]
            for s in st["series"]
        ]
    nifti = [label_nifti(f, root) for f in find_nifti(root)]
    flat += nifti
    if not flat:
        raise ValueError(f"no MR DICOM series or NIfTI files found under {root_dir}")
    chosen = _select(flat, scope, set(series_uids) if series_uids else None)
    todo, skipped = chosen[:max_series], chosen[max_series:]
    dicom_uids = {s["series_uid"] for s in todo if s["source"] == "dicom"}
    files = _series_files(root, dicom_uids) if dicom_uids else {}

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="seqcheck_") as tmp:
        for i, s in enumerate(todo):
            row: dict[str, Any] = {
                "patient": s["patient"],
                "study_date": s["study_date"],
                "series_number": s["series_number"],
                "series_description": s["series_description"],
                "series_uid": s["series_uid"],
                "source": s["source"],
                "header": {
                    "weighting": s["weighting"],
                    "weighting_detail": s.get("weighting_detail") or None,
                    "contrast": s["contrast"],
                },
            }
            if s["source"] != "dicom":
                row["file"] = s["file"]
            try:
                if s["source"] == "dicom":
                    link = Path(tmp) / f"s{i}" / "dicom"
                    _link_series(files.get(s["series_uid"], []), link)
                    nii = dicom_to_nifti(str(link), str(Path(tmp) / f"s{i}" / "nii"))
                else:
                    nii = s["path"]
                vol = load_volume(nii)
                votes, detail = _votes(vol)
                row.update(detail)
            except Exception as exc:
                votes = ImageVotes(whole_brain=False)
                row["image_error"] = str(exc)[:300]
            from_desc = any("description" in r for r in s["review_reasons"])
            dec = decide(s["weighting"], s["contrast"], from_desc, votes)
            row["final"] = {
                "weighting": dec.weighting,
                # The header's detail ("multi-echo GRE, phase", "QSM map") says what an
                # "other" series is; it only holds while the header's weighting stands.
                "weighting_detail": (
                    s.get("weighting_detail") or None if dec.weighting == s["weighting"] else None
                ),
                "weighting_from": dec.weighting_from,
                "contrast": dec.contrast,
                "contrast_from": dec.contrast_from,
            }
            row["needs_review"] = dec.needs_review or "image_error" in row
            row["review_reasons"] = dec.review_reasons + (
                [f"image check failed: {row['image_error']}"] if "image_error" in row else []
            )
            rows.append(row)
    elapsed = time.perf_counter() - t0

    t1 = [r for r in rows if r["final"]["weighting"] == "T1w"]
    summary = {
        "mr_series_in_folder": n_dicom + len(nifti),
        "dicom_series": n_dicom,
        "nifti_files": len(nifti),
        "selected": len(chosen),
        "checked": len(rows),
        "not_checked": len(skipped),
        "t1_contrast_resolved_by_images": sum(
            r["final"]["contrast_from"].startswith("images") for r in t1
        ),
        "t1_contrast_still_unknown": sum(r["final"]["contrast"] == "unknown" for r in t1),
        "needs_review": sum(r["needs_review"] for r in rows),
        "seconds": round(elapsed, 1),
    }
    render = (
        "DISPLAY RULES — follow exactly:\n"
        f"• Title: **MRI series image check** — `{root_dir}`\n"
        "• First line: 'Header labels checked against two image models (DINOv2 probe, "
        "HD-SEQ-ID); contrast is only decided from images when both agree on a whole-brain "
        "volume.'\n"
        "• Summary table from summary (Checked, Contrast resolved by images, Still unknown, "
        "Needs review, Not checked, Time).\n"
        "• Per series one row: # | Series (description, or file name for NIfTI) | Source "
        "(DICOM / NIfTI+sidecar / NIfTI) | Header | DINO | HD-SEQ-ID | Final | Review.\n"
        "  Header = weighting (with weighting_detail in brackets when set, e.g. 'other "
        "(multi-echo GRE, phase)')/contrast; DINO = class (+ p_contrast for T1); HD-SEQ-ID = class "
        "(probability); Final = weighting (with its weighting_detail when set)/contrast "
        "and 'from';\n"
        "  Review = '⚠ ' + first reason or '—'.\n"
        "• Contrast 'unknown' is NOT 'no contrast'. Never turn it into yes/no yourself.\n"
        "• Omit UIDs unless the user asks. Use '—' for missing values.\n"
        "NEXT ACTION: list series that still need review and ask the user to confirm or "
        "correct them before using contrast for selection."
        + (f" Say that {len(skipped)} series were not checked (max_series)." if skipped else "")
    )
    return {
        "summary": summary,
        "series": rows,
        "not_checked": [
            {
                "series_number": s["series_number"],
                "series_description": s["series_description"],
                **({"file": s["file"]} if s["source"] != "dicom" else {}),
            }
            for s in skipped
        ],
        "_render": render,
    }
