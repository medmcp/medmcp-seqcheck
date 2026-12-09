# pyright: basic
"""NIfTI input: discovery, sidecar labelling with the DICOM rules, mixed folders."""

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from medmcp_dicom.tools._series_rules import label_series  # pyright: ignore[reportPrivateUsage]

from medmcp_seqcheck.models import dinov2_dir, hdseq_dir
from medmcp_seqcheck.nifti_series import find_nifti, header_from_sidecar, label_nifti
from medmcp_seqcheck.tools.check_series_images import check_series_images
from tests.test_check_series_images import (  # pyright: ignore[reportPrivateUsage]
    T1_SE,
    _write_series,
)

# dcm2niix sidecars: times in seconds, codes joined with "_".
MPRAGE = {
    "ScanningSequence": "GR_IR", "SequenceVariant": "SK_SP_MP", "MRAcquisitionType": "3D",
    "RepetitionTime": 2.3, "EchoTime": 0.00298, "InversionTime": 0.9, "FlipAngle": 9,
    "MagneticFieldStrength": 3, "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"],
}  # fmt: skip
FLAIR = {
    "ScanningSequence": "SE_IR", "SequenceVariant": "SK_SP_MP", "MRAcquisitionType": "2D",
    "RepetitionTime": 9.0, "EchoTime": 0.089, "InversionTime": 2.5, "FlipAngle": 150,
    "MagneticFieldStrength": 3, "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"],
}  # fmt: skip
T2 = {**FLAIR, "ScanningSequence": "SE", "SequenceVariant": "SK_SP", "InversionTime": None,
      "RepetitionTime": 4.0, "EchoTime": 0.1}  # fmt: skip


def _nii(path: Path, meta: dict[str, Any] | None = None, label: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    if label:
        data = np.zeros((64, 64, 40), np.uint8)
        data[20:40, 20:40, 10:30] = 1
    else:
        zz, yy, xx = np.mgrid[:40, :64, :64]
        ball = ((xx - 32) ** 2 + (yy - 32) ** 2 + ((zz - 20) * 1.5) ** 2) < 28**2
        data = (ball * 800 + rng.integers(0, 50, ball.shape)).transpose(2, 1, 0).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.diag([3.0, 3.0, 3.5, 1.0])), str(path))  # pyright: ignore[reportPrivateImportUsage]
    if meta is not None:
        stem = path.name[: -len(".nii.gz")] if path.name.endswith(".nii.gz") else path.stem
        (path.parent / f"{stem}.json").write_text(
            json.dumps({k: v for k, v in meta.items() if v is not None})
        )
    return path


def test_sidecar_goes_through_the_dicom_rules() -> None:
    """Seconds become ms, GR_IR becomes [GR, IR]: MPRAGE is T1w, FLAIR is FLAIR, T2 is T2w."""
    assert header_from_sidecar(MPRAGE, "x").tr_ms == pytest.approx(2300)
    assert header_from_sidecar(MPRAGE, "x").scanning_sequence == ["GR", "IR"]
    labels = {
        name: label_series(header_from_sidecar(meta, "img")).weighting
        for name, meta in {"a": MPRAGE, "b": FLAIR, "c": T2}.items()
    }
    assert labels == {"a": "T1w", "b": "FLAIR", "c": "T2w"}


def test_contrast_field_in_sidecar_is_yes(tmp_path: Path) -> None:
    """A filled contrast field in the sidecar counts as evidence, as in DICOM."""
    p = _nii(tmp_path / "img1.nii.gz", {**MPRAGE, "ContrastBolusAgent": "Gadovist"})
    row = label_nifti(p, tmp_path)
    assert (row["weighting"], row["contrast"], row["source"]) == ("T1w", "yes", "nifti+sidecar")


def test_no_sidecar_neutral_name_is_unknown(tmp_path: Path) -> None:
    """Without a sidecar and with a neutral name nothing is known, and it says why."""
    row = label_nifti(_nii(tmp_path / "s1" / "img-03.nii.gz"), tmp_path)
    assert (row["weighting"], row["contrast"], row["source"]) == ("unknown", "unknown", "nifti")
    assert any("without a JSON sidecar" in r for r in row["review_reasons"])
    assert row["file"] == "s1/img-03.nii.gz"


def test_bids_name_is_weak_evidence(tmp_path: Path) -> None:
    """A BIDS suffix reads like a description: weighting from the name, flagged."""
    row = label_nifti(_nii(tmp_path / "sub-01_ce-gd_T1w.nii.gz"), tmp_path)
    assert row["weighting"] == "T1w"
    assert any("description" in r for r in row["review_reasons"])


def test_find_skips_masks_and_side_products(tmp_path: Path) -> None:
    """Label maps, *_mask/_seg and dcm2niix *_ph are not series."""
    _nii(tmp_path / "a.nii.gz")
    _nii(tmp_path / "a_ph.nii.gz")
    _nii(tmp_path / "tumour_seg.nii.gz")
    _nii(tmp_path / "labels.nii.gz", label=True)
    _nii(tmp_path / ".hidden" / "b.nii.gz")
    assert [p.name for p in find_nifti(tmp_path)] == ["a.nii.gz"]


def test_find_skips_medmcp_derivatives(tmp_path: Path) -> None:
    """Files and set folders named by the MedMCP convention (``_desc-``) are not series."""
    _nii(tmp_path / "T1w.nii.gz")
    _nii(tmp_path / "T1w_desc-hdbet.nii.gz")
    _nii(tmp_path / "T1w_space-MNI152_desc-ants.nii.gz")
    _nii(tmp_path / "T1w_desc-totalseg" / "brain.nii.gz")
    assert [p.name for p in find_nifti(tmp_path)] == ["T1w.nii.gz"]


def test_mixed_folder_selects_from_both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DICOM T1 (contrast unknown) and NIfTI without sidecar are both open; NIfTI FLAIR is not."""
    import medmcp_seqcheck.tools.check_series_images as mod

    def _fail(_vol: Any) -> Any:
        raise RuntimeError("no models in this test")

    monkeypatch.setattr(mod, "_votes", _fail)
    _write_series(tmp_path / "dicom", "t1", {**T1_SE, "SeriesDescription": "AX T1"})
    _nii(tmp_path / "nifti" / "img-01.nii.gz")
    _nii(tmp_path / "nifti" / "img-02.nii.gz", FLAIR)
    res = check_series_images(tmp_path)
    assert res["summary"]["dicom_series"] == 1
    assert res["summary"]["nifti_files"] == 2
    assert sorted(r["source"] for r in res["series"]) == ["dicom", "nifti"]
    nifti_row = next(r for r in res["series"] if r["source"] == "nifti")
    assert nifti_row["file"] == "nifti/img-01.nii.gz"


def test_single_file_and_empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One NIfTI file works as root_dir; a folder with nothing usable is an error."""
    import medmcp_seqcheck.tools.check_series_images as mod

    monkeypatch.setattr(mod, "_votes", lambda _v: (_ for _ in ()).throw(RuntimeError("x")))  # pyright: ignore[reportUnknownLambdaType,reportUnknownMemberType,reportUnknownArgumentType]
    f = _nii(tmp_path / "one.nii.gz")
    assert check_series_images(f)["summary"]["checked"] == 1
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no MR DICOM series or NIfTI"):
        check_series_images(tmp_path / "empty")


@pytest.mark.skipif(
    not (hdseq_dir().is_dir() and dinov2_dir().is_dir()), reason="model weights not installed"
)
def test_models_run_on_nifti(tmp_path: Path) -> None:
    """With weights: a NIfTI without sidecar gets a weighting from the image model."""
    _nii(tmp_path / "img.nii.gz")
    (row,) = check_series_images(tmp_path)["series"]
    assert "image_error" not in row, row.get("image_error")
    assert row["final"]["weighting_from"].startswith("image")


# Multi-echo GRE for QSM, one file per echo (dcm2niix _e1.._e6), Siemens 3 T.
_ME_GRE = {
    "ScanningSequence": "GR", "SequenceVariant": "SP", "MRAcquisitionType": "3D",
    "RepetitionTime": 0.035, "FlipAngle": 15, "MagneticFieldStrength": 3,
    "SeriesDescription": "gre_qsm_6e", "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"],
}  # fmt: skip


def test_per_echo_files_are_one_multi_echo_gre(tmp_path: Path) -> None:
    """Echo 1 of six (short TE) is not T1w/PD: the sibling sidecars make it multi-echo GRE."""
    for e in range(1, 7):
        _nii(tmp_path / f"s5_e{e}.nii.gz", {**_ME_GRE, "EchoTime": 0.00492 * e, "EchoNumber": e})
    rows = [label_nifti(p, tmp_path) for p in find_nifti(tmp_path)]
    assert len(rows) == 6
    assert {r["weighting_detail"] for r in rows} == {"multi-echo GRE, magnitude"}
    assert rows[0]["echo_times_ms"] == pytest.approx([4.92 * e for e in range(1, 7)])


@pytest.mark.parametrize(
    ("name", "meta", "detail"),
    [
        ("sub-01_Chimap.nii.gz", None, "QSM map"),
        ("qsm.nii.gz", None, "QSM map"),
        # QSM map whose sidecar was copied from the first echo of the GRE
        ("qsm.nii.gz", {**_ME_GRE, "EchoTime": 0.00492, "SeriesDescription": "", "ImageType": None},
         "QSM map"),
        ("sub-01_echo-1_part-mag_MEGRE.nii.gz", None, "multi-echo GRE, magnitude"),
    ],
)  # fmt: skip
def test_qsm_and_megre_names(
    tmp_path: Path, name: str, meta: dict[str, Any] | None, detail: str
) -> None:
    """QSM maps and BIDS MEGRE files are labelled other (…) and never left unknown."""
    row = label_nifti(_nii(tmp_path / name, meta), tmp_path)
    assert (row["weighting"], row["weighting_detail"]) == ("other", detail)


def test_philips_swip_sidecar_without_echo_time(tmp_path: Path) -> None:
    """Philips SWIp as dcm2niix writes it (no EchoTime, ImageType T1/MIXED/REAL) is SWI."""
    meta = {
        "ScanningSequence": "GR", "SequenceVariant": "SP", "MRAcquisitionType": "3D",
        "RepetitionTime": 0.051, "FlipAngle": 20, "MagneticFieldStrength": 3,
        "SeriesDescription": "SWIp_6_Echo",
        "ImageType": ["ORIGINAL", "PRIMARY", "T1", "MIXED", "REAL"],
    }  # fmt: skip
    row = label_nifti(_nii(tmp_path / "sub-01_acq-SWI1_T1w.nii.gz", meta), tmp_path)
    assert row["weighting"] == "SWI"


def test_detail_reaches_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An 'other' series says what it is (QSM map) in header and final, not just 'other'."""
    import medmcp_seqcheck.tools.check_series_images as mod

    monkeypatch.setattr(mod, "_votes", lambda _v: (_ for _ in ()).throw(RuntimeError("x")))  # pyright: ignore[reportUnknownLambdaType,reportUnknownMemberType,reportUnknownArgumentType]
    _nii(tmp_path / "sub-01_Chimap.nii.gz")
    (row,) = check_series_images(tmp_path, scope="all")["series"]
    assert row["header"]["weighting_detail"] == "QSM map"
    assert (row["final"]["weighting"], row["final"]["weighting_detail"]) == ("other", "QSM map")
