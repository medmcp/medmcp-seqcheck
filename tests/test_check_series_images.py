"""check_series_images end to end on synthetic DICOM.

Selection and error handling run everywhere; the model run needs the weights
(``MEDMCP_SEQCHECK_WEIGHTS``, baked into the image) and is skipped without them.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pydicom.uid
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset

from medmcp_seqcheck.models import dinov2_dir, hdseq_dir
from medmcp_seqcheck.tools.check_series_images import check_series_images

T1_SE: dict[str, Any] = {
    "ScanningSequence": ["SE"],
    "SequenceVariant": ["SP"],
    "MRAcquisitionType": "2D",
    "RepetitionTime": 550,
    "EchoTime": 12,
    "MagneticFieldStrength": 3,
}
T2_SE: dict[str, Any] = {**T1_SE, "RepetitionTime": 4000, "EchoTime": 100}


def _write_series(root: Path, name: str, tags: dict[str, Any], n: int = 24) -> str:
    uid = pydicom.uid.generate_uid()
    folder = root / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:128, :128]
    for i in range(n):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
        meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        ds = FileDataset(str(folder / f"{i}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.PatientID, ds.PatientName = "P1", "Doe^P1"
        ds.StudyInstanceUID, ds.StudyDate = "1.2.3", "20240101"
        ds.SeriesInstanceUID, ds.SeriesNumber, ds.InstanceNumber = uid, "1", i + 1
        ds.SOPInstanceUID, ds.SOPClassUID = (
            meta.MediaStorageSOPInstanceUID,
            meta.MediaStorageSOPClassUID,
        )
        ds.Modality, ds.ImageType = "MR", ["ORIGINAL", "PRIMARY", "M", "ND"]
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 5.0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness = [1.8, 1.8], 5.0
        ds.Rows = ds.Columns = 128
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        img = (((yy - 64) ** 2 + (xx - 64) ** 2) < 50**2) * 800 + rng.integers(0, 50, (128, 128))
        ds.PixelData = img.astype(np.uint16).tobytes()
        for key, value in tags.items():
            setattr(ds, key, value)
        pydicom.dcmwrite(str(folder / f"{i}.dcm"), ds)  # type: ignore[misc]
    return uid


def test_open_scope_selects_only_open_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default scope: the T1w with unknown contrast is checked, the T2w is not."""
    import medmcp_seqcheck.tools.check_series_images as mod

    def _fail(_vol: Any) -> Any:
        raise RuntimeError("no models in this test")

    monkeypatch.setattr(mod, "_votes", _fail)
    _write_series(tmp_path, "t1", {**T1_SE, "SeriesDescription": "AX T1"})
    _write_series(tmp_path, "t2", {**T2_SE, "SeriesDescription": "AX T2"})
    res = check_series_images(tmp_path)
    assert res["summary"]["checked"] == 1
    (row,) = res["series"]
    assert row["header"]["weighting"] == "T1w"
    # The image step failed: the header label stands, contrast stays unknown and flagged.
    assert row["final"]["contrast"] == "unknown"
    assert row["needs_review"]
    assert any("image check failed" in r for r in row["review_reasons"])


def test_max_series_lists_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Series beyond max_series are reported as not checked."""
    import medmcp_seqcheck.tools.check_series_images as mod

    def _fail(_vol: Any) -> Any:
        raise RuntimeError("no models in this test")

    monkeypatch.setattr(mod, "_votes", _fail)
    _write_series(tmp_path, "a", {**T1_SE, "SeriesDescription": "T1 a"})
    _write_series(tmp_path, "b", {**T1_SE, "SeriesDescription": "T1 b", "SeriesNumber": "2"})
    res = check_series_images(tmp_path, scope="all", max_series=1)
    assert res["summary"]["checked"] == 1
    assert res["summary"]["not_checked"] == 1
    assert "not checked" in res["_render"]


def test_missing_directory_raises(tmp_path: Path) -> None:
    """A wrong path is an error, not an empty result."""
    with pytest.raises(ValueError, match="does not exist"):
        check_series_images(tmp_path / "nope")


@pytest.mark.skipif(
    not (hdseq_dir().is_dir() and dinov2_dir().is_dir()), reason="model weights not installed"
)
def test_models_run_on_a_series(tmp_path: Path) -> None:
    """With weights: both models answer and a slab (24 x 5 mm = 120 mm, 230 mm FOV) is whole."""
    _write_series(tmp_path, "t1", {**T1_SE, "SeriesDescription": "AX T1"})
    res = check_series_images(tmp_path)
    (row,) = res["series"]
    assert "image_error" not in row, row.get("image_error")
    assert row["dino"]["class"] in {"T1", "T1C", "T2", "FLAIR", "PD", "DWI", "ADC"}
    assert row["hdseqid"]["probability"] > 0
    assert row["final"]["weighting"] == "T1w"
