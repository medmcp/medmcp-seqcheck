"""Decision rules: header first, image models only as agreeing second opinion."""

import pytest

from medmcp_seqcheck.combine import ImageVotes, decide

BRAIN = {"whole_brain": True}


def _votes(dino: str = "T1", p: float | None = 0.5, hd: str = "T1", hp: float = 0.99, **kw: bool):
    return ImageVotes(
        whole_brain=kw.get("whole_brain", True),
        dino_class=dino,
        dino_p_contrast=p,
        hdseq_class=hd,
        hdseq_prob=hp,
    )


@pytest.mark.parametrize(
    ("p", "hd", "expected"),
    [
        (0.95, "CT1", "yes"),  # both say post
        (0.05, "T1", "no"),  # both say pre
        (0.95, "T1", "unknown"),  # disagree
        (0.5, "CT1", "unknown"),  # DINO not confident
    ],
)
def test_unknown_header_contrast_needs_both_models(p: float, hd: str, expected: str) -> None:
    """Images decide an unknown contrast only when both agree confidently."""
    d = decide("T1w", "unknown", False, _votes(p=p, hd=hd))
    assert d.contrast == expected
    assert d.needs_review is (expected == "unknown")


def test_hdseq_low_probability_does_not_vote() -> None:
    """HD-SEQ-ID under 0.8 mean probability is not confident."""
    d = decide("T1w", "unknown", False, _votes(p=0.95, hd="CT1", hp=0.6))
    assert d.contrast == "unknown"


def test_slab_never_gets_image_contrast() -> None:
    """Under 100 mm extent the image models do not vote on contrast."""
    d = decide("T1w", "unknown", False, _votes(p=0.99, hd="CT1", whole_brain=False))
    assert d.contrast == "unknown"
    assert any("whole-brain" in r for r in d.review_reasons)


def test_header_yes_stays_yes_but_conflict_is_flagged() -> None:
    """A header 'yes' is kept; both images saying 'no' raises a review."""
    d = decide("T1w", "yes", False, _votes(p=0.02, hd="T1"))
    assert (d.contrast, d.contrast_from) == ("yes", "header")
    assert d.needs_review


def test_weighting_conflict_flagged_but_header_kept() -> None:
    """Header weighting wins; a disagreeing image model only flags."""
    d = decide("T2w", "unknown", False, _votes(dino="FLAIR", p=None, hd="FLAIR"))
    assert d.weighting == "T2w"
    assert d.contrast == "unknown"
    assert d.contrast_from == "header"
    assert any("image model says FLAIR" in r for r in d.review_reasons)


def test_undecided_header_weighting_taken_from_image() -> None:
    """Header 'unknown' weighting, both models say T1: weighting and contrast from images."""
    d = decide("unknown", "unknown", False, _votes(dino="T1C", p=0.97, hd="CT1"))
    assert (d.weighting, d.weighting_from) == ("T1w", "images (DINO and HD-SEQ-ID agree)")
    assert d.contrast == "yes"
    assert not d.needs_review


def test_description_only_weighting_counts_as_undecided() -> None:
    """A header weighting read only from the description defers to the image."""
    d = decide("T2w", "unknown", True, _votes(dino="FLAIR", p=None, hd="FLAIR"))
    assert d.weighting == "FLAIR"


@pytest.mark.parametrize(
    ("dino", "hd", "hp", "weighting", "flagged"),
    [
        ("T2", "T2", 0.95, "T2w", False),  # both agree, confident: no flag
        ("FLAIR", "T2", 0.95, "FLAIR", True),  # disagree: DINO's class, flagged
        ("T2", "T2", 0.6, "T2w", True),  # HD-SEQ-ID not confident: flagged
    ],
)
def test_unknown_header_weighting_from_images(
    dino: str, hd: str, hp: float, weighting: str, flagged: bool
) -> None:
    """No header (NIfTI without sidecar): agreeing image models set the weighting unflagged."""
    d = decide("unknown", "unknown", False, _votes(dino=dino, p=None, hd=hd, hp=hp))
    assert d.weighting == weighting
    assert d.needs_review is flagged


def test_description_only_weighting_stays_flagged() -> None:
    """A weighting read from the description alone is flagged even when the images agree."""
    d = decide("T2w", "unknown", True, _votes(dino="T2", p=None, hd="T2"))
    assert d.weighting == "T2w"
    assert d.needs_review


@pytest.mark.parametrize("weighting", ["SWI", "other"])
def test_header_outside_dino_classes_is_kept(weighting: str) -> None:
    """SWI / other (multi-echo GRE, QSM map): DINO has no such class and never replaces it."""
    d = decide(weighting, "unknown", True, _votes(dino="T1", p=0.1, hd="T1"))
    assert (d.weighting, d.weighting_from) == (weighting, "header")
    assert d.needs_review
    assert not any("image model says" in r for r in d.review_reasons)
    d = decide(weighting, "unknown", False, _votes(dino="T2", p=None, hd="SWI"))
    assert (d.weighting, d.needs_review) == (weighting, False)
