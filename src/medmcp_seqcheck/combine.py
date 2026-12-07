"""Combine the DICOM header label with the two image models into one answer per series.

Rules (evaluated on open multi-site data, see README "Validation"):

Weighting: the header decides when its acquisition tags did; the image models only
cross-check. If the stack's DINO model disagrees with the header, the series is flagged.
If the header could not decide (``unknown``, e.g. NIfTI without a sidecar), the image
models decide: when DINO and a confident HD-SEQ-ID (p >= 0.8) name the same weighting it
is used without a flag (1,987/1,989 correct on held-out NIfTI); otherwise the DINO class
is used and flagged. A description-only header weighting is replaced by DINO and flagged,
except SWI and ``other`` (multi-echo GRE, QSM map, T2*w, ...): DINO has no class for them,
so the header label stays (flagged when it came from the description only) and DINO's
class is neither used nor reported as a disagreement.

Contrast (T1-weighted series only): a header ``yes`` stays ``yes`` (flagged if both
image models say ``no``). A header ``unknown`` becomes ``yes``/``no`` only when both image
models give the same confident answer on a whole-brain volume; otherwise it stays
``unknown`` and is flagged. Image models never vote outside whole-brain coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Vote = Literal["yes", "no"] | None

WHOLE_BRAIN_MIN_MM = 100.0
DINO_CONTRAST_THRESHOLDS = (0.2, 0.8)
HDSEQ_MIN_PROB = 0.8

# Image classes mapped onto the header's weighting vocabulary.
DINO_TO_WEIGHTING = {
    "T1": "T1w", "T1C": "T1w", "T2": "T2w", "FLAIR": "FLAIR", "PD": "PD", "DWI": "DWI",
    "ADC": "ADC",
}  # fmt: skip
HDSEQ_TO_WEIGHTING = {
    "T1": "T1w", "CT1": "T1w", "T2": "T2w", "FLAIR": "FLAIR", "ADC": "ADC", "SWI": "SWI",
    "Low-B-DWI": "DWI", "High-B-DWI": "DWI", "T2star-DSCrelated": "other",
}  # fmt: skip


@dataclass
class ImageVotes:
    """What the image models said about one series."""

    whole_brain: bool
    dino_class: str | None = None
    dino_p_contrast: float | None = None
    hdseq_class: str | None = None
    hdseq_prob: float | None = None

    def dino_contrast(self) -> Vote:
        """Confident DINO contrast call on a whole-brain T1-type series, else None."""
        if not self.whole_brain or self.dino_p_contrast is None:
            return None
        lo, hi = DINO_CONTRAST_THRESHOLDS
        if self.dino_p_contrast >= hi:
            return "yes"
        if self.dino_p_contrast <= lo:
            return "no"
        return None

    def hdseq_contrast(self) -> Vote:
        """Confident HD-SEQ-ID T1/CT1 call on a whole-brain series, else None."""
        if not self.whole_brain or self.hdseq_prob is None or self.hdseq_prob < HDSEQ_MIN_PROB:
            return None
        if self.hdseq_class == "CT1":
            return "yes"
        if self.hdseq_class == "T1":
            return "no"
        return None


@dataclass
class Decision:
    """Final labels with where they came from."""

    weighting: str
    weighting_from: str
    contrast: str
    contrast_from: str
    needs_review: bool
    review_reasons: list[str] = field(default_factory=lambda: [])


_HEADER_UNDECIDED = ("unknown",)
# Header weightings the DINO probe has no class for: it would always pick a wrong one.
OUTSIDE_DINO = ("SWI", "other")


def decide(
    header_weighting: str,
    header_contrast: str,
    header_weighting_from_description: bool,
    votes: ImageVotes,
) -> Decision:
    """Apply the rules in the module docstring to one series."""
    reasons: list[str] = []
    dino_w = DINO_TO_WEIGHTING.get(votes.dino_class or "")

    weighting, w_from = header_weighting, "header"
    hd_w = (
        HDSEQ_TO_WEIGHTING.get(votes.hdseq_class or "")
        if (votes.hdseq_prob or 0.0) >= HDSEQ_MIN_PROB
        else None
    )
    if header_weighting in OUTSIDE_DINO:
        if header_weighting_from_description:
            reasons.append(
                f"weighting {header_weighting} from the description only; the image model has "
                "no class for it"
            )
    elif header_weighting in _HEADER_UNDECIDED and dino_w and dino_w == hd_w:
        weighting, w_from = dino_w, "images (DINO and HD-SEQ-ID agree)"
    elif header_weighting in _HEADER_UNDECIDED or header_weighting_from_description:
        if dino_w:
            weighting, w_from = dino_w, "image (DINO)"
            reasons.append(f"weighting from the image model ({dino_w}); header could not decide")
    elif dino_w and dino_w != header_weighting:
        reasons.append(f"header says {header_weighting}, image model says {dino_w}")

    # Non-T1 series: the image models have no contrast class; the header answer stands.
    contrast, c_from = header_contrast, "header"
    if weighting == "T1w":
        d, h = votes.dino_contrast(), votes.hdseq_contrast()
        if header_contrast == "yes":
            contrast, c_from = "yes", "header"
            if d == "no" and h == "no":
                reasons.append("header says post-contrast, both image models say pre-contrast")
        elif d is not None and d == h:
            contrast, c_from = d, "images (DINO and HD-SEQ-ID agree)"
        else:
            contrast, c_from = "unknown", "—"
            if not votes.whole_brain:
                reasons.append("contrast unknown: not a whole-brain volume, images not used")
            elif d is None or h is None:
                reasons.append("contrast unknown: an image model is not confident")
            else:
                reasons.append(f"contrast unknown: image models disagree (DINO {d}, HD-SEQ-ID {h})")
    return Decision(weighting, w_from, contrast, c_from, bool(reasons), reasons)
