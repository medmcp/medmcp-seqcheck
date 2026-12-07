# pyright: basic
"""HD-SEQ-ID preprocessing on signed images (phase, QSM)."""

import numpy as np

from medmcp_seqcheck.image.hdseq import cm_slice


def test_centre_slice_of_a_phase_image_stays_inside() -> None:
    """Phase values in [-pi, pi] summing near zero must not push the slice off the volume."""
    rng = np.random.default_rng(0)
    phase = rng.uniform(-np.pi, np.pi, (40, 40, 20))
    phase[:, :, :10] -= 0.5  # net negative mass at low slices
    assert 0 <= cm_slice(phase) < 20


def test_centre_slice_of_a_magnitude_image_is_unchanged() -> None:
    """Non-negative images keep the plain centre of mass."""
    vol = np.zeros((10, 10, 30))
    vol[:, :, 20:24] = 1.0
    assert cm_slice(vol) == 22  # 21.5 rounds to 22
    assert cm_slice(np.zeros((4, 4, 6))) == 3
