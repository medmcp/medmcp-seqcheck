"""Locate, verify and cache the model weights (loaded once per server process)."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from medmcp_seqcheck.image.dino import DinoClassifier
from medmcp_seqcheck.image.hdseq import HDSeqID

# Baked into the image by the Dockerfile; override for a local checkout.
WEIGHTS_DIR = Path(os.environ.get("MEDMCP_SEQCHECK_WEIGHTS", "/opt/medmcp-seqcheck"))


def hdseq_dir() -> Path:
    """HD-SEQ-ID fold weights (5 x .pth + SHA256SUMS)."""
    return WEIGHTS_DIR / "hdseqid"


def dinov2_dir() -> Path:
    """facebook/dinov2-small snapshot (config.json + model.safetensors)."""
    return WEIGHTS_DIR / "dinov2-small"


def head_dir() -> Path:
    """The stack's trained heads, shipped inside the package."""
    return Path(str(files("medmcp_seqcheck") / "model"))


def verify_hdseq(directory: Path) -> None:
    """Refuse weights whose SHA-256 differs from SHA256SUMS."""
    sums = directory / "SHA256SUMS"
    if not sums.exists():
        raise FileNotFoundError(f"missing {sums}")
    for line in sums.read_text().splitlines():
        digest, name = line.split()
        h = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if h != digest:
            raise RuntimeError(f"checksum mismatch for {name}")


@lru_cache(maxsize=1)
def load_models() -> tuple[DinoClassifier, HDSeqID]:
    """Both image models, loaded on first use."""
    verify_hdseq(hdseq_dir())
    return DinoClassifier(str(dinov2_dir()), str(head_dir())), HDSeqID(str(hdseq_dir()))
