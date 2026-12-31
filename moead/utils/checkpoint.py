"""Checkpoint integrity and hashing utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import torch

# SHA256 of the official ResNet-34 DiffusionDrive NAVSIM checkpoint (88.1 PDMS)
OFFICIAL_DIFFUSIONDRIVE_SHA256 = (
    "008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b"
)


def file_sha256(path: str | Path) -> str:
    """Compute SHA256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def trajectory_sha256(trajectory: torch.Tensor | np.ndarray) -> str:
    """Compute SHA256 digest of a float32 trajectory array for parity verification."""
    if isinstance(trajectory, torch.Tensor):
        trajectory = trajectory.detach().float().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(trajectory, dtype=np.float32).tobytes()).hexdigest()
