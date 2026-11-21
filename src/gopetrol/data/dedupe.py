"""Near-duplicate frame removal using dHash + Hamming distance.

dHash is used instead of a perceptual-hash library so there is no extra
dependency and behaviour is fully testable.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gopetrol.logging_utils import get_logger

log = get_logger("data.dedupe")


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """64-bit difference hash of a BGR or grayscale image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def dedupe_images(
    paths: list[Path],
    threshold: int = 6,
    hash_size: int = 8,
) -> tuple[list[Path], list[Path]]:
    """Keep the first of any group closer than `threshold`; return (kept, dropped)."""
    kept: list[Path] = []
    dropped: list[Path] = []
    hashes: list[int] = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            log.warning("unreadable image, dropped: %s", path)
            dropped.append(path)
            continue
        h = dhash(image, hash_size)
        if any(hamming(h, prev) <= threshold for prev in hashes):
            dropped.append(path)
        else:
            kept.append(path)
            hashes.append(h)
    log.info("dedupe kept %d, dropped %d (threshold=%d)", len(kept), len(dropped), threshold)
    return kept, dropped
