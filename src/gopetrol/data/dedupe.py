"""Near-duplicate frame removal using dHash + Hamming distance.

dHash is used instead of a perceptual-hash library so there is no extra
dependency and behaviour is fully testable.

Candidate search is banded (8 bands of 8 bits), not O(n^2). Two hashes within
Hamming distance <= 7 are guaranteed to share at least one band, so no true
near-duplicate is missed at the default threshold.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gopetrol.logging_utils import get_logger

log = get_logger("data.dedupe")

BANDS = 8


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


def _bands(value: int, hash_size: int) -> list[tuple[int, int]]:
    width = (hash_size * hash_size) // BANDS
    mask = (1 << width) - 1
    return [(i, (value >> (i * width)) & mask) for i in range(BANDS)]


def dedupe_images(
    paths: list[Path],
    threshold: int = 6,
    hash_size: int = 8,
) -> tuple[list[Path], list[Path]]:
    """Keep the first of any group closer than `threshold`; return (kept, dropped)."""
    if threshold >= BANDS:
        raise ValueError(f"threshold must be < {BANDS} for the banded search to be exact")

    kept: list[Path] = []
    dropped: list[Path] = []
    buckets: dict[tuple[int, int], list[int]] = {}

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            log.warning("unreadable image, dropped: %s", path)
            dropped.append(path)
            continue
        h = dhash(image, hash_size)
        candidates: set[int] = set()
        for band in _bands(h, hash_size):
            candidates.update(buckets.get(band, ()))
        if any(hamming(h, prev) <= threshold for prev in candidates):
            dropped.append(path)
            continue
        kept.append(path)
        for band in _bands(h, hash_size):
            buckets.setdefault(band, []).append(h)

    log.info("dedupe kept %d, dropped %d (threshold=%d)", len(kept), len(dropped), threshold)
    return kept, dropped
