"""Site/video-wise splitting.

Random frame splits leak: frames from the same camera appear on both sides and
metrics become fiction. Every split here is at the group (site or video) level.
"""

from __future__ import annotations

import random
from typing import Iterable

from gopetrol.logging_utils import get_logger

log = get_logger("data.split")

TRAIN = "train"
VAL = "val"


def split_groups(groups: Iterable[str], val_ratio: float = 0.2, seed: int = 42) -> dict[str, str]:
    """Deterministic group -> split mapping. A group is never split."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    unique = sorted(set(groups))
    if not unique:
        return {}
    if len(unique) == 1:
        log.warning("only one group; it goes to train and there is no validation set")
        return {unique[0]: TRAIN}

    rng = random.Random(seed)
    shuffled = unique[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    val_groups = set(shuffled[:n_val])
    return {g: (VAL if g in val_groups else TRAIN) for g in unique}


def assign(items: Iterable[tuple[str, str]], mapping: dict[str, str]) -> dict[str, list[str]]:
    """Map (group, item) pairs into {'train': [...], 'val': [...]}."""
    out: dict[str, list[str]] = {TRAIN: [], VAL: []}
    for group, item in items:
        split = mapping.get(group)
        if split is None:
            raise KeyError(f"group not in split mapping: {group}")
        out[split].append(item)
    return out
