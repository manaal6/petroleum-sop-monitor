from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from gopetrol.data.dedupe import dedupe_images, dhash, hamming
from gopetrol.data.frames import extract_frames, probe_video
from gopetrol.data.remap import remap_labels
from gopetrol.data.split import assign, split_groups
from gopetrol.data.yolo import validate_label_file, write_dataset_yaml

NAMES = {0: "tanker", 1: "person", 2: "grounding_clamp"}


def _solid(value: int, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def _gradient(size: tuple[int, int] = (64, 64)) -> np.ndarray:
    row = np.linspace(0, 255, size[0], dtype=np.uint8)
    return cv2.cvtColor(np.tile(row, (size[1], 1)), cv2.COLOR_GRAY2BGR)


def test_dhash_identical_images_match() -> None:
    assert dhash(_solid(50)) == dhash(_solid(50))
    assert hamming(dhash(_solid(50)), dhash(_solid(50))) == 0


def test_dhash_different_images_differ() -> None:
    assert hamming(dhash(_solid(50)), dhash(_gradient())) > 2


def test_dedupe_drops_duplicate_and_keeps_distinct(tmp_path: Path) -> None:
    a, b, c = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    cv2.imwrite(str(a), _solid(50))
    cv2.imwrite(str(b), _solid(50))
    cv2.imwrite(str(c), _gradient())
    kept, dropped = dedupe_images([a, b, c], threshold=2)
    assert kept == [a, c]
    assert dropped == [b]


def test_dedupe_banded_search_finds_cross_band_near_duplicate(monkeypatch, tmp_path: Path) -> None:
    from gopetrol.data import dedupe as mod

    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), _solid(i * 10))
        paths.append(p)

    # hamming(h1, h2) == 2 with the differing bits in different bands
    hashes = iter([0x0000000000000000, 0x8000000000000001, 0xFFFFFFFFFFFFFFFF])
    monkeypatch.setattr(mod, "dhash", lambda img, hs=8: next(hashes))
    kept, dropped = mod.dedupe_images(paths, threshold=6)
    assert kept == [paths[0], paths[2]]
    assert dropped == [paths[1]]


def test_dedupe_rejects_threshold_beyond_band_guarantee(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="threshold"):
        dedupe_images([], threshold=8)


def test_remap_reports_everything_it_drops(tmp_path: Path) -> None:
    src = tmp_path / "labels.txt"
    src.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "1 0.4 0.4 0.1 0.1\n"
        "9 0.3 0.3 0.1 0.1\n"
        "5 0.3 0.3 0.1 0.1\n"
        "3 0.1\n",
        encoding="utf-8",
    )
    dst = tmp_path / "out" / "labels.txt"
    stats = remap_labels(
        src,
        dst,
        source_map={"0": "tanker", "1": "person", "9": None},
        target_names=NAMES,
    )
    assert stats.kept_lines == 2
    assert stats.dropped_explicit == 1
    assert stats.dropped_unmapped == 1
    assert stats.dropped_malformed == 1
    assert stats.unmapped == {"5": 1}
    assert stats.per_class == {"tanker": 1, "person": 1}
    assert dst.read_text(encoding="utf-8").splitlines()[0].startswith("0 ")


def test_remap_rejects_unknown_target(tmp_path: Path) -> None:
    src = tmp_path / "l.txt"
    src.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown class"):
        remap_labels(src, tmp_path / "o.txt", {"0": "spaceship"}, NAMES)


def test_split_is_group_safe_and_deterministic() -> None:
    groups = [f"site_{i}" for i in range(10)]
    first = split_groups(groups, val_ratio=0.2, seed=42)
    second = split_groups(groups, val_ratio=0.2, seed=42)
    assert first == second
    val = [g for g, s in first.items() if s == "val"]
    assert len(val) == 2
    assert set(val).isdisjoint({g for g, s in first.items() if s == "train"})


def test_assign_never_crosses_groups() -> None:
    mapping = {"a": "train", "b": "val"}
    out = assign([("a", "1.jpg"), ("a", "2.jpg"), ("b", "3.jpg")], mapping)
    assert out == {"train": ["1.jpg", "2.jpg"], "val": ["3.jpg"]}


def test_split_single_group_goes_to_train() -> None:
    assert split_groups(["only"], 0.2, 42) == {"only": "train"}


def test_validate_label_file_flags_problems(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    good.write_text("0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.05 0.05\n", encoding="utf-8")
    assert validate_label_file(good, num_classes=3) == []

    bad = tmp_path / "bad.txt"
    bad.write_text("7 0.5 0.5 0.2 0.2\n0 1.5 0.5 0.2 0.2\n0 0.5 0.5\n", encoding="utf-8")
    errors = validate_label_file(bad, num_classes=3)
    assert len(errors) == 3


def test_write_dataset_yaml_roundtrip(tmp_path: Path) -> None:
    out = write_dataset_yaml(tmp_path / "data.yaml", tmp_path, names=NAMES)
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["nc"] == 3
    assert doc["names"][0] == "tanker"
    assert doc["path"] == str(tmp_path)


def test_extract_frames_from_synthetic_video(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    for i in range(30):
        writer.write(_solid(i * 5, (64, 48)))
    writer.release()

    info = probe_video(video)
    assert info.fps == pytest.approx(10.0, rel=0.1)
    assert info.frame_count == 30

    out_dir = tmp_path / "frames"
    frames = extract_frames(video, out_dir, interval_s=1.0, max_width=32)
    assert len(frames) == 3
    img = cv2.imread(str(frames[0]))
    assert img.shape[1] == 32
