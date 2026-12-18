from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_best_first.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("train_best_first", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_decode_label_bytes_falls_back_to_latin1() -> None:
    module = _load_script()

    text, encoding = module.decode_label_bytes(b"# caf\xe9\n8 0.5 0.5 0.1 0.1\n")

    assert encoding == "latin-1"
    assert "café" in text


def test_read_mapped_label_accepts_numbered_classes(tmp_path: Path) -> None:
    module = _load_script()
    label = tmp_path / "site_frame.txt"
    label.write_bytes(b"8 0.5 0.5 0.1 0.1\n9 0.4 0.4 0.2 0.2\n")

    lines, counts = module.read_mapped_label(label)

    assert lines == ["2 0.5 0.5 0.1 0.1", "3 0.4 0.4 0.2 0.2"]
    assert counts[2] == 1 and counts[3] == 1


def test_read_mapped_label_accepts_utf16_bom(tmp_path: Path) -> None:
    module = _load_script()
    label = tmp_path / "site_frame_utf16.txt"
    label.write_bytes("11 0.5 0.5 0.1 0.1\n".encode("utf-16"))

    lines, counts = module.read_mapped_label(label)

    assert lines == ["4 0.5 0.5 0.1 0.1"]
    assert counts[4] == 1


def test_read_mapped_label_skips_malformed_lines(tmp_path: Path) -> None:
    module = _load_script()
    label = tmp_path / "site_frame_bad.txt"
    label.write_bytes(b"not a label\n8 0.5 0.5 0.1\n8 0.5 0.5 0.1 0.1 extra\n8 0.5 0.5 0.1 0.1\n")

    lines, counts = module.read_mapped_label(label)

    assert lines == ["2 0.5 0.5 0.1 0.1"]
    assert counts[2] == 1


def test_find_images_skips_non_image_entries(tmp_path: Path) -> None:
    module = _load_script()
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    (tmp_path / "frame_001.jpg").write_bytes(b"\xff\xd8")
    (tmp_path / "frame_002.png").write_bytes(b"\x89PNG")

    images = module.find_images(tmp_path)

    assert set(images) == {"frame_001", "frame_002"}


def test_build_dataset_finds_images_in_any_layout(tmp_path: Path) -> None:
    module = _load_script()
    root = tmp_path / "raw"
    (root / "labels" / "train").mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"\xff\xd8")
    (root / "labels" / "train" / "a.txt").write_bytes(b"0 0.5 0.5 0.1 0.1\n")
    args = SimpleNamespace(
        raw=[str(root)],
        out=str(tmp_path / "out"),
        seed=0,
        limit_train=None,
        limit_val=None,
        limit_test=None,
        oversample_clamp=4,
        oversample_connected=1,
        oversample_carried=2,
        oversample_hose_disconnected=2,
        link_mode="copy",
    )

    data_yaml = module.build_dataset(args)

    assert data_yaml.exists()
    labels = (Path(args.out) / "labels" / "train").glob("*.txt")
    assert list(labels), "expected the paired label to be materialized"


def _clamp_args(**overrides) -> SimpleNamespace:
    base = dict(
        imgsz=1280,
        lr0=None,
        freeze=None,
        multi_scale=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        oversample_connected=1,
        oversample_clamp=4,
        name="yolo11m_gso_v4",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_clamp_focus_applies_preset() -> None:
    module = _load_script()
    args = _clamp_args()

    module.apply_clamp_focus(args)

    assert args.imgsz == 1536
    assert args.lr0 == 0.002
    assert args.freeze == 10
    assert args.multi_scale == 0.30
    assert args.copy_paste == 0.30
    assert args.close_mosaic == 15
    assert args.oversample_connected == 3
    assert args.oversample_clamp == 6
    assert args.name == "yolo11m_gso_v4_clamp"


def test_clamp_focus_respects_explicit_overrides() -> None:
    module = _load_script()
    args = _clamp_args(imgsz=960, lr0=0.01, freeze=0, name="custom")

    module.apply_clamp_focus(args)

    assert args.imgsz == 960
    assert args.lr0 == 0.01
    assert args.freeze == 0
    assert args.name == "custom"


def test_training_kwargs_includes_only_set_extras(tmp_path: Path) -> None:
    module = _load_script()
    base = dict(
        epochs=3,
        imgsz=1280,
        batch=8,
        workers=2,
        project="runs/x",
        name="y",
        resume=None,
        patience=5,
        seed=0,
        close_mosaic=10,
        lr0=None,
        freeze=None,
        multi_scale=0.0,
        copy_paste=0.0,
    )

    plain = module.training_kwargs(SimpleNamespace(**base), tmp_path / "data.yaml", "cpu")
    assert plain["imgsz"] == 1280
    assert "lr0" not in plain and "freeze" not in plain

    tuned = module.training_kwargs(
        SimpleNamespace(**{**base, "lr0": 0.002, "freeze": 10, "multi_scale": 0.3, "copy_paste": 0.3}),
        tmp_path / "data.yaml",
        "cpu",
    )
    assert tuned["lr0"] == 0.002
    assert tuned["freeze"] == 10
    assert tuned["multi_scale"] == 0.3
    assert tuned["copy_paste"] == 0.3


def test_fallback_plan_halves_batch_then_drops_gpu() -> None:
    module = _load_script()

    plan = module.fallback_plan([0, 1], 16)

    assert plan[0] == ([0, 1], 16)
    assert ([0, 1], 8) in plan
    assert ([0, 1], 4) in plan
    assert ([0, 1], 2) in plan
    assert (0, 16) in plan
    assert (0, 2) in plan
    assert all(batch >= 2 for _, batch in plan)


def test_fallback_plan_single_device_does_not_duplicate() -> None:
    module = _load_script()

    plan = module.fallback_plan(0, 8)

    assert plan[0] == (0, 8)
    assert (0, 4) in plan
    assert (0, 2) in plan
    assert len(plan) == len({(str(d), b) for d, b in plan})
