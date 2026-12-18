"""Build a tanker-ROI clamp dataset from GSO-Net train/val annotations.

At inference the plan is two-stage: detect the tanker, crop its region, then run a
dedicated clamp detector on the crop. This script creates that crop dataset and
never touches the locked test stations.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

DATA_RAW = Path("data/raw/GSO-Net")
DEFAULT_VAL_STATIONS = {"02", "09"}
TEST_STATIONS = {"35", "44", "48", "57", "62", "64"}
TANKER_IDS = {0, 1, 2, 3}
CLAMP_CLASSES = {8: 0, 9: 1, 10: 2}
CLAMP_NAMES = ["clamp_connected", "clamp_disconnected", "clamp_floating"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-raw", default=str(DATA_RAW))
    parser.add_argument("--out", default="data/processed/clamp_roi")
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--max-train-connected", type=int, default=12000)
    parser.add_argument("--max-train-negative", type=int, default=4000)
    parser.add_argument("--max-val-connected", type=int, default=3000)
    parser.add_argument("--max-val-negative", type=int, default=1000)
    parser.add_argument(
        "--val-stations",
        default=",".join(sorted(DEFAULT_VAL_STATIONS)),
        help="comma-separated site ids held out for early stopping",
    )
    parser.add_argument(
        "--include-gso-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add GSO val-split images from non-test, non-held-out stations to train",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="resize crops above this side; 0 keeps original resolution",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jpeg-quality", type=int, default=82)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="cap selected images per split; 0 writes the full split (smoke tests)",
    )
    parser.add_argument(
        "--report",
        default="docs/CLAMP_ROI_REPORT.json",
        help="path for the dataset report",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute the split and report without writing images",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip images/labels that already exist (default: on)",
    )
    return parser.parse_args()


def station_of(file_name: str) -> str:
    return Path(file_name).stem.split("_")[0]


def load_coco(root: Path, split: str) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    path = root / "annotations" / f"instances_{split}2017.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    images = {int(image["id"]): image for image in data["images"]}
    anns: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        anns[int(ann["image_id"])].append(ann)
    return images, anns


def image_candidates(
    images: dict[int, dict],
    anns: dict[int, list[dict]],
    stations: set[str] | None,
    source_split: str,
) -> Iterable[tuple[dict, dict, list[dict], str]]:
    for image_id, image in images.items():
        if stations is not None and station_of(image["file_name"]) not in stations:
            continue
        image_anns = anns.get(image_id, [])
        tankers = [a for a in image_anns if int(a["category_id"]) in TANKER_IDS]
        if not tankers:
            continue
        clamps = [a for a in image_anns if int(a["category_id"]) in CLAMP_CLASSES]
        tanker = max(tankers, key=lambda a: float(a["bbox"][2]) * float(a["bbox"][3]))
        yield image, tanker, clamps, source_split


def split_candidates(
    candidates: list[tuple[dict, dict, list[dict], str]],
    max_connected: int,
    max_negative: int,
    rng: random.Random,
) -> list[tuple[dict, dict, list[dict], str]]:
    rare = [
        c for c in candidates
        if c[2] and any(int(a["category_id"]) in {9, 10} for a in c[2])
    ]
    common = [
        c for c in candidates
        if c[2] and not any(int(a["category_id"]) in {9, 10} for a in c[2])
    ]
    negatives = [c for c in candidates if not c[2]]
    rng.shuffle(common)
    rng.shuffle(negatives)
    selected = rare + common[:max_connected] + negatives[:max_negative]
    rng.shuffle(selected)
    return selected


def crop_with_margin(
    image: dict,
    tanker: dict,
    clamps: list[dict],
    margin: float,
) -> tuple[int, int, int, int]:
    boxes = [tanker["bbox"], *(a["bbox"] for a in clamps)]
    x1 = min(float(b[0]) for b in boxes)
    y1 = min(float(b[1]) for b in boxes)
    x2 = max(float(b[0]) + float(b[2]) for b in boxes)
    y2 = max(float(b[1]) + float(b[3]) for b in boxes)
    pad = margin * max(x2 - x1, y2 - y1)
    width = int(image["width"])
    height = int(image["height"])
    return (
        max(0, int(x1 - pad)),
        max(0, int(y1 - pad)),
        min(width, int(x2 + pad + 0.5)),
        min(height, int(y2 + pad + 0.5)),
    )


def clip_label(
    bbox: list[float],
    crop: tuple[int, int, int, int],
) -> tuple[float, float, float, float] | None:
    x, y, w, h = (float(v) for v in bbox)
    cx1, cy1, cx2, cy2 = crop
    x1, y1 = max(x, cx1), max(y, cy1)
    x2, y2 = min(x + w, cx2), min(y + h, cy2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop_w, crop_h = cx2 - cx1, cy2 - cy1
    return (
        ((x1 + x2) / 2.0 - cx1) / crop_w,
        ((y1 + y2) / 2.0 - cy1) / crop_h,
        (x2 - x1) / crop_w,
        (y2 - y1) / crop_h,
    )


def write_split(
    split: str,
    selected: list[tuple[dict, dict, list[dict], str]],
    root: Path,
    out: Path,
    margin: float,
    quality: int,
    max_side: int,
    resume: bool = True,
) -> dict[str, Any]:
    image_dir = out / "images" / split
    label_dir = out / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    written = 0
    skipped = 0
    existing = 0
    started = time.time()
    total = len(selected)
    for index, (image, tanker, clamps, source_split) in enumerate(selected, start=1):
        stem = Path(image["file_name"]).stem
        target_image = image_dir / f"{stem}.jpg"
        target_label = label_dir / f"{stem}.txt"
        if resume and target_image.is_file() and target_label.is_file():
            existing += 1
            if index % 500 == 0:
                print(
                    f"{split}: {index}/{total} processed, {existing} existing, "
                    f"{written} written, {skipped} skipped",
                    flush=True,
                )
            continue

        source = root / "images" / source_split / image["file_name"]
        if not source.is_file():
            skipped += 1
            continue
        crop = crop_with_margin(image, tanker, clamps, margin)
        if crop[2] - crop[0] < 16 or crop[3] - crop[1] < 16:
            skipped += 1
            continue

        labels: list[str] = []
        for ann in clamps:
            box = clip_label(ann["bbox"], crop)
            if box is None:
                continue
            class_id = CLAMP_CLASSES[int(ann["category_id"])]
            counts[CLAMP_NAMES[class_id]] += 1
            labels.append(
                f"{class_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"
            )

        with Image.open(source) as img:
            crop_img = img.convert("RGB").crop(crop)
            if max_side and max(crop_img.size) > max_side:
                crop_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            crop_img.save(target_image, quality=quality, optimize=True)
        target_label.write_text(
            "\n".join(labels) + ("\n" if labels else ""),
            encoding="utf-8",
        )
        written += 1
        counts["images"] += 1
        counts["negatives"] += 0 if labels else 1
        if index % 500 == 0:
            elapsed = max(time.time() - started, 1e-6)
            rate = (written + existing) / elapsed
            print(
                f"{split}: {index}/{total} processed, {existing} existing, "
                f"{written} written, {skipped} skipped, {rate:.1f} img/s",
                flush=True,
            )

    disk_counts: Counter[str] = Counter()
    total_images = 0
    for image_path in image_dir.glob("*.jpg"):
        total_images += 1
        label_path = label_dir / f"{image_path.stem}.txt"
        lines = (
            [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if label_path.is_file()
            else []
        )
        if not lines:
            disk_counts["negatives"] += 1
            continue
        for line in lines:
            disk_counts[CLAMP_NAMES[int(line.split()[0])]] += 1

    return {
        "split": split,
        "images": total_images,
        "written_this_run": written,
        "existing": existing,
        "skipped": skipped,
        "class_counts": dict(disk_counts),
    }


def count_selected(
    selected: list[tuple[dict, dict, list[dict], str]],
    margin: float,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for image, tanker, clamps, _source_split in selected:
        crop = crop_with_margin(image, tanker, clamps, margin)
        if crop[2] - crop[0] < 16 or crop[3] - crop[1] < 16:
            continue
        labels = 0
        for ann in clamps:
            if clip_label(ann["bbox"], crop) is None:
                continue
            class_id = CLAMP_CLASSES[int(ann["category_id"])]
            counts[CLAMP_NAMES[class_id]] += 1
            labels += 1
        counts["images"] += 1
        counts["negatives"] += 0 if labels else 1
    return dict(counts)


def main() -> int:
    args = parse_args()
    root = Path(args.data_raw)
    out = Path(args.out)
    rng = random.Random(args.seed)

    val_stations = {
        station.strip() for station in args.val_stations.split(",") if station.strip()
    }
    overlap = val_stations & TEST_STATIONS
    if overlap:
        raise ValueError(f"held-out val stations overlap locked test: {sorted(overlap)}")

    train_images, train_anns = load_coco(root, "train")
    val_images, val_anns = load_coco(root, "val")
    all_stations = {
        station_of(image["file_name"])
        for images in (train_images, val_images)
        for image in images.values()
    }
    train_stations = all_stations - TEST_STATIONS - val_stations

    train_candidates = list(
        image_candidates(train_images, train_anns, train_stations, "train")
    )
    if args.include_gso_val:
        train_candidates += list(
            image_candidates(val_images, val_anns, train_stations, "val")
        )
    val_candidates = list(
        image_candidates(val_images, val_anns, val_stations, "val")
    )

    report: dict[str, Any] = {
        "source": str(root),
        "split_policy": {
            "train": "all non-test stations; GSO train + val images",
            "train_stations": sorted(train_stations),
            "val_stations": sorted(val_stations),
            "test_excluded": sorted(TEST_STATIONS),
            "include_gso_val": args.include_gso_val,
        },
        "margin": args.margin,
        "max_side": args.max_side,
        "jpeg_quality": args.jpeg_quality,
        "splits": {},
    }

    selected_train = split_candidates(
        train_candidates, args.max_train_connected, args.max_train_negative, rng
    )
    selected_val = split_candidates(
        val_candidates, args.max_val_connected, args.max_val_negative, rng
    )
    if args.limit > 0:
        selected_train = selected_train[: args.limit]
        selected_val = selected_val[: args.limit]
    for split, selected, candidates in (
        ("train", selected_train, train_candidates),
        ("val", selected_val, val_candidates),
    ):
        if args.dry_run:
            result = {
                "split": split,
                "images": 0,
                "skipped": 0,
                "class_counts": count_selected(selected, args.margin),
                "dry_run": True,
            }
        else:
            result = write_split(
                split,
                selected,
                root,
                out,
                args.margin,
                args.jpeg_quality,
                args.max_side,
                args.resume,
            )
        result["candidates"] = len(candidates)
        result["selected"] = len(selected)
        report["splits"][split] = result
        print(
            f"{split}: candidates={len(candidates)} selected={len(selected)} "
            f"written={result['images']} skipped={result['skipped']} "
            f"classes={result['class_counts']}"
        )

    report["dry_run"] = args.dry_run
    if args.dry_run:
        report["dataset_yaml"] = None
    else:
        dataset_yaml = out / "dataset.yaml"
        dataset_yaml.write_text(
            "\n".join(
                [
                    f"path: {out.resolve().as_posix()}",
                    "train: images/train",
                    "val: images/val",
                    "names:",
                    *(f"  {i}: {name}" for i, name in enumerate(CLAMP_NAMES)),
                    "",
                ]
            ),
            encoding="utf-8",
        )
        report["dataset_yaml"] = str(dataset_yaml)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
