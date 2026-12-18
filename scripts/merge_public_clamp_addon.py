"""Merge visually checked public clamp boxes into an 8-class YOLO add-on set."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

CLASS_NAMES = [
    "tanker",
    "person",
    "clamp_connected",
    "clamp_not_connected",
    "extinguisher_deployed",
    "extinguisher_carried",
    "discharge_connected",
    "discharge_disconnected",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--draft-labels",
        default=r"C:\Users\HP\gopetrol_data\external\public_pass\draft_rare_labels\draft_labels.json",
    )
    ap.add_argument("--out", default="data/processed/public_clamp_addon")
    args = ap.parse_args()

    data = json.loads(Path(args.draft_labels).read_text(encoding="utf-8"))
    out = Path(args.out)
    image_dir = out / "images" / "train"
    label_dir = out / "labels" / "train"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    manifest = []
    for index, row in enumerate(data["rows"], 1):
        cid = int(row["class_id"])
        name = row["label"]
        if CLASS_NAMES[cid] != name:
            raise SystemExit(f"class id mismatch: {cid} -> {CLASS_NAMES[cid]} vs {name}")
        if cid not in (2, 3):
            raise SystemExit(f"unexpected clamp class: {name}")
        source = Path(row["source_frame"])
        if not source.is_file():
            raise SystemExit(f"missing source frame: {source}")
        stem = f"pubclamp_{index:03d}_{row['video']}_{row['time_s']:.1f}".replace(".", "p")
        dst_image = image_dir / f"{stem}.jpg"
        if not dst_image.exists():
            shutil.copy2(source, dst_image)
        x1, y1, x2, y2 = (float(v) for v in row["box"])
        label = (
            f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
            f"{x2 - x1:.6f} {y2 - y1:.6f}\n"
        )
        (label_dir / f"{stem}.txt").write_text(label, encoding="utf-8")
        counts[name] += 1
        manifest.append({
            "stem": stem,
            "image": str(dst_image),
            "label": name,
            "class_id": cid,
            "video": row["video"],
            "time_s": row["time_s"],
            "box": [x1, y1, x2, y2],
            "note": row.get("note", ""),
            "status": "visually_checked_draft_boxes",
        })

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "images/train",
                "names": {i: name for i, name in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "out": str(out),
        "images": len(manifest),
        "boxes": dict(counts),
        "status": "visually adjusted grid-estimated boxes; review before relying on localization accuracy",
        "source": str(Path(args.draft_labels)),
        "items": manifest,
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
