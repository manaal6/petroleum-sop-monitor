"""Split GSO-Net into uploadable Kaggle dataset parts using NTFS hardlinks.

The full dataset is 22.5 GB, above the practical single-upload/temp limits on
this machine. This script builds:

  runs/kaggle_parts/gso-net-train-a
  runs/kaggle_parts/gso-net-train-b
  runs/kaggle_parts/gso-net-val

Images and labels are hardlinked, so the parts consume almost no extra disk.
Upload them as three private Kaggle datasets, then mount all three in
`notebooks/train_kaggle_2xgpu.ipynb`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

DEFAULT_DATA = Path("data/raw/GSO-Net")
DEFAULT_OUT = Path("runs/kaggle_parts")
DEFAULT_SEED = 42


def kaggle_username() -> str:
    env_user = os.environ.get("KAGGLE_USERNAME")
    if env_user:
        return env_user
    creds = Path.home() / ".kaggle" / "kaggle.json"
    if creds.exists():
        return json.loads(creds.read_text(encoding="utf-8"))["username"]
    return "YOUR_KAGGLE_USERNAME"


def link_file(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError as exc:
        raise RuntimeError(
            f"Hardlink failed for {src}. Keep the parts on the same NTFS volume "
            f"as the source dataset; do not fall back to copying 22 GB."
        ) from exc


def find_image(root: Path, split: str, stem: str) -> Path:
    for suffix in (".jpg", ".png"):
        candidate = root / "images" / split / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image for {split}/{stem}")


def stage(labels: list[Path], root: Path, split: str, out_dir: Path) -> None:
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for label in labels:
        image = find_image(root, split, label.stem)
        link_file(label, lbl_dir / label.name)
        link_file(image, img_dir / image.name)


def write_metadata(out_dir: Path, username: str, title: str, slug: str) -> None:
    meta = {
        "title": title,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "CC-BY-NC-4.0"}],
        "description": (
            "Private GSO-Net training part for the Petroleum Station SOP Monitor SOP monitor. "
            "CC BY-NC 4.0 source; written commercial permission is held by the client. "
            "Do not redistribute."
        ),
    }
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def build_part(
    name: str,
    labels: list[Path],
    root: Path,
    split: str,
    out_root: Path,
    username: str,
    title: str,
) -> dict:
    out_dir = out_root / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    stage(labels, root, split, out_dir)
    write_metadata(out_dir, username, title, name)
    return {
        "name": name,
        "slug": f"{username}/{name}",
        "split": split,
        "images": len(labels),
        "path": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--username", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.data_root.resolve()
    out_root = args.out_root.resolve()
    username = args.username or kaggle_username()

    train_labels = sorted((root / "labels" / "train").glob("*.txt"))
    val_labels = sorted((root / "labels" / "val").glob("*.txt"))
    if not train_labels or not val_labels:
        raise SystemExit(f"Missing labels under {root}")

    rng = random.Random(args.seed)
    rng.shuffle(train_labels)
    half = len(train_labels) // 2
    train_a = sorted(train_labels[:half])
    train_b = sorted(train_labels[half:])

    print(f"source: {root}")
    print(f"train labels: {len(train_labels):,} -> {len(train_a):,} + {len(train_b):,}")
    print(f"val labels:   {len(val_labels):,}")
    print(f"username:     {username}")

    if args.dry_run:
        print("dry run: no files written")
        return

    out_root.mkdir(parents=True, exist_ok=True)
    parts = [
        build_part(
            "gso-net-train-a",
            train_a,
            root,
            "train",
            out_root,
            username,
            "GSO-Net Train A (15-state)",
        ),
        build_part(
            "gso-net-train-b",
            train_b,
            root,
            "train",
            out_root,
            username,
            "GSO-Net Train B (15-state)",
        ),
        build_part(
            "gso-net-val",
            val_labels,
            root,
            "val",
            out_root,
            username,
            "GSO-Net Val/Test (15-state)",
        ),
    ]

    manifest = {
        "source": str(root),
        "seed": args.seed,
        "parts": parts,
        "note": "Hardlinked parts; source dataset must remain on the same volume.",
    }
    (out_root / "PART_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\nparts built:")
    for part in parts:
        print(f"  {part['path']}  ({part['images']:,} images)")
    print("\nnext: upload each part with:")
    for part in parts:
        print(f"  kaggle datasets create -p \"{part['path']}\" -r zip")


if __name__ == "__main__":
    main()
