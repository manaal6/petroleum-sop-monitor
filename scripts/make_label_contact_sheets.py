"""Build timestamped contact sheets from the public-pass label batch."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--tile-w", type=int, default=480)
    ap.add_argument("--tile-h", type=int, default=270)
    args = ap.parse_args()

    batch = Path(args.batch)
    tasks = json.loads((batch / "label_studio_tasks.json").read_text(encoding="utf-8"))
    by_video: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        data = task["data"]
        by_video[data["video"]].append({
            "image": data["image"],
            "video": data["video"],
            "time_s": data["time_s"],
        })

    out = batch / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    per_sheet = args.cols * args.rows
    for video, items in sorted(by_video.items()):
        items = sorted(items, key=lambda r: r["time_s"])
        for part in range(0, len(items), per_sheet):
            chunk = items[part:part + per_sheet]
            sheet = np.full((args.rows * args.tile_h, args.cols * args.tile_w, 3), 24, np.uint8)
            cells = []
            for i, item in enumerate(chunk):
                image = cv2.imread(item["image"])
                if image is None:
                    continue
                tile = cv2.resize(image, (args.tile_w, args.tile_h), interpolation=cv2.INTER_AREA)
                r, c = divmod(i, args.cols)
                y0, x0 = r * args.tile_h, c * args.tile_w
                sheet[y0:y0 + args.tile_h, x0:x0 + args.tile_w] = tile
                label = f"{video}  t={item['time_s']:.1f}s"
                cv2.rectangle(sheet, (x0, y0), (x0 + args.tile_w, y0 + 24), (18, 18, 18), -1)
                cv2.putText(sheet, label[:70], (x0 + 6, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
                cv2.rectangle(sheet, (x0, y0), (x0 + args.tile_w - 1, y0 + args.tile_h - 1), (75, 75, 75), 1)
                cells.append({"cell": i, "image": item["image"], "time_s": item["time_s"]})
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in video)[:48]
            name = f"{safe}_{part // per_sheet + 1:02d}.jpg"
            path = out / name
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            index.append({"sheet": name, "video": video, "cells": cells})
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"sheets={len(index)} videos={len(by_video)} out={out}")


if __name__ == "__main__":
    main()
