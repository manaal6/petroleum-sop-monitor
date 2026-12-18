"""Turn visually reviewed draft boxes into crop files and YOLO prelabels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from gopetrol.config import load_classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    batch = Path(args.batch)
    out = Path(args.out)
    crops = out / "crops"
    yolo = out / "yolo_draft"
    for d in (crops, yolo):
        d.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((batch / "label_studio_tasks.json").read_text(encoding="utf-8"))
    classes = load_classes()
    name_to_id = {name: int(cid) for cid, name in classes.get("names", {}).items()}
    draft = json.loads(Path(args.labels).read_text(encoding="utf-8"))

    rows = []
    for i, item in enumerate(draft):
        matches = [
            t for t in tasks
            if t["data"]["video"] == item["video"]
            and abs(float(t["data"]["time_s"]) - float(item["time_s"])) <= 0.6
        ]
        if not matches:
            raise SystemExit(f"no frame for {item['video']} t={item['time_s']}")
        source = Path(matches[0]["data"]["image"])
        image = cv2.imread(str(source))
        if image is None:
            raise SystemExit(f"cannot read {source}")
        h, w = image.shape[:2]
        x1, y1, x2, y2 = item["box"]
        x1, x2 = max(0.0, x1), min(1.0, x2)
        y1, y2 = max(0.0, y1), min(1.0, y2)
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        pad_x, pad_y = int((px2 - px1) * 0.35), int((py2 - py1) * 0.35)
        cx1, cy1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
        cx2, cy2 = min(w, px2 + pad_x), min(h, py2 + pad_y)
        safe = f"{i + 1:02d}_{item['video']}_{item['time_s']:.1f}".replace(".", "p")
        crop_path = crops / f"{safe}.jpg"
        cv2.imwrite(str(crop_path), image[cy1:cy2, cx1:cx2], [cv2.IMWRITE_JPEG_QUALITY, 93])
        cid = name_to_id[item["label"]]
        bw, bh = x2 - x1, y2 - y1
        yolo_line = f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {bw:.6f} {bh:.6f}\n"
        (yolo / f"{safe}.txt").write_text(yolo_line, encoding="utf-8")
        rows.append({
            **item,
            "class_id": cid,
            "source_frame": str(source),
            "crop": str(crop_path),
            "crop_box_px": [cx1, cy1, cx2, cy2],
            "status": "draft_visual_review",
        })

    # contact sheet of draft crops
    tiles = []
    for row in rows:
        crop = cv2.imread(row["crop"])
        if crop is None:
            continue
        tile = np.full((150, 300, 3), 24, np.uint8)
        scale = min(300 / crop.shape[1], 126 / crop.shape[0])
        rw, rh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
        resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
        ox, oy = (300 - rw) // 2, 24 + (126 - rh) // 2
        tile[oy:oy + rh, ox:ox + rw] = resized
        cv2.putText(tile, f"{row['label']} {row['video']} {row['time_s']:.1f}s", (5, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    cols = 4
    rows_n = max(1, (len(tiles) + cols - 1) // cols)
    sheet = np.full((rows_n * 150, cols * 300, 3), 18, np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet[r * 150:(r + 1) * 150, c * 300:(c + 1) * 300] = tile
    cv2.imwrite(str(out / "draft_crops_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])

    summary = {
        "labels": len(rows),
        "by_class": {k: sum(1 for r in rows if r["label"] == k) for k in sorted({r["label"] for r in rows})},
        "status": "draft boxes estimated visually from grid previews; manual review required before training",
        "rows": rows,
    }
    (out / "draft_labels.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
