from __future__ import annotations

import numpy as np
import pytest

from gopetrol.inference.detector import (
    nms,
    postprocess_yolo,
    tile_origins,
)


def test_tile_origins_covers_length_with_overlap() -> None:
    assert tile_origins(1920, 640, 0.2) == [0, 512, 1024, 1280]
    assert tile_origins(1080, 640, 0.2) == [0, 440]
    assert tile_origins(320, 640, 0.2) == [0]


def test_nms_keeps_highest_scoring_overlap() -> None:
    boxes = np.array(
        [
            [0, 0, 100, 100],
            [5, 5, 100, 100],
            [200, 200, 300, 300],
        ],
        dtype=float,
    )
    scores = np.array([0.6, 0.9, 0.5])
    keep = nms(boxes, scores, 0.5)
    assert keep == [1, 2]


def test_postprocess_yolo_decodes_letterboxed_output() -> None:
    names = {0: "tanker", 1: "person"}
    # channels: cx, cy, w, h, tanker, person; one anchor in a 640 box,
    # letterboxed from a 1280x720 frame with scale 640/1280=0.5 and pad_y=140.
    pred = np.zeros((1, 6, 2), dtype=np.float32)
    pred[0, :, 0] = [320.0, 320.0, 100.0, 80.0, 0.1, 0.9]
    pred[0, :, 1] = [320.0, 320.0, 100.0, 80.0, 0.8, 0.2]
    dets = postprocess_yolo(
        pred,
        names,
        frame_width=1280,
        frame_height=720,
        scale=0.5,
        pad_x=0,
        pad_y=140,
        conf=0.3,
        iou=0.5,
    )
    assert len(dets) == 2
    first = dets[0]
    assert first.label == "person"
    assert first.confidence == pytest.approx(0.9)
    assert first.box == pytest.approx((540.0, 280.0, 740.0, 440.0))
    assert postprocess_yolo(pred, names, 1280, 720, 0.5, 0, 140, conf=0.95) == []
