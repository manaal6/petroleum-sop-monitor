"""A small IoU tracker.

Plan v2 calls for ByteTrack. This tracker has the same job (stable ids, tanker
displacement) with zero dependencies, so the pipeline runs offline. Swapping in
Ultralytics ByteTrack later only changes this module.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

from gopetrol.inference.detector import RawDetection
from gopetrol.rules.labels import coarse_label
from gopetrol.rules.types import Detection

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


@dataclass
class _Track:
    track_id: int
    label: str
    box: Box
    last_index: int
    centers: deque = field(default_factory=lambda: deque(maxlen=64))
    widths: deque = field(default_factory=lambda: deque(maxlen=64))


class IoUTracker:
    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age_frames: int = 30,
        move_norm_threshold: float = 0.05,
        move_window_frames: int = 30,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age_frames = int(max_age_frames)
        self.move_norm_threshold = float(move_norm_threshold)
        self.move_window_frames = int(move_window_frames)
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def _new_track(self, det: RawDetection, index: int) -> _Track:
        track = _Track(self._next_id, coarse_label(det.label), det.box, index)
        self._next_id += 1
        self._remember(track, det.box, index)
        return track

    def _remember(self, track: _Track, box: Box, index: int) -> None:
        track.box = box
        track.last_index = index
        track.centers.append((index, _center(box)))
        track.widths.append(max(1.0, box[2] - box[0]))

    def update(self, detections: Iterable[RawDetection], index: int) -> tuple[list[Detection], bool]:
        dets = list(detections)
        matched: dict[int, int] = {}  # detection index -> track id
        free = set(self._tracks)

        for di, det in enumerate(dets):
            best_id, best_iou = None, self.iou_threshold
            label = coarse_label(det.label)
            for tid in free:
                track = self._tracks[tid]
                if track.label != label:
                    continue
                score = iou(det.box, track.box)
                if score >= best_iou:
                    best_id, best_iou = tid, score
            if best_id is not None:
                matched[di] = best_id
                free.discard(best_id)

        out: list[Detection] = []
        for di, det in enumerate(dets):
            tid = matched.get(di)
            if tid is None:
                track = self._new_track(det, index)
                self._tracks[track.track_id] = track
                tid = track.track_id
            else:
                self._remember(self._tracks[tid], det.box, index)
            out.append(
                Detection(
                    coarse_label(det.label),
                    det.confidence,
                    det.box,
                    track_id=tid,
                    fine_label=det.label,
                )
            )

        for tid in list(self._tracks):
            if index - self._tracks[tid].last_index > self.max_age_frames:
                del self._tracks[tid]

        return out, self._tanker_moving(index)

    def _tanker_moving(self, index: int) -> bool:
        for track in self._tracks.values():
            if track.label != "tanker" or len(track.centers) < 2:
                continue
            window = [(i, c) for i, c in track.centers if index - i <= self.move_window_frames]
            if len(window) < 2:
                continue
            (_, (x0, y0)), (_, (x1, y1)) = window[0], window[-1]
            width = max(track.widths) if track.widths else 1.0
            if ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / width > self.move_norm_threshold:
                return True
        return False
