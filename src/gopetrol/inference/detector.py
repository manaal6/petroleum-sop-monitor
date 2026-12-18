"""Detector adapters.

The pipeline depends on this small interface, not on Ultralytics. That keeps the
whole product runnable and testable on a CPU laptop with no weights, and lets a
Colab/GPU server drop in the real model without touching anything else.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class RawDetection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class Detector(Protocol):
    names: Mapping[int, str]

    def predict(self, frame: np.ndarray, frame_index: int) -> list[RawDetection]: ...


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Return start coordinates covering `length` with overlapping tiles."""
    if tile <= 0 or tile >= length:
        return [0]
    overlap = min(max(float(overlap), 0.0), 0.9)
    step = max(1, int(round(tile * (1.0 - overlap))))
    origins = list(range(0, length - tile + 1, step))
    if not origins or origins[-1] != length - tile:
        origins.append(length - tile)
    return sorted(set(origins))


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Small dependency-free NMS for merged tile detections."""
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = (boxes[:, i] for i in range(4))
    areas = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(xx2 - xx1, 0.0) * np.maximum(yy2 - yy1, 0.0)
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return keep


def _parse_detections(items: Sequence[Any], where: str) -> list[RawDetection]:
    out: list[RawDetection] = []
    for item in items:
        try:
            label = str(item["label"])
            conf = float(item.get("confidence", item.get("conf", 1.0)))
            box = tuple(float(v) for v in item["box"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{where}: bad detection {item!r}") from exc
        if len(box) != 4:
            raise ValueError(f"{where}: box needs 4 values, got {box!r}")
        out.append(RawDetection(label=label, confidence=conf, box=box))  # type: ignore[arg-type]
    return out


class ScriptedDetector:
    """Replays detections from JSON: {"frames": {"0": [...], "5": [...]}}.

    Used for pipeline tests and for verifying the product end to end before a
    trained model exists. It is not a model and must never be reported as one.
    """

    def __init__(self, path: str | Path, allowed_labels: set[str] | None = None) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        frames = raw.get("frames", raw) if isinstance(raw, dict) else raw
        if isinstance(frames, list):
            frames = {str(i): item for i, item in enumerate(frames)}
        if not isinstance(frames, dict):
            raise ValueError("scripted detections must be a mapping or a list")
        self._frames: dict[int, list[RawDetection]] = {}
        for key, items in frames.items():
            dets = _parse_detections(items, f"frame {key}")
            if allowed_labels is not None:
                unknown = {d.label for d in dets} - allowed_labels
                if unknown:
                    raise ValueError(f"frame {key}: unknown labels {sorted(unknown)}")
            self._frames[int(key)] = dets
        self.names: dict[int, str] = {}

    def predict(self, frame: np.ndarray, frame_index: int) -> list[RawDetection]:
        return list(self._frames.get(frame_index, ()))


def letterbox_frame(
    frame: np.ndarray, imgsz: int
) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect preserved and pad to a square imgsz input."""
    import cv2

    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError("empty frame")
    scale = min(imgsz / width, imgsz / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def postprocess_yolo(
    raw: np.ndarray,
    names: Mapping[int, str],
    frame_width: int,
    frame_height: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf: float = 0.30,
    iou: float = 0.50,
    allowed_labels: set[str] | None = None,
) -> list[RawDetection]:
    """Decode Ultralytics YOLO detection output (1, 4+nc, N) or (C, N)."""
    pred = np.asarray(raw, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    nc = len(names)
    if pred.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape: {pred.shape}")
    if pred.shape[0] != 4 + nc and pred.shape[1] == 4 + nc:
        pred = pred.T
    elif pred.shape[0] != 4 + nc:
        raise ValueError(f"YOLO output channels {pred.shape[0]} do not match {nc} classes")
    if pred.shape[1] == 0:
        return []
    xywh = pred[:4].T
    class_scores = pred[4:].T
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]
    keep_score = scores >= conf
    if not keep_score.any():
        return []
    xywh = xywh[keep_score]
    class_ids = class_ids[keep_score]
    scores = scores[keep_score]
    half_w = xywh[:, 2] / 2.0
    half_h = xywh[:, 3] / 2.0
    boxes = np.stack(
        [
            (xywh[:, 0] - half_w - pad_x) / scale,
            (xywh[:, 1] - half_h - pad_y) / scale,
            (xywh[:, 0] + half_w - pad_x) / scale,
            (xywh[:, 1] + half_h - pad_y) / scale,
        ],
        axis=1,
    )
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0.0, float(frame_width))
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0.0, float(frame_height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    class_ids = class_ids[valid]
    scores = scores[valid]
    out: list[RawDetection] = []
    for cls in np.unique(class_ids):
        idx = np.flatnonzero(class_ids == cls)
        for local in nms(boxes[idx], scores[idx], iou):
            i = int(idx[local])
            label = names.get(int(cls), str(int(cls)))
            if allowed_labels is not None and label not in allowed_labels:
                continue
            out.append(
                RawDetection(
                    label=label,
                    confidence=float(scores[i]),
                    box=tuple(float(v) for v in boxes[i]),  # type: ignore[arg-type]
                )
            )
    out.sort(key=lambda item: item.confidence, reverse=True)
    return out


class OnnxDetector:
    """CPU-optimised YOLO detector using ONNX Runtime when weights are exported."""

    def __init__(
        self,
        weights: str | Path,
        names: Mapping[int, str],
        imgsz: int = 960,
        conf: float = 0.30,
        iou: float = 0.50,
        allowed_labels: set[str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = max(1, int(os.environ.get("GOPETROL_ONNX_THREADS", "1")))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(weights),
            sess_options=options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.names = {int(k): str(v) for k, v in names.items()}
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.allowed_labels = allowed_labels

    def predict(self, frame: np.ndarray, frame_index: int) -> list[RawDetection]:
        height, width = frame.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox_frame(frame, self.imgsz)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0]
        return postprocess_yolo(
            output,
            self.names,
            width,
            height,
            scale,
            pad_x,
            pad_y,
            conf=self.conf,
            iou=self.iou,
            allowed_labels=self.allowed_labels,
        )


class UltralyticsDetector:
    """Real YOLO detector. Imported lazily so CPU-only dev does not need it."""

    def __init__(
        self,
        weights: str | Path,
        imgsz: int = 960,
        conf: float = 0.30,
        iou: float = 0.50,
        device: str = "cpu",
        half: bool = False,
        allowed_labels: set[str] | None = None,
        tile_size: int | None = None,
        tile_overlap: float = 0.2,
    ) -> None:
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model = YOLO(str(weights))
        names = getattr(self.model, "names", {})
        if isinstance(names, Mapping):
            self.names = {int(k): str(v) for k, v in names.items()}
        else:
            self.names = {i: str(v) for i, v in enumerate(names)}
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self.half = bool(half)
        self.allowed_labels = allowed_labels
        self.tile_size = int(tile_size) if tile_size else None
        self.tile_overlap = float(tile_overlap)

    def _predict_arrays(
        self, source: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = self.model.predict(
            source=source,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        if not results:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)
        return (
            boxes.xyxy.detach().cpu().numpy(),
            boxes.conf.detach().cpu().numpy(),
            boxes.cls.detach().cpu().numpy().astype(int),
        )

    def predict(self, frame: np.ndarray, frame_index: int) -> list[RawDetection]:
        height, width = frame.shape[:2]
        tile = self.tile_size
        if not tile or tile <= 0 or (tile >= width and tile >= height):
            xyxy, confs, classes = self._predict_arrays(frame)
            return self._to_raw(xyxy, confs, classes)

        xs = tile_origins(width, tile, self.tile_overlap)
        ys = tile_origins(height, tile, self.tile_overlap)
        boxes_all: list[np.ndarray] = []
        scores_all: list[np.ndarray] = []
        classes_all: list[np.ndarray] = []
        for y0 in ys:
            for x0 in xs:
                crop = frame[y0 : min(y0 + tile, height), x0 : min(x0 + tile, width)]
                xyxy, confs, classes = self._predict_arrays(crop)
                if len(xyxy) == 0:
                    continue
                xyxy[:, [0, 2]] += x0
                xyxy[:, [1, 3]] += y0
                boxes_all.append(xyxy)
                scores_all.append(confs)
                classes_all.append(classes)

        if not boxes_all:
            return []
        xyxy = np.concatenate(boxes_all, axis=0)
        confs = np.concatenate(scores_all, axis=0)
        classes = np.concatenate(classes_all, axis=0)

        keep: list[int] = []
        for cls in np.unique(classes):
            idx = np.flatnonzero(classes == cls)
            for local in nms(xyxy[idx], confs[idx], self.iou):
                keep.append(int(idx[local]))
        order = np.argsort(confs[keep])[::-1]
        keep = [keep[i] for i in order]
        return self._to_raw(xyxy[keep], confs[keep], classes[keep])

    def _to_raw(
        self,
        xyxy: np.ndarray,
        confs: np.ndarray,
        classes: np.ndarray,
    ) -> list[RawDetection]:
        out: list[RawDetection] = []
        for (x1, y1, x2, y2), score, cls in zip(xyxy, confs, classes):
            label = self.names.get(int(cls), str(int(cls)))
            if self.allowed_labels is not None and label not in self.allowed_labels:
                continue
            out.append(
                RawDetection(
                    label=label,
                    confidence=float(score),
                    box=(float(x1), float(y1), float(x2), float(y2)),
                )
            )
        return out


def build_detector(
    kind: str,
    weights: str | Path | None = None,
    script: str | Path | None = None,
    allowed_labels: set[str] | None = None,
    **kwargs: Any,
) -> Detector:
    if kind == "scripted":
        if script is None:
            raise ValueError("scripted detector needs --script")
        return ScriptedDetector(script, allowed_labels=allowed_labels)
    if kind == "yolo":
        if weights is None:
            raise ValueError("yolo detector needs --weights")
        return UltralyticsDetector(weights, allowed_labels=allowed_labels, **kwargs)
    if kind == "onnx":
        if weights is None:
            raise ValueError("onnx detector needs --weights")
        names = kwargs.pop("names", None)
        if names is None:
            raise ValueError("onnx detector needs class names")
        return OnnxDetector(weights, names, allowed_labels=allowed_labels, **kwargs)
    raise ValueError(f"unknown detector kind: {kind}")
