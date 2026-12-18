from __future__ import annotations

from gopetrol.inference.detector import RawDetection
from gopetrol.inference.tracker import IoUTracker, iou


def _det(label: str, box: tuple[float, float, float, float]) -> RawDetection:
    return RawDetection(label, 0.9, box)


def test_iou_basics() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_track_ids_are_stable_and_static_tanker_not_moving() -> None:
    tracker = IoUTracker()
    dets, moving = tracker.update([_det("tanker", (100, 100, 300, 300))], 0)
    assert dets[0].track_id == 1
    assert moving is False
    for i in range(1, 6):
        dets, moving = tracker.update([_det("tanker", (100, 100, 300, 300))], i)
        assert dets[0].track_id == 1
    assert moving is False


def test_tanker_displacement_marks_moving() -> None:
    tracker = IoUTracker(move_norm_threshold=0.05, move_window_frames=10)
    tracker.update([_det("tanker", (100, 100, 300, 300))], 0)
    dets, moving = tracker.update([_det("tanker", (130, 100, 330, 300))], 1)
    assert dets[0].track_id == 1
    assert moving is True


def test_fine_tanker_labels_share_one_coarse_track() -> None:
    tracker = IoUTracker()
    dets, _ = tracker.update([_det("tanker_stopped_true", (100, 100, 300, 300))], 0)
    assert dets[0].label == "tanker"
    assert dets[0].fine_label == "tanker_stopped_true"
    dets, moving = tracker.update([_det("tanker_moving_true", (130, 100, 330, 300))], 1)
    assert dets[0].label == "tanker"
    assert dets[0].fine_label == "tanker_moving_true"
    assert dets[0].track_id == 1
    assert moving is True


def test_different_labels_get_different_ids() -> None:
    tracker = IoUTracker()
    dets, _ = tracker.update(
        [_det("tanker", (0, 0, 100, 100)), _det("person", (0, 0, 100, 100))], 0
    )
    assert len({d.track_id for d in dets}) == 2
