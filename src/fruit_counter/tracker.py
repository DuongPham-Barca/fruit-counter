"""Track detections across frames (ByteTrack-style) and count line crossings.

Per frame:
1. Every track predicts its box with a constant-velocity Kalman filter.
2. High-score detections are matched to all tracks with the Hungarian
   algorithm. The score of a pair is the larger IoU of the detection with the
   predicted box or with the last observed box, so fruit that stops or reverses
   suddenly is not lost. Matching ignores class labels, so a fruit whose predicted class
   flickers between frames keeps one ID.
3. Low-score detections are matched to tracks still unmatched that were seen in
   the previous frame, which keeps partly occluded fruit tracked (Zhang et al.,
   "ByteTrack", 2022).
4. Unmatched high-score detections start tentative tracks; a track is confirmed
   after ``min_hits`` consecutive matches and dropped after ``max_missing``
   frames without one.

Each track's class is a confidence-weighted vote over all its detections. A
confirmed track is counted once after its center crosses in the selected direction.
"""

from dataclasses import dataclass, field
from math import hypot, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .labels import CLASSES


@dataclass(frozen=True)
class Detection:
    label: str
    bbox: tuple[float, float, float, float]
    score: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox
        return ((left + right) / 2, (top + bottom) / 2)


@dataclass(frozen=True)
class CountEvent:
    frame: int
    seconds: float
    track_id: int
    label: str


class KalmanBoxFilter:
    """Constant-velocity Kalman filter over (cx, cy, w, h) and their velocities."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        cx, cy, w, h = _xyxy_to_cxcywh(bbox)
        self.mean = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=float)
        scale = max(w, h)
        self.covariance = np.diag(
            np.square([scale / 10, scale / 10, scale / 10, scale / 10,
                       scale / 2, scale / 2, scale / 20, scale / 20])
        )
        self.transition = np.eye(8)
        self.transition[:4, 4:] = np.eye(4)
        self.observation = np.eye(4, 8)

    def _scale(self) -> float:
        return max(1.0, float(max(self.mean[2], self.mean[3])))

    def predict(self) -> None:
        scale = self._scale()
        noise = np.diag(np.square([scale / 20] * 4 + [scale / 40, scale / 40, scale / 160, scale / 160]))
        self.mean = self.transition @ self.mean
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)
        self.covariance = self.transition @ self.covariance @ self.transition.T + noise

    def update(self, bbox: tuple[float, float, float, float]) -> None:
        scale = self._scale()
        noise = np.diag(np.square([scale / 20] * 4))
        innovation = np.array(_xyxy_to_cxcywh(bbox)) - self.observation @ self.mean
        system = self.observation @ self.covariance @ self.observation.T + noise
        gain = self.covariance @ self.observation.T @ np.linalg.inv(system)
        self.mean = self.mean + gain @ innovation
        self.covariance = (np.eye(8) - gain @ self.observation) @ self.covariance

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.mean[:4]
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


@dataclass
class Track:
    id: int
    bbox: tuple[float, float, float, float]
    observed: tuple[float, float, float, float]
    armed: bool
    last_frame: int
    kalman: KalmanBoxFilter
    votes: dict[str, float] = field(default_factory=dict)
    hits: int = 1
    confirmed: bool = False
    counted: bool = False

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get)

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox
        return ((left + right) / 2, (top + bottom) / 2)

    def vote(self, detection: Detection) -> None:
        self.votes[detection.label] = self.votes.get(detection.label, 0.0) + detection.score


def _xyxy_to_cxcywh(bbox) -> tuple[float, float, float, float]:
    left, top, right, bottom = bbox
    return ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)


def iou_matrix(first: list, second: list) -> np.ndarray:
    if not first or not second:
        return np.zeros((len(first), len(second)))
    a = np.asarray(first, dtype=float)[:, None, :]
    b = np.asarray(second, dtype=float)[None, :, :]
    width = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    height = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    intersection = width * height
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def filter_detections(detections: list[Detection]) -> list[Detection]:
    """Suppress near-duplicates and boxes enclosing several distinct fruit."""
    if len(detections) < 2:
        return detections
    ranked = sorted(detections, key=lambda d: d.score, reverse=True)
    boxes = np.array([d.bbox for d in ranked], dtype=float)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    scores = np.array([d.score for d in ranked])
    bounds = [d.bbox for d in ranked]
    overlap = iou_matrix(bounds, bounds)
    # IoU alone misses a large group box containing several small fruit.
    inside = np.all(
        (centers[None, :, :] > boxes[:, None, :2]) & (centers[None, :, :] < boxes[:, None, 2:]), axis=2
    )
    children = inside & (areas[None, :] <= areas[:, None] * 0.35)
    children &= scores[None, :] >= 0.6
    suppressed = np.zeros(len(ranked), dtype=bool)
    for i in np.flatnonzero(children.sum(axis=1) >= 2):
        indices = np.flatnonzero(children[i])
        suppressed[i] = np.any(overlap[np.ix_(indices, indices)] < 0.1)
    result = []
    for i, detection in enumerate(ranked):
        if not suppressed[i]:
            result.append(detection)
            suppressed |= overlap[i] >= 0.35
    return result


def match(tracks: list[Track], detections: list[Detection], min_iou: float):
    """Hungarian assignment on 1 - IoU; pairs below ``min_iou`` are rejected."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))
    boxes = [d.bbox for d in detections]
    ious = np.maximum(
        iou_matrix([t.kalman.bbox for t in tracks], boxes),
        iou_matrix([t.observed for t in tracks], boxes),
    )
    cost = 1 - ious
    # This penalty makes assignment maximize the number of valid pairs before
    # minimizing IoU cost. Gating only afterwards can discard a valid pairing.
    cost[ious < min_iou] = max(cost.shape) + 1
    rows, columns = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, columns, strict=True) if ious[r, c] >= min_iou]
    matched_rows = {r for r, _ in pairs}
    matched_columns = {c for _, c in pairs}
    return (
        pairs,
        [r for r in range(len(tracks)) if r not in matched_rows],
        [c for c in range(len(detections)) if c not in matched_columns],
    )


Segment = tuple[float, float, float, float]


def validate_segment(segment: Segment) -> None:
    """Validate normalized endpoints before starting a video job."""
    if len(segment) != 4 or not all(0 <= v <= 1 for v in segment):
        raise ValueError("Expected two points within the video")
    x1, y1, x2, y2 = segment
    if hypot(x2 - x1, y2 - y1) < 0.02:
        raise ValueError("Segment is too short")


class LineCounter:
    def __init__(
        self,
        line_x: float | None = None,
        direction: str = "ltr",
        high_score: float = 0.5,
        low_score: float = 0.1,
        new_track_score: float = 0.6,
        min_iou: float = 0.2,
        min_hits: int = 2,
        max_missing: int = 30,
        labels: tuple[str, ...] = CLASSES,
        *,
        line_y: float | None = None,
        segment: Segment | None = None,
    ) -> None:
        self.segment = segment
        if direction == "custom":
            if segment is None or line_x is not None or line_y is not None:
                raise ValueError("custom requires a segment in pixels")
            x1, y1, x2, y2 = segment
            length = hypot(x2 - x1, y2 - y1)
            if not isfinite(length) or length == 0:
                raise ValueError("Invalid segment")
            # Image y increases downward. Left to right gives an upward normal.
            self.normal = ((y2 - y1) / length, (x1 - x2) / length)
            self.origin = (x1, y1)
        elif segment is not None or direction not in {"ltr", "rtl", "btt"}:
            raise ValueError("Invalid direction or segment")
        elif direction == "btt":
            if line_y is None or line_x is not None:
                raise ValueError("btt requires a horizontal line specified by line_y")
            self.axis = 1
            self.line_position = line_y
            self.origin = (0.0, line_y)
            self.normal = (0.0, -1.0)
        else:
            if line_x is None or line_y is not None:
                raise ValueError("ltr and rtl require a vertical line specified by line_x")
            self.axis = 0
            self.line_position = line_x
            self.origin = (line_x, 0.0)
            self.normal = (1.0 if direction == "ltr" else -1.0, 0.0)
        if not 0 <= low_score <= high_score <= new_track_score <= 1:
            raise ValueError("expected 0 <= low_score <= high_score <= new_track_score <= 1")
        self.direction = direction
        self.high_score = high_score
        self.low_score = low_score
        self.new_track_score = new_track_score
        self.min_iou = min_iou
        self.min_hits = min_hits
        self.max_missing = max_missing
        self.tracks: dict[int, Track] = {}
        self.visible_tracks: list[Track] = []
        self.peak_visible = 0
        self.peak_frame: int | None = None
        self.events: list[CountEvent] = []
        self.counts = dict.fromkeys(labels, 0)
        self._next_id = 1
        self._counted_tracks: dict[int, Track] = {}

    def _distance(self, center: tuple[float, float]) -> float:
        return (center[0] - self.origin[0]) * self.normal[0] + (center[1] - self.origin[1]) * self.normal[1]

    def _approaching(self, detection: Detection) -> bool:
        x1, y1, x2, y2 = detection.bbox
        extent = abs(self.normal[0]) * (x2 - x1) + abs(self.normal[1]) * (y2 - y1)
        return self._distance(detection.center) <= -max(1.0, extent * 0.05)

    def _apply(self, track: Track, detection: Detection, frame_index: int) -> None:
        if self._approaching(detection):
            track.armed = True
        elif self.segment and track.armed:
            # Test the actual intersection, even if smoothing delays the event.
            px, py, _, _ = _xyxy_to_cxcywh(track.observed)
            before, after = self._distance((px, py)), self._distance(detection.center)
            if before < 0 <= after:
                t = -before / (after - before)
                x = px + t * (detection.center[0] - px)
                y = py + t * (detection.center[1] - py)
                x1, y1, x2, y2 = self.segment
                along = (x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)
                track.armed = 0 <= along <= (x2 - x1) ** 2 + (y2 - y1) ** 2
        track.kalman.update(detection.bbox)
        track.bbox = track.kalman.bbox
        track.observed = detection.bbox
        track.last_frame = frame_index
        track.hits += 1
        track.vote(detection)
        if track.hits >= self.min_hits:
            track.confirmed = True

    def update(self, detections: list[Detection], frame_index: int, fps: float) -> list[CountEvent]:
        if fps <= 0:
            raise ValueError("fps must be positive")
        for track in self.tracks.values():
            track.kalman.predict()
            track.bbox = track.kalman.bbox

        high = [d for d in detections if d.score >= self.high_score]
        low = [d for d in detections if self.low_score <= d.score < self.high_score]
        tracks = list(self.tracks.values())

        pairs, unmatched_tracks, unmatched_high = match(tracks, high, self.min_iou)
        for row, column in pairs:
            self._apply(tracks[row], high[column], frame_index)

        recent = [tracks[r] for r in unmatched_tracks if tracks[r].last_frame == frame_index - 1]
        low_pairs, _, _ = match(recent, low, max(self.min_iou, 0.5))
        for row, column in low_pairs:
            self._apply(recent[row], low[column], frame_index)

        for column in unmatched_high:
            detection = high[column]
            if detection.score < self.new_track_score:
                continue
            track = Track(
                id=self._next_id,
                bbox=detection.bbox,
                observed=detection.bbox,
                armed=self._approaching(detection),
                last_frame=frame_index,
                kalman=KalmanBoxFilter(detection.bbox),
                confirmed=self.min_hits <= 1,
            )
            track.vote(detection)
            self.tracks[track.id] = track
            self._next_id += 1

        for track_id, track in list(self.tracks.items()):
            missing = frame_index - track.last_frame
            if missing > self.max_missing or (missing > 0 and not track.confirmed):
                del self.tracks[track_id]

        self.visible_tracks = [
            t for t in self.tracks.values() if t.confirmed and t.last_frame == frame_index
        ]
        if len(self.visible_tracks) > self.peak_visible:
            self.peak_visible = len(self.visible_tracks)
            self.peak_frame = frame_index

        new_events = []
        for track in self.visible_tracks:
            if track.counted:
                continue
            ox, oy, _, _ = _xyxy_to_cxcywh(track.observed)
            if track.armed and self._distance(track.center) >= 0 and self._distance((ox, oy)) >= 0:
                track.counted = True
                self._counted_tracks[track.id] = track
                event = CountEvent(frame_index, frame_index / fps, track.id, track.label)
                self.events.append(event)
                new_events.append(event)
                self.counts[track.label] = self.counts.get(track.label, 0) + 1
        return new_events

    def finalize(self) -> None:
        """Relabel past events with each track's final class vote."""
        final = {track_id: track.label for track_id, track in self._counted_tracks.items()}
        self.events = [
            CountEvent(e.frame, e.seconds, e.track_id, final.get(e.track_id, e.label))
            for e in self.events
        ]
        self.counts = dict.fromkeys(self.counts, 0)
        for event in self.events:
            self.counts[event.label] = self.counts.get(event.label, 0) + 1
