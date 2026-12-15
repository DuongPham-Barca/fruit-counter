import unittest

from fruit_counter.labels import CLASSES
from fruit_counter.tracker import (
    Detection,
    KalmanBoxFilter,
    LineCounter,
    Track,
    filter_detections,
    iou_matrix,
    match,
)


def at(x: float, label: str = "orange", score: float = 0.9, y: float = 15) -> Detection:
    return Detection(label, (x - 10, y - 10, x + 10, y + 10), score)


def run(counter: LineCounter, frames: list[list[Detection]]) -> LineCounter:
    for index, detections in enumerate(frames):
        counter.update(detections, index, fps=10)
    counter.finalize()
    return counter


class LineCounterTests(unittest.TestCase):
    def test_diagonal_counts_only_between_endpoints_in_arrow_direction(self):
        segment = (20, 20, 80, 80)
        frames = [[at(50, y=y)] for y in [65, 59, 53, 47, 41, 47, 53, 59, 53, 47, 41]]
        counter = run(LineCounter(direction="custom", segment=segment), frames)
        self.assertEqual(len(counter.events), 1)
        reverse = LineCounter(direction="custom", segment=(80, 80, 20, 20))
        self.assertEqual(run(reverse, frames[:5]).events, [])
        outside = [[at(100, y=y)] for y in [115, 109, 103, 97, 91]]
        outside.extend([[at(x, y=91)] for x in (94, 88, 82, 76)])
        self.assertEqual(run(LineCounter(direction="custom", segment=segment), outside).events, [])

    def test_crossing_extension_cannot_count_later_on_same_side(self):
        path = [(65, 60), (65, 54), (65, 48), (60, 44), (54, 44), (48, 44)]
        counter = LineCounter(direction="custom", segment=(10, 50, 55, 50))
        self.assertEqual(run(counter, [[at(x, y=y)] for x, y in path]).events, [])
        with self.assertRaises(ValueError):
            LineCounter(direction="custom", segment=(50, 50, 50, 50))

    def test_group_box_and_duplicate_do_not_add_crossings(self):
        counter = LineCounter(line_y=50, direction="btt")
        for i, y in enumerate([65, 59, 53, 47, 41]):
            left = at(20, y=y)
            right = at(44, y=y)
            duplicate = at(23, score=0.65, y=y)
            group = Detection("banana", (5, y - 18, 60, y + 18), 0.95)
            filtered = filter_detections([left, group, duplicate, right])
            self.assertEqual(filtered, [left, right])
            counter.update(filtered, i, 30)
        self.assertEqual(len(counter.events), 2)
        self.assertEqual(counter.peak_visible, 2)

    def test_nearby_fruit_and_weak_inner_boxes_do_not_erase_real_detections(self):
        detections = [at(20), at(34), at(50)]
        self.assertEqual(filter_detections(detections), detections)
        outer = Detection("orange", (0, 0, 80, 60))
        weak = [at(20, score=0.3), at(55, score=0.25)]
        self.assertIn(outer, filter_detections([outer, *weak]))

    def test_reverse_entry_then_valid_crossing_and_line_jitter(self):
        frames = [[at(x)] for x in [62, 56, 50, 44, 50, 56, 62]]
        self.assertEqual(len(run(LineCounter(line_x=55), frames).events), 1)
        jitter = [[at(x)] for x in [54.9, 55.1, 54.8, 55.2]]
        self.assertEqual(run(LineCounter(line_x=55), jitter).events, [])

    def test_visible_counts_exclude_unconfirmed_and_missing_tracks(self):
        counter = LineCounter(line_x=100)
        counter.update([at(20), at(60)], 0, 10)
        self.assertEqual(counter.visible_tracks, [])
        self.assertIsNone(counter.peak_frame)
        counter.update([at(20), at(60)], 1, 10)
        self.assertEqual(len(counter.visible_tracks), 2)
        counter.update([at(20), at(60)], 2, 10)
        counter.update([at(20)], 3, 10)
        self.assertEqual(len(counter.visible_tracks), 1)
        self.assertEqual((counter.peak_visible, counter.peak_frame), (2, 1))
        self.assertEqual(counter.events, [])

    def test_crossing_is_counted_once_even_when_track_returns(self):
        xs = [20, 30, 40, 50, 60, 70, 60, 50, 40, 50, 60]
        counter = run(LineCounter(line_x=55), [[at(x)] for x in xs])
        self.assertEqual(counter.counts, {**dict.fromkeys(CLASSES, 0), "orange": 1})
        self.assertEqual(len(counter.events), 1)

    def test_label_flicker_keeps_one_track_and_uses_majority_vote(self):
        labels = ["apple", "apple", "orange", "apple", "apple", "orange", "apple", "apple"]
        frames = [[at(20 + 8 * i, label)] for i, label in enumerate(labels)]
        counter = run(LineCounter(line_x=55), frames)
        self.assertEqual(counter.counts, {**dict.fromkeys(CLASSES, 0), "apple": 1})
        self.assertEqual({event.track_id for event in counter.events}, {1})

    def test_short_occlusion_keeps_identity_through_kalman_prediction(self):
        frames = [[at(20 + 6 * i)] for i in range(4)]
        frames += [[] for _ in range(3)]
        frames += [[at(20 + 6 * i)] for i in range(7, 14)]
        counter = run(LineCounter(line_x=55), frames)
        self.assertEqual(counter.counts["orange"], 1)
        self.assertEqual(counter.events[0].track_id, 1)

    def test_low_score_detection_keeps_track_alive(self):
        scores = [0.9, 0.9, 0.3, 0.3, 0.3, 0.9, 0.9]
        frames = [[at(30 + 6 * i, score=s)] for i, s in enumerate(scores)]
        counter = run(LineCounter(line_x=55, max_missing=0), frames)
        self.assertEqual(counter.counts["orange"], 1)
        self.assertEqual(counter.events[0].track_id, 1)

    def test_reentry_after_counting_is_not_counted_again(self):
        frames = [[at(30 + 10 * i)] for i in range(5)]
        frames += [[] for _ in range(5)]
        frames += [[at(75 + 5 * i)] for i in range(4)]
        counter = run(LineCounter(line_x=55, max_missing=2), frames)
        self.assertEqual(counter.counts["orange"], 1)

    def test_single_spurious_detection_is_not_counted(self):
        counter = run(LineCounter(line_x=55), [[at(50)], [], [at(60)], []])
        self.assertEqual(counter.counts["orange"], 0)

    def test_two_neighbouring_fruit_are_counted_separately(self):
        frames = [[at(10 + 8 * i, "orange", y=15), at(10 + 8 * i, "apple", y=45)] for i in range(10)]
        counter = run(LineCounter(line_x=55), frames)
        self.assertEqual(counter.counts, {**dict.fromkeys(CLASSES, 0), "orange": 1, "apple": 1})

    def test_counts_an_added_fruit_class(self):
        frames = [[at(10 + 8 * i, "peach")] for i in range(10)]
        counter = run(LineCounter(line_x=55), frames)
        self.assertEqual(counter.counts["peach"], 1)
        self.assertEqual(counter.events[0].label, "peach")

    def test_right_to_left_direction(self):
        frames = [[at(90 - 8 * i)] for i in range(10)]
        self.assertEqual(run(LineCounter(line_x=55, direction="rtl"), frames).counts["orange"], 1)
        self.assertEqual(run(LineCounter(line_x=55, direction="ltr"), frames).counts["orange"], 0)

    def test_bottom_to_top_only_counts_upward_once(self):
        ys = [80, 70, 60, 50, 40, 50, 60, 70, 60, 50, 40]
        frames = [[at(20, y=y)] for y in ys]
        counter = run(LineCounter(line_y=55, direction="btt"), frames)
        self.assertEqual([event.track_id for event in counter.events], [1])
        for path in ([at(20, y=y) for y in range(20, 90, 8)], [at(x, y=75) for x in range(90, 20, -8)]):
            counter = run(LineCounter(line_y=55, direction="btt"), [[d] for d in path])
            self.assertEqual(counter.events, [])

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            LineCounter(line_x=55, direction="btt")
        with self.assertRaises(ValueError):
            LineCounter(line_y=55, direction="ltr")
        with self.assertRaises(ValueError):
            LineCounter(line_x=1, direction="up")
        with self.assertRaises(ValueError):
            LineCounter(line_x=1, low_score=0.8, high_score=0.5)

    def test_iou_matrix(self):
        ious = iou_matrix([(0, 0, 10, 10)], [(0, 0, 10, 10), (5, 0, 15, 10), (20, 20, 30, 30)])
        self.assertAlmostEqual(ious[0, 0], 1.0)
        self.assertAlmostEqual(ious[0, 1], 1 / 3)
        self.assertEqual(ious[0, 2], 0.0)

    def test_matching_gates_invalid_pairs_before_assignment(self):
        track_boxes = [
            (15.1214, 65.9554, 55.1197, 90.7413),
            (28.6789, 70.7304, 46.4318, 124.1424),
        ]
        detection_boxes = [
            (9.1398, 70.2066, 48.1908, 90.7999),
            (22.0322, 31.5024, 64.1528, 82.0295),
        ]
        tracks = [
            Track(i + 1, box, box, 0, 0, KalmanBoxFilter(box), {"orange": 1})
            for i, box in enumerate(track_boxes)
        ]
        detections = [Detection("orange", box) for box in detection_boxes]
        pairs, unmatched_tracks, unmatched_detections = match(tracks, detections, 0.2)
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})
        self.assertEqual(unmatched_tracks, [])
        self.assertEqual(unmatched_detections, [])


if __name__ == "__main__":
    unittest.main()
