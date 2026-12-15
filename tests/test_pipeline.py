import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fruit_counter.demo import make_demo
from fruit_counter.pipeline import _annotate, count_video
from fruit_counter.tracker import Detection, LineCounter
from fruit_counter.video import probe_video


class FixtureDetector:
    """Return the known boxes drawn by ``make_demo`` without production color logic."""

    def __init__(self) -> None:
        self.frame = 0

    def __call__(self, _frame) -> list[Detection]:
        detections = []
        for label, x, y in (
            ("orange", 25 + 3 * self.frame, 72),
            ("apple", -30 + 3 * self.frame, 120),
        ):
            if x + 14 >= 0 and x - 14 < 320:
                detections.append(
                    Detection(label, (max(0, x - 14), y - 14, min(320, x + 15), y + 15))
                )
        self.frame += 1
        return detections


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class PipelineTests(unittest.TestCase):
    def test_horizontal_line_is_drawn_at_requested_height(self):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        annotated = _annotate(frame, LineCounter(line_y=108, direction="btt"))
        self.assertTrue(np.all(annotated[108, 280] == 255))
        self.assertTrue(np.all(annotated[90, 108] == 0))

    def test_visible_and_crossing_counts_update_separately_on_video_frames(self):
        frame = np.full((180, 320, 3), 80, dtype=np.uint8)
        counter = LineCounter(line_x=160, min_hits=1)
        before = _annotate(frame, counter)
        counter.update([Detection("orange", (140, 90, 170, 120))], 0, 30)
        visible = _annotate(frame, counter)
        counter.update([Detection("orange", (150, 90, 180, 120))], 1, 30)
        crossed = _annotate(frame, counter)
        self.assertFalse(np.array_equal(before[:25], visible[:25]))
        np.testing.assert_array_equal(visible[:25], crossed[:25])
        self.assertFalse(np.array_equal(visible[25:50], crossed[25:50]))

    def test_generated_video_counts_one_of_each_fruit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "demo.mp4"
            output = root / "result"
            make_demo(source)
            summary = count_video(
                source,
                output,
                width=320,
                detector=FixtureDetector(),
                method="test_fixture",
            )
            self.assertEqual(summary["counts"]["orange"], 1)
            self.assertEqual(summary["counts"]["apple"], 1)
            self.assertEqual(summary["counts"]["peach"], 0)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["peak_visible"], 2)
            self.assertLess(summary["peak_frame"], summary["events"][0]["frame"])
            self.assertEqual(len(summary["events"]), 2)
            self.assertEqual(json.loads((output / "summary.json").read_text())["total"], 2)
            self.assertTrue((output / "events.csv").exists())
            self.assertEqual(probe_video(output / "annotated.mp4").width, 320)


if __name__ == "__main__":
    unittest.main()
