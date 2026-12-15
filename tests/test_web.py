import importlib.util
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fruit_counter.demo import make_demo
from fruit_counter.tracker import Detection

HAS_WEB = all(importlib.util.find_spec(name) for name in ("fastapi", "httpx", "python_multipart"))
if HAS_WEB:
    from fastapi.testclient import TestClient

    from fruit_counter.web import create_app


class MovingFruit:
    classes = ("orange", "apple")

    def __init__(self):
        self.x = 285
        self.y = 215
        self.ready = threading.Event()

    def __call__(self, _frame):
        self.ready.wait(5)
        self.x += 5
        self.y -= 5
        return [Detection("orange", (self.x - 20, self.y - 20, self.x + 20, self.y + 20))]


@unittest.skipUnless(HAS_WEB and shutil.which("ffmpeg") and shutil.which("ffprobe"), "Web extras and FFmpeg required")
class WebTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.detector = MovingFruit()
        self.client = TestClient(create_app(self.root, detector=self.detector))
        self.addCleanup(self.client.close)

    def upload(self, blob, direction="ltr", line="0.5", editable=False):
        return self.client.post(
            "/api/runs",
            files={"video": ("cam.mp4", blob, "video/mp4")},
            data={"direction": direction, "line": line, "editable": str(editable).lower()},
        )

    def wait_for_result(self, url):
        for _ in range(200):
            result = self.client.get(url).json()
            if result["status"] != "working":
                return result
            time.sleep(0.05)
        self.fail("Video processing timed out")

    def test_count_and_reopen_downloadable_result(self):
        source = self.root / "fruit.mp4"
        make_demo(source, frames=15)
        payload = source.read_bytes()
        response = self.upload(payload)
        self.assertEqual(response.status_code, 202)
        url = "/api/runs/" + response.json()["id"]
        try:
            self.assertEqual(self.upload(payload).status_code, 409)
        finally:
            self.detector.ready.set()
        result = self.wait_for_result(url)
        self.assertFalse(result["editable"])
        self.assertEqual(self.client.get(url + "/replay.mp4").status_code, 404)
        self.assertEqual(self.client.post(url + "/recount", data={"line": 0.6, "direction": "ltr"}).status_code, 404)
        self.assertEqual(result["total"], 1)
        self.assertEqual((result["peak_visible"], result["peak_frame"]), (1, 1))
        self.assertEqual(result["counts"], {"orange": 1, "apple": 0})
        with TestClient(create_app(self.root, detector=self.detector)) as reopened:
            self.assertEqual(reopened.get(url + "/summary.json").json()["total"], 1)
            self.assertEqual(reopened.get(url).json()["peak_frame"], 1)
            self.assertIn("orange", reopened.get(url + "/events.csv").text)
            self.assertEqual(reopened.get(url + "/preview.jpg").headers["content-type"], "image/jpeg")
            clip = reopened.get(url + "/annotated.mp4", headers={"Range": "bytes=0-31"})
            self.assertEqual(clip.status_code, 206)
            self.assertEqual(len(clip.content), 32)
            self.assertEqual(reopened.get(url + "/input.mp4").status_code, 404)

    def test_invalid_upload_and_cancel_do_not_publish_results(self):
        self.assertEqual(self.upload(b"broken").status_code, 400)
        self.assertEqual(self.upload(b"broken", "down").status_code, 422)
        source = self.root / "fruit.mp4"
        make_demo(source, frames=5)
        url = "/api/runs/" + self.upload(source.read_bytes()).json()["id"]
        self.assertEqual(self.client.delete(url).status_code, 204)
        self.detector.ready.set()
        self.assertEqual(self.wait_for_result(url)["status"], "error")
        self.assertEqual(self.client.get("/api/runs").json()["runs"], [])
        self.assertEqual(self.client.get(url + "/annotated.mp4").status_code, 404)

    def test_bottom_to_top_uses_frame_height(self):
        source = self.root / "fruit.mp4"
        make_demo(source, frames=12)
        self.detector.ready.set()
        response = self.upload(source.read_bytes(), "btt", "0.55")
        self.assertEqual(response.status_code, 202)
        result = self.wait_for_result("/api/runs/" + response.json()["id"])
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["direction"], "btt")
        self.assertEqual(result["total"], 1)
        self.assertLess(result["events"][0]["frame"], 6)

    def test_move_line_without_inference_or_overwriting_results(self):
        source = self.root / "fruit.mp4"
        make_demo(source, frames=15)
        self.detector.ready.set()
        url = "/api/runs/" + self.upload(source.read_bytes(), editable=True).json()["id"]
        original = self.wait_for_result(url)
        self.assertTrue(original["editable"])
        self.assertEqual(original["total"], 1)
        self.assertEqual(self.client.get(url + "/replay.mp4").status_code, 200)
        self.assertEqual(self.client.get(url + "/detections.jsonl.gz").status_code, 404)
        calls = self.detector.x
        invalid = self.client.post(url + "/recount", data={"line": 1, "direction": "btt"})
        self.assertEqual(invalid.status_code, 422)
        response = self.client.post(url + "/recount", data={"line": 0.8, "direction": "btt"})
        self.assertEqual(response.status_code, 202)
        updated = self.wait_for_result("/api/runs/" + response.json()["id"])
        self.assertEqual(updated["status"], "done")
        self.assertTrue(updated["editable"])
        self.assertEqual(updated["line_ratio"], 0.8)
        self.assertEqual(updated["direction"], "btt")
        self.assertEqual(updated["total"], 0)
        self.assertEqual(self.detector.x, calls)
        self.assertEqual(self.client.get(url).json()["total"], 1)

    def test_draw_segment_on_upload_and_reverse_for_recount(self):
        source = self.root / "fruit.mp4"
        make_demo(source, frames=15)
        self.detector.ready.set()
        response = self.client.post(
            "/api/runs",
            files={"video": ("cam.mp4", source.read_bytes(), "video/mp4")},
            data={"direction": "custom", "line": "0.5", "segment": "0.3,0.3,0.7,0.7", "editable": "true"},
        )
        self.assertEqual(response.status_code, 202)
        url = "/api/runs/" + response.json()["id"]
        result = self.wait_for_result(url)
        self.assertEqual(result["segment"], [0.3, 0.3, 0.7, 0.7])
        self.assertEqual(result["total"], 1)
        for invalid in ("", "0,0,1", "0,0,0,0", "0,0,nan,1", "0,0,1,1.2"):
            response = self.client.post(url + "/recount", data={"direction": "custom", "line": 0.5, "segment": invalid})
            self.assertEqual(response.status_code, 422)
        response = self.client.post(
            url + "/recount", data={"direction": "custom", "line": "0.5", "segment": "0.7,0.7,0.3,0.3"}
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.wait_for_result("/api/runs/" + response.json()["id"])["total"], 0)
