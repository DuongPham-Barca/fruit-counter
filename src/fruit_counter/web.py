"""Local, single-user video counter. Run with python -m fruit_counter.web."""

import argparse
import gzip
import json
import logging
import shutil
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .labels import CLASSES
from .pipeline import count_video
from .tracker import Detection, validate_segment
from .video import probe_video, scaled_size

DEFAULT_WEIGHTS = Path("outputs/fruit_counter_net_r50_fruit10_512/checkpoints/best_map50.pt")
MAX_BYTES = 500 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
DOWNLOADS = {"annotated.mp4", "events.csv", "summary.json", "preview.jpg"}
CACHE = ("replay.mp4", "detections.jsonl.gz")
Direction = Literal["ltr", "rtl", "btt", "custom"]
Line = Annotated[float, Form(ge=0.05, le=0.95)]


def parse_segment(direction, value):
    if direction != "custom" and value is None:
        return None
    if direction != "custom" or not value:
        raise HTTPException(422, "Chọn chế độ vẽ và đặt hai đầu vạch.")
    try:
        segment = tuple(float(v) for v in value.split(","))
        validate_segment(segment)
        return segment
    except ValueError as exc:
        raise HTTPException(422, "Hãy vẽ một đoạn dài hơn trong khung hình.") from exc


class Cancelled(Exception):
    pass


class Runs:
    """Keep one model and one active job. Completed results are read from disk."""

    def __init__(self, root, weights, device, detector=None):
        self.root = root
        self.weights = weights
        self.device = device
        self.detector = detector
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.active = None
        self.results = {}
        self.errors = {}
        for path in sorted(root.glob("*/summary.json"), key=lambda p: p.stat().st_mtime):
            if all((path.parent / name).is_file() for name in DOWNLOADS):
                try:
                    self.load(path)
                except (ValueError, OSError):
                    logging.warning("Skipping unreadable result %s", path)

    def load(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        key = path.parent.name
        editable = all((path.parent / name).is_file() for name in CACHE)
        self.results[key] = dict(data, id=key, date=path.stat().st_mtime, status="done", editable=editable)

    def recount(self, key, line, direction, segment=None):
        with self.lock:
            parent = self.results.get(key)
            if not parent or not parent["editable"]:
                raise HTTPException(404, "Cần tải lại video gốc để đổi vạch.")
            if self.active:
                raise HTTPException(409, "Một video đang được xử lý.")
            folder = self.root / uuid4().hex
            folder.mkdir()
            try:
                for name in CACHE:
                    (folder / name).hardlink_to(self.root / key / name)
            except OSError as exc:
                shutil.rmtree(folder)
                raise HTTPException(409, "Không thể mở dữ liệu đếm lại.") from exc
            return self.launch(folder / CACHE[0], parent["input"], parent["fps"], parent["frames"],
                               line, direction, True, parent, segment)

    def start(self, upload, line, direction, editable, segment=None):
        if self.detector is None and not self.weights.is_file():
            raise HTTPException(503, "Chưa có checkpoint. Khởi động web với --weights trỏ tới file .pt.")
        name = Path(upload.filename or "").name
        if Path(name).suffix.lower() not in {".mp4", ".mov", ".webm"}:
            raise HTTPException(400, "Chọn video MP4, MOV hoặc WebM.")
        if not upload.size or upload.size > MAX_BYTES:
            raise HTTPException(400, "Video phải có dữ liệu và không quá 500 MB.")
        with self.lock:
            if self.active:
                raise HTTPException(409, "Một video đang được xử lý. Vui lòng đợi hoặc hủy lượt hiện tại.")
            key = uuid4().hex
            folder = self.root / key
            folder.mkdir(parents=True)
            source = folder / ("input" + Path(name).suffix.lower())
            try:
                with source.open("wb") as output:
                    shutil.copyfileobj(upload.file, output)
                with source.open("rb") as video:
                    header = video.read(12)
                if not header.startswith(b"\x1a\x45\xdf\xa3") and header[4:8] not in {
                    b"ftyp",
                    b"moov",
                    b"mdat",
                    b"wide",
                    b"free",
                }:
                    raise ValueError("Unsupported media container")
                info = probe_video(source)
                if not 2 <= info.width <= 8192 or not 2 <= info.height <= 8192 or scaled_size(info, 640)[1] > 2400:
                    raise ValueError("Unsupported aspect ratio")
            except (ValueError, KeyError, ArithmeticError, subprocess.CalledProcessError) as exc:
                shutil.rmtree(folder)
                raise HTTPException(400, "Không đọc được video. Kiểm tra định dạng và kích thước khung hình.") from exc
            return self.launch(source, name, info.fps, info.frames, line, direction, editable, segment=segment)

    def launch(self, source, name, fps, frames, line, direction, editable, parent=None, segment=None):
        self.stop.clear()
        job = dict(
            id=source.parent.name, input=name, status="working", date=time.time(),
            frames=0, fps=fps, line_ratio=line, direction=direction, expected=frames, segment=segment,
            counts={}, total=0, peak_visible=0, peak_frame=None, events=[],
        )
        self.active = job
        threading.Thread(target=self.process, args=(source, job, editable, parent), daemon=True).start()
        return job

    def process(self, source, job, editable, parent):
        folder = source.parent
        next_update = 0
        events = []
        peak_image = None

        def progress(frame, expected, image, counter):
            nonlocal next_update, peak_image
            if self.stop.is_set():
                raise Cancelled
            if counter.peak_frame == frame - 1:
                peak_image = image
            if time.monotonic() < next_update and len(counter.events) == len(events) and frame != expected:
                return
            next_update = time.monotonic() + 0.4
            events.extend(asdict(e) for e in counter.events[len(events) :])
            tmp = folder / "current.jpg"
            Image.fromarray(image).save(tmp, quality=90)
            tmp.replace(folder / "preview.jpg")
            self.active = dict(
                job,
                frames=frame,
                counts=counter.counts.copy(),
                total=len(events),
                events=events.copy(),
                peak_visible=counter.peak_visible,
                peak_frame=counter.peak_frame,
            )

        def analyze(detector, classes, method, replay_path=None):
            return count_video(
                source, folder, 640, job["line_ratio"], job["direction"],
                detector=detector, classes=classes, on_frame=progress, method=method, replay_path=replay_path,
                segment=job["segment"],
            )

        try:
            if parent is None and self.detector is None:
                import torch

                from .fruit_counter_net import FruitCounterNetDetector

                if self.device == "auto":
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.detector = FruitCounterNetDetector(self.weights, self.device)
            if self.stop.is_set():
                raise Cancelled
            cache = folder / CACHE[1]
            method = f"fruit_counter_net:{self.weights.name}"
            if parent is not None:
                with gzip.open(cache, "rt", encoding="utf-8") as records:
                    def replay(_frame):
                        return [Detection(**item) for item in json.loads(records.readline())]

                    summary = analyze(replay, tuple(parent["counts"]), parent["method"])
                    if records.readline() or summary["frames"] != parent["frames"]:
                        raise ValueError("Video and detection cache have different frame counts")
            elif editable:
                with gzip.open(cache, "wt", encoding="utf-8", compresslevel=1) as records:
                    def record(frame):
                        detections = self.detector(frame)
                        records.write(json.dumps([asdict(item) for item in detections]) + "\n")
                        return detections

                    summary = analyze(record, self.detector.classes, method, folder / CACHE[0])
            else:
                summary = analyze(self.detector, self.detector.classes, method)
            if peak_image is not None:
                tmp = folder / "current.jpg"
                Image.fromarray(peak_image).save(tmp, quality=95)
                tmp.replace(folder / "preview.jpg")
            summary["input"] = job["input"]
            path = folder / "summary.json"
            temporary = folder / "report.tmp"
            temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(path)
            self.load(path)
        except Cancelled:
            self.errors[job["id"]] = "Đã hủy phân tích."
        except Exception:
            logging.exception("Video analysis failed")
            self.errors[job["id"]] = "Xử lý thất bại. Kiểm tra checkpoint, thiết bị và video trong terminal."
        finally:
            if parent is None:
                source.unlink(missing_ok=True)
            if job["id"] in self.errors:
                shutil.rmtree(folder, ignore_errors=True)
            with self.lock:
                self.active = None


def create_app(root=Path("outputs/web"), weights=DEFAULT_WEIGHTS, device="auto", detector=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    runs = Runs(root, weights, device, detector)

    @app.get("/api/runs")
    def history():
        completed = reversed(list(runs.results.values()))
        active = runs.active
        return {
            "classes": CLASSES,
            "active": active,
            "ready": runs.detector is not None or weights.is_file(),
            "runs": [{k: v for k, v in data.items() if k != "events"} for data in completed],
        }

    @app.post("/api/runs", status_code=202)
    def upload(
        video: Annotated[UploadFile, File()],
        line: Line,
        direction: Annotated[Direction, Form()],
        editable: Annotated[bool, Form()] = False,
        segment: Annotated[str | None, Form(max_length=128)] = None,
    ):
        return runs.start(video, line, direction, editable, parse_segment(direction, segment))

    @app.post("/api/runs/{key}/recount", status_code=202)
    def recount(
        key: str, line: Line, direction: Annotated[Direction, Form()],
        segment: Annotated[str | None, Form(max_length=128)] = None,
    ):
        return runs.recount(key, line, direction, parse_segment(direction, segment))

    @app.get("/api/runs/{key}")
    def status(key: str):
        active = runs.active
        if active and active["id"] == key:
            return active
        if key in runs.errors:
            return {"status": "error", "message": runs.errors[key]}
        if key not in runs.results:
            raise HTTPException(404, "Không tìm thấy kết quả.")
        return runs.results[key]

    @app.delete("/api/runs/{key}")
    def cancel(key: str):
        with runs.lock:
            if runs.active and runs.active["id"] == key:
                runs.stop.set()
        return Response(status_code=204)

    @app.get("/api/runs/{key}/{filename}")
    def artifact(key: str, filename: str):
        active = runs.active
        preview = active and key == active["id"] and filename == "preview.jpg"
        replay = filename == CACHE[0] and runs.results.get(key, {}).get("editable")
        if not replay and (filename not in DOWNLOADS or (key not in runs.results and not preview)):
            raise HTTPException(404)
        path = runs.root / key / filename
        if not path.is_file():
            raise HTTPException(404)
        if preview:
            return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return FileResponse(path)

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Fruit Counter on localhost")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(
        create_app(weights=args.weights, device=args.device), host="127.0.0.1", port=args.port, access_log=False
    )


if __name__ == "__main__":
    main()
