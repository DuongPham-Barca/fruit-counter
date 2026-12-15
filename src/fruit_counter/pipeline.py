"""Run a detector, tracker, line counter, and video output on a video file."""

import csv
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .labels import CLASSES, FRUIT_COLORS
from .tracker import Detection, LineCounter, Segment, filter_detections, validate_segment
from .video import encode_video, iter_video_frames, probe_video, scaled_size


@lru_cache(maxsize=8)
def _hud_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _draw_count_hud(image: Image.Image, counter: LineCounter) -> None:
    draw = ImageDraw.Draw(image)
    width, _ = image.size
    title_size = max(15, min(23, width // 22))
    detail_size = max(12, min(17, width // 34))
    title_font = _hud_font(title_size)
    detail_font = _hud_font(detail_size)
    padding = max(6, min(10, width // 64))
    arrow = {"ltr": "→", "rtl": "←", "btt": "↑", "custom": ""}[counter.direction]
    title = f"Trong hình  {len(counter.visible_tracks)}"
    detail = f"Qua vạch {arrow}  {sum(counter.counts.values())}"
    title_height = title_size + 6
    panel_height = 2 * padding + title_height + detail_size + 2
    text_width = max(draw.textlength(title, font=title_font), draw.textlength(detail, font=detail_font))
    panel_width = min(width, round(text_width) + 2 * padding)
    draw.rectangle((0, 0, panel_width, panel_height), fill=(12, 17, 22))
    draw.text((padding, padding), title, anchor="lt", font=title_font, fill=(255, 221, 72))
    draw.text((padding, padding + title_height), detail, anchor="lt", font=detail_font, fill="white")


def _draw_segment(draw: ImageDraw.ImageDraw, counter: LineCounter) -> None:
    x1, y1, x2, y2 = counter.segment
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    nx, ny = counter.normal
    tip = (mx + 17 * nx, my + 17 * ny)
    tail = (mx - 13 * nx, my - 13 * ny)
    wings = [(mx + 7 * nx + k * ny, my + 7 * ny - k * nx) for k in (-6, 6)]
    for color, width in [("#13372d", 6), ("#92ffce", 3)]:
        draw.line((x1, y1, x2, y2), fill=color, width=width)
        draw.line([tail, tip], fill=color, width=width)
        draw.line([wings[0], tip, wings[1]], fill=color, width=width)
    for x, y in [(x1, y1), (x2, y2)]:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white", outline="#07683f", width=2)


def _annotate(frame: np.ndarray, counter: LineCounter) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for track in counter.visible_tracks:
        color = FRUIT_COLORS.get(track.label, "white")
        draw.rectangle(track.bbox, outline=color, width=2)
        draw.text((track.bbox[0], max(0, track.bbox[1] - 12)),
                  f"{track.label} #{track.id}", fill="white", stroke_width=1, stroke_fill="#18251c")
    if counter.segment:
        _draw_segment(draw, counter)
    else:
        position = round(counter.line_position)
        for offset in range(0, image.size[1 - counter.axis], 14):
            if counter.axis == 1:
                segment = (offset, position, offset + 9, position)
            else:
                segment = (position, offset, position, offset + 9)
            draw.line(segment, fill="white", width=2)
    _draw_count_hud(image, counter)
    return np.asarray(image, dtype=np.uint8)


def count_video(
    input_path: Path,
    output_dir: Path,
    width: int = 320,
    line_ratio: float = 0.5,
    direction: str = "ltr",
    *,
    detector: Callable[[np.ndarray], list[Detection]],
    method: str = "fruit_counter_net",
    classes: tuple[str, ...] = CLASSES,
    on_frame: Callable[[int, int | None, np.ndarray, LineCounter], None] | None = None,
    replay_path: Path | None = None,
    segment: Segment | None = None,
) -> dict:
    if not 0 < line_ratio < 1:
        raise ValueError("line_ratio must be between 0 and 1")
    info = probe_video(input_path)
    size = scaled_size(info, width)
    if segment is not None:
        validate_segment(segment)
        x1, y1, x2, y2 = segment
        w, h = size
        pixels = (x1 * w, y1 * h, x2 * w, y2 * h)
        counter = LineCounter(direction=direction, segment=pixels, labels=classes)
    elif direction == "btt":
        counter = LineCounter(line_y=size[1] * line_ratio, direction=direction, labels=classes)
    else:
        counter = LineCounter(line_x=size[0] * line_ratio, direction=direction, labels=classes)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = 0

    def processed_frames():
        nonlocal frame_count
        frames = iter_video_frames(input_path, size, replay_path=replay_path)
        for frame_count, frame in enumerate(frames, start=1):
            counter.update(filter_detections(detector(frame)), frame_count - 1, info.fps)
            annotated = _annotate(frame, counter)
            if on_frame:
                on_frame(frame_count, info.frames, annotated, counter)
            yield annotated

    encode_video(output_dir / "annotated.mp4", processed_frames(), size, info.fps)
    if frame_count == 0:
        raise ValueError(f"No frames in {input_path}")
    counter.finalize()
    events = [asdict(event) for event in counter.events]
    summary = {
        "input": str(input_path),
        "method": method,
        "frames": frame_count,
        "fps": info.fps,
        "line_ratio": None if segment else line_ratio,
        "segment": segment,
        "direction": direction,
        "counts": counter.counts,
        "total": sum(counter.counts.values()),
        "peak_visible": counter.peak_visible,
        "peak_frame": counter.peak_frame,
        "events": events,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (output_dir / "events.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame", "seconds", "track_id", "label"])
        writer.writeheader()
        writer.writerows(events)
    return summary
