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
from .tracker import Detection, LineCounter
from .video import encode_video, iter_video_frames, probe_video, scaled_size


@lru_cache(maxsize=8)
def _hud_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _draw_count_hud(image: Image.Image, counts: dict[str, int]) -> None:
    draw = ImageDraw.Draw(image)
    width, _ = image.size
    title_size = max(18, min(32, width // 20))
    detail_size = max(12, min(16, width // 40))
    title_font = _hud_font(title_size)
    detail_font = _hud_font(detail_size)
    padding = max(6, min(10, width // 64))
    title = f"TOTAL: {sum(counts.values())}"
    entries = [f"{name}: {count}" for name, count in counts.items() if count]
    max_text_width = width - 2 * padding
    rows: list[str] = []
    for entry in entries:
        candidate = f"{rows[-1]}   {entry}" if rows else entry
        if rows and draw.textlength(candidate, font=detail_font) > min(max_text_width, width // 2):
            rows.append(entry)
        elif rows:
            rows[-1] = candidate
        else:
            rows.append(entry)

    title_height = title_size + 4
    detail_height = detail_size + 4
    panel_height = 2 * padding + title_height
    if rows:
        panel_height += 4 + len(rows) * detail_height
    text_widths = [draw.textlength(title, font=title_font)]
    text_widths.extend(draw.textlength(row, font=detail_font) for row in rows)
    panel_width = min(width, int(max(text_widths) + 2 * padding))
    draw.rectangle((0, 0, panel_width, panel_height), fill=(12, 17, 22))
    draw.text((padding, padding), title, font=title_font, fill=(255, 221, 72))
    for index, row in enumerate(rows):
        draw.text(
            (padding, padding + title_height + 4 + index * detail_height),
            row,
            font=detail_font,
            fill=(255, 255, 255),
        )


def _annotate(frame: np.ndarray, counter: LineCounter, frame_index: int) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line_x = round(counter.line_x)
    # Counts drawn per frame are provisional; summary.json uses final class votes.
    draw.line((line_x, 0, line_x, height), fill=(255, 255, 255), width=2)
    for track in counter.tracks.values():
        if not track.confirmed or track.last_frame < frame_index:
            continue
        color = FRUIT_COLORS.get(track.label, "white")
        draw.rectangle(track.bbox, outline=color, width=2)
        draw.text((track.bbox[0], max(0, track.bbox[1] - 12)),
                  f"{track.label} #{track.id}", fill=(255, 255, 255))
    _draw_count_hud(image, counter.counts)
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
) -> dict:
    if not 0 < line_ratio < 1:
        raise ValueError("line_ratio must be between 0 and 1")
    info = probe_video(input_path)
    size = scaled_size(info, width)
    counter = LineCounter(line_x=size[0] * line_ratio, direction=direction, labels=classes)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = 0

    def processed_frames():
        nonlocal frame_count
        for frame_count, frame in enumerate(iter_video_frames(input_path, size), start=1):
            counter.update(detector(frame), frame_count - 1, info.fps)
            yield _annotate(frame, counter, frame_count - 1)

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
        "line_ratio": line_ratio,
        "direction": direction,
        "counts": counter.counts,
        "total": sum(counter.counts.values()),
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
