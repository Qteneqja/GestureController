"""Tests for the worst-mistakes analysis.

Run from the project root:
    python -m pytest tests/test_mistakes.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.mistakes import (  # noqa: E402
    sample_frame_paths,
    save_mistake_sheet,
    worst_mistakes,
)

NAMES = ["Swiping Left", "Swiping Right", "Sliding Two Fingers Left"]
ROWS = [
    {"video_id": "1", "true_id": 0, "predicted_id": 0, "confidence": 0.99},  # right
    {"video_id": "2", "true_id": 0, "predicted_id": 1, "confidence": 0.70},  # wrong
    {"video_id": "3", "true_id": 2, "predicted_id": 0, "confidence": 0.95},  # wrong, surer
    {"video_id": "4", "true_id": 1, "predicted_id": 1, "confidence": 0.50},  # right
]


def test_only_wrong_videos_most_confident_first():
    mistakes = worst_mistakes(ROWS, NAMES)
    assert [m["video_id"] for m in mistakes] == ["3", "2"]
    assert mistakes[0]["true"] == "Sliding Two Fingers Left"
    assert mistakes[0]["predicted"] == "Swiping Left"


def test_top_limits_the_list():
    assert len(worst_mistakes(ROWS, NAMES, top=1)) == 1


def make_video(folder, frames):
    from PIL import Image

    folder.mkdir(parents=True)
    for i in range(frames):
        Image.new("RGB", (20, 16), (i * 20, 0, 0)).save(folder / f"{i + 1:05d}.jpg")


def test_frames_spread_from_start_to_end(tmp_path):
    make_video(tmp_path / "7", frames=10)
    paths = sample_frame_paths(tmp_path / "7", 3)
    assert [p.name for p in paths] == ["00001.jpg", "00005.jpg", "00010.jpg"]


def test_sheet_is_saved(tmp_path):
    make_video(tmp_path / "frames" / "3", frames=8)
    make_video(tmp_path / "frames" / "2", frames=8)
    save_mistake_sheet(worst_mistakes(ROWS, NAMES), tmp_path / "frames",
                       tmp_path / "sheet.png", "test", frames_per_video=4)
    assert (tmp_path / "sheet.png").stat().st_size > 0
