"""Tests for the confidence threshold analysis.

Run from the project root:
    python -m pytest tests/test_threshold.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.threshold import (  # noqa: E402
    save_threshold_png,
    threshold_table,
)

# Five videos, worked by hand:
#   video  true  predicted  confidence
#   1      0     0          0.95   right
#   2      1     1          0.85   right
#   3      0     1          0.90   wrong, fires "next slide"
#   4      2     6          0.92   wrong, but "No gesture" fires nothing
#   5      3     3          0.60   right, but not confident
Y_TRUE = [0, 1, 0, 2, 3]
Y_PRED = [0, 1, 1, 6, 3]
CONFIDENCE = [0.95, 0.85, 0.90, 0.92, 0.60]


def test_coverage_and_accuracy_at_each_threshold():
    rows = {r["threshold"]: r for r in threshold_table(Y_TRUE, Y_PRED, CONFIDENCE, (0.5, 0.8, 0.93))}

    assert rows[0.5]["coverage"] == 1.0                     # all 5 answered
    assert rows[0.5]["accuracy_when_answering"] == 0.6      # 3 of 5 right
    assert rows[0.8]["coverage"] == 0.8                     # video 5 dropped
    assert rows[0.8]["accuracy_when_answering"] == 0.5      # 2 of 4 right
    assert rows[0.93]["coverage"] == 0.2                    # only video 1
    assert rows[0.93]["accuracy_when_answering"] == 1.0


def test_wrong_commands_ignore_no_gesture_predictions():
    rows = {r["threshold"]: r for r in threshold_table(Y_TRUE, Y_PRED, CONFIDENCE, (0.8, 0.93))}
    assert rows[0.8]["wrong_commands"] == 0.2   # only video 3; video 4 predicts "No gesture"
    assert rows[0.93]["wrong_commands"] == 0.0


def test_no_answers_gives_empty_accuracy():
    rows = threshold_table(Y_TRUE, Y_PRED, CONFIDENCE, (0.99,))
    assert rows[0]["coverage"] == 0.0
    assert rows[0]["accuracy_when_answering"] is None


def test_chart_is_saved(tmp_path):
    rows = threshold_table(Y_TRUE, Y_PRED, CONFIDENCE, (0.5, 0.8))
    save_threshold_png(rows, tmp_path / "threshold.png", "test")
    assert (tmp_path / "threshold.png").stat().st_size > 0
