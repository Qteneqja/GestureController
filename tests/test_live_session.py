"""Tests for the Streamlit app's building blocks. No webcam or TensorFlow.

Run with:  pytest tests/test_live_session.py
"""

import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from gesture_recognition.application.inference import load_classes  # noqa: E402
from gesture_recognition.application.live_session import LiveSession  # noqa: E402
from gesture_recognition.application.log_results import (  # noqa: E402
    find_target,
    load_results,
    summarize_session,
)

CLASSES = load_classes(project_root / "config" / "gesture_classes.json")


class FakePredictor:
    """Always predicts one class with a fixed confidence."""

    def __init__(self, class_id, confidence):
        self.classes = CLASSES
        self.probs = np.full(len(CLASSES), (1 - confidence) / (len(CLASSES) - 1))
        self.probs[class_id] = confidence

    def predict_probabilities(self, sequence):
        assert sequence.shape == (16, 112, 112, 3)
        return self.probs


def make_config(tmp_path, **changes):
    config = {
        "num_frames": 16, "image_size": [112, 112], "window_seconds": 1.5,
        "predict_every_seconds": 0.5, "confidence_threshold": 0.8,
        "cooldown_seconds": 1.5, "rearm_seconds": 0.0, "start_enabled": True,
        "dry_run": True, "mirror_model_input": False,
        "model_path": "checkpoints/fake.keras", "log_dir": str(tmp_path),
        "command_keys": {"next_slide": ["right"], "no_action": []},
    }
    config.update(changes)
    return config


def feed(session, seconds, fps=30):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    results = []
    for i in range(int(seconds * fps)):
        results.append(session.step(frame, i / fps))
    return [r for r in results if r is not None]


def test_no_prediction_until_buffer_is_full(tmp_path):
    session = LiveSession(make_config(tmp_path), FakePredictor(1, 0.95), "t", start_time=0)
    assert feed(session, 1.0) == []  # 1 s of frames, window is 1.5 s
    session.close()


def test_confident_swipe_fires_and_is_logged(tmp_path):
    session = LiveSession(make_config(tmp_path), FakePredictor(1, 0.95), "t",
                          {"tester": "troy", "target_gesture": "swipe_right"},
                          start_time=0)
    predictions = feed(session, 6.0)
    session.close()
    assert predictions[0].label == "Swiping Right"
    assert predictions[0].acted
    assert len(predictions[0].probabilities) == 7
    assert session.fired and all(c == "next_slide" for _, c in session.fired)

    info = json.loads(session.log.path.with_suffix(".json").read_text())
    assert info["tester"] == "troy" and info["app"] == "streamlit"
    row = summarize_session(session.log.path)
    assert row["gesture"] == "Swipe Right" and row["correct"] == len(session.fired)


def test_low_confidence_never_fires(tmp_path):
    session = LiveSession(make_config(tmp_path), FakePredictor(1, 0.6), "t", start_time=0)
    predictions = feed(session, 6.0)
    session.close()
    assert predictions and not any(p.acted for p in predictions)
    assert {p.reason for p in predictions} == {"low confidence"}


def test_target_from_old_session_names():
    assert find_target("gru002_two_fingers_left_x5", {}) == "two_fingers_left"
    assert find_target("w15_swipe_left_x5", {}) == "swipe_left"
    assert find_target("exp004_talking_1min", {}) == "talking"
    assert find_target("anything", {"target_gesture": "thumb_up"}) == "thumb_up"


def test_repo_logs_match_readme_totals():
    # experiments/webcam_live/EXP-004/README.md: 13 / 30 correct, 5 wrong
    rows = [r for r in load_results(project_root) if r["group"] == "EXP-004"]
    if not rows:
        return  # logs not present in this checkout
    gestures = [r for r in rows if r["tries"]]
    assert sum(r["correct"] for r in gestures) == 13
    assert sum(r["wrong"] for r in gestures) == 5
