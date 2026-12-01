"""Tests for the latency and model-size measurement.

Run from the project root:
    python -m pytest tests/test_latency.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.latency import (  # noqa: E402
    latency_summary,
    measure_latency,
)


def test_latency_summary_in_milliseconds():
    summary = latency_summary([i / 1000 for i in range(1, 11)])  # 1..10 ms
    assert summary["median_ms"] == 5.5
    assert summary["p90_ms"] == 9.1
    assert summary["timed_calls"] == 10


def test_measure_latency_times_each_model_in_turn():
    import keras

    def tiny(frames):
        return keras.Sequential([keras.Input((frames, 8, 8, 3)),
                                 keras.layers.GlobalAveragePooling3D(),
                                 keras.layers.Dense(7)])

    # Two models with different frame counts, like the 16- and 8-frame ones.
    results = measure_latency([tiny(4), tiny(2)], warmup_calls=2, timed_calls=5)
    assert len(results) == 2
    for result in results:
        assert result["timed_calls"] == 5
        assert result["warmup_calls"] == 2
        assert result["median_ms"] > 0
