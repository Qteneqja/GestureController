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


def test_measure_latency_runs():
    import keras

    model = keras.Sequential([keras.Input((2, 8, 8, 3)),
                              keras.layers.GlobalAveragePooling3D(),
                              keras.layers.Dense(7)])
    result = measure_latency(model, warmup_calls=2, timed_calls=5)
    assert result["timed_calls"] == 5
    assert result["warmup_calls"] == 2
    assert result["median_ms"] > 0
