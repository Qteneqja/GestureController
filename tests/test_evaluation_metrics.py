"""Tests for the evaluation scores, intervals and McNemar's test.

These check the math on small hand-worked examples and do not need TensorFlow.

Run from the project root:
    python -m pytest tests/test_evaluation_metrics.py
"""

import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.metrics import (  # noqa: E402
    accuracy,
    bootstrap_ci,
    evaluation_report,
    macro_f1,
    mcnemar_exact,
)
from src.gesture_recognition.training.analyze_cnn import load_class_names  # noqa: E402

CLASS_FILE = project_root / "config" / "gesture_classes.json"


def test_macro_f1_perfect_and_hand_worked():
    assert macro_f1([0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6]) == 1.0
    # Only classes 0 and 1 present: 0 -> F1 2/3, 1 -> F1 0.8,
    # the 5 missing classes count as 0, so the mean is (2/3 + 0.8) / 7.
    assert np.isclose(macro_f1([0, 0, 1, 1], [0, 1, 1, 1]), (2 / 3 + 0.8) / 7)


def test_bootstrap_is_repeatable_and_contains_the_score():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 7, 500)
    y_pred = np.where(rng.random(500) < 0.8, y_true, rng.integers(0, 7, 500))

    first = bootstrap_ci(y_true, y_pred, accuracy, n_resamples=300, seed=1)
    second = bootstrap_ci(y_true, y_pred, accuracy, n_resamples=300, seed=1)
    assert first == second
    assert first[0] <= accuracy(y_true, y_pred) <= first[1]


def test_mcnemar_counts_and_exact_p_value():
    y_true = [0] * 12
    pred_a = [0, 0] + [1] * 10          # A right on the first 2 only
    pred_b = [0] * 12                   # B right on all 12
    result = mcnemar_exact(y_true, pred_a, pred_b)
    assert result["both_correct"] == 2
    assert result["only_a_correct"] == 0
    assert result["only_b_correct"] == 10
    # 0 of 10 disagreements going A's way: two-sided p = 2 * 0.5**10.
    assert np.isclose(result["p_value"], 2 * 0.5 ** 10)


def test_mcnemar_identical_models_give_p_of_one():
    assert mcnemar_exact([0, 1, 2], [0, 1, 0], [0, 1, 0])["p_value"] == 1.0


def test_report_has_protocol_fields():
    names = load_class_names(CLASS_FILE)
    report = evaluation_report([0, 1, 2, 3], [0, 1, 3, 2], names, n_resamples=50)
    assert report["accuracy"] == 0.5
    assert report["errors"]["direction_errors"] == 2   # Two Fingers L <-> R
    assert len(report["per_class"]) == 7
    assert report["bootstrap"] == {"resamples": 50, "seed": 42}
