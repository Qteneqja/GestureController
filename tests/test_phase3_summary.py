"""Tests for the Phase 3 summary sums (baseline, spread, verdicts, training signs).

Run from the project root:
    python -m pytest tests/test_phase3_summary.py
"""

import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.phase3_summary import (  # noqa: E402
    FALLBACK_SPREAD,
    baseline_and_spread,
    stitch_histories,
    training_signs,
    verdict,
)

HEADER = "epoch,accuracy,loss,val_accuracy,val_loss\n"


def test_spread_is_highest_minus_lowest_of_three_runs():
    stats = baseline_and_spread([0.927, 0.921, 0.930])
    assert stats["baseline"] == pytest.approx(0.926)
    assert stats["spread"] == pytest.approx(0.009)
    assert not stats["provisional"]


def test_fewer_than_three_runs_uses_the_1_point_fallback():
    stats = baseline_and_spread([0.927])
    assert stats["spread"] == FALLBACK_SPREAD == 0.01
    assert stats["provisional"]


def test_verdict_is_three_way_against_the_spread():
    # Baseline 0.926, spread 0.9 points.
    assert verdict(0.940, 0.926, 0.009) == {"gain_points": 1.4, "outcome": "better"}
    assert verdict(0.930, 0.926, 0.009)["outcome"] == "no real difference"
    assert verdict(0.910, 0.926, 0.009) == {"gain_points": -1.6, "outcome": "worse"}


def test_histories_from_a_run_in_pieces_are_joined_in_order(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    first.write_text(HEADER + "0,0.5,1.0,0.6,0.9\n1,0.6,0.8,0.7,0.7\n")
    second.write_text(HEADER + "2,0.7,0.6,0.8,0.5\n3,0.8,0.4,0.8,0.6\n")

    history = stitch_histories([first, second])

    assert history["epoch"] == [0, 1, 2, 3]
    assert history["val_loss"] == [0.9, 0.7, 0.5, 0.6]


def test_training_signs_read_the_best_epoch_and_loss_gap():
    history = {"loss": [1.0, 0.6, 0.3, 0.2], "val_loss": [0.9, 0.5, 0.45, 0.6]}
    signs = training_signs(history)
    assert signs["best_epoch"] == 3          # counted from 1
    assert signs["epochs_run"] == 4
    assert signs["loss_gap"] == pytest.approx(0.15)


def test_empty_history_of_a_stopped_run_has_no_training_signs(tmp_path):
    # P3-LC-ALL was stopped before its first epoch ended: history.csv is empty.
    empty = tmp_path / "history.csv"
    empty.write_text("", encoding="utf-8")
    assert training_signs(stitch_histories([empty])) == {}
