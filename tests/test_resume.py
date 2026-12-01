"""Tests for resuming a cut-off training run.

Run from the project root:
    python -m pytest tests/test_resume.py
"""

import json
import sys
from pathlib import Path

import keras

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.training.resume import (  # noqa: E402
    ResumableEarlyStopping,
    backup_epoch,
    read_history,
    trim_history,
)

HEADER = "epoch,accuracy,loss,val_accuracy,val_loss"


def test_backup_epoch_is_0_without_a_backup_and_read_from_it_otherwise(tmp_path):
    assert backup_epoch(tmp_path / "backup") == 0

    (tmp_path / "backup").mkdir()
    (tmp_path / "backup" / "training_metadata.json").write_text(json.dumps({"epoch": 3, "batch": -1}))
    assert backup_epoch(tmp_path / "backup") == 3


def test_trim_history_keeps_only_backed_up_epochs_even_with_windows_blank_lines(tmp_path):
    # Keras on Windows writes \r\r\n, which reads as a blank line after every row.
    rows = [HEADER] + [f"{e},0.5,1.0,0.5,{1.0 - e / 10}" for e in range(4)]
    path = tmp_path / "history.csv"
    path.write_bytes("\r\r\n".join(rows).encode() + b"\r\r\n")

    trim_history(path, 2)
    history = read_history(path)

    assert history["epoch"] == [0.0, 1.0]
    assert history["val_loss"] == [1.0, 0.9]


def test_early_stopping_carries_on_from_the_earlier_run():
    # Best was epoch 2 (index 1), and one epoch has passed since.
    stopper = ResumableEarlyStopping(previous_val_loss=[1.0, 0.8, 0.9],
                                     monitor="val_loss", patience=3)
    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
    model.stop_training = False  # set by fit() during real training
    stopper.set_model(model)
    stopper.on_train_begin()
    assert (stopper.best, stopper.best_epoch, stopper.wait) == (0.8, 1, 1)

    # Two more epochs without improvement reach the patience of 3.
    stopper.on_epoch_end(3, {"val_loss": 0.85})
    assert not stopper.model.stop_training
    stopper.on_epoch_end(4, {"val_loss": 0.86})
    assert stopper.model.stop_training


def test_early_stopping_without_earlier_epochs_starts_fresh():
    stopper = ResumableEarlyStopping(monitor="val_loss", patience=3)
    stopper.on_train_begin()
    assert (stopper.best, stopper.wait) == (None, 0)
