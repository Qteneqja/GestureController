"""Continue a training run after a disconnect (e.g. Colab's time limit).

Keras's BackupAndRestore saves the model and optimizer after every epoch and
restores them when the same run is started again. It does not restore our
other callbacks, so this module also rebuilds their state from history.csv:
- the best checkpoint keeps its best val_loss, so a worse epoch can't replace it;
- early stopping keeps its best score and patience count;
- history.csv keeps the epochs from before the disconnect.
"""

import csv
import json
from pathlib import Path

import keras


def backup_epoch(backup_dir):
    """Epochs finished before the disconnect, or 0 for a fresh run."""
    metadata = Path(backup_dir) / "training_metadata.json"
    if not metadata.exists():
        return 0
    with open(metadata, encoding="utf-8") as file:
        return json.load(file)["epoch"]


def read_history(history_path, epochs=None):
    """history.csv as {column: [values]}, keeping only the first `epochs` rows."""
    with open(history_path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if epochs is not None:
        rows = rows[:epochs]
    return {key: [float(row[key]) for row in rows] for key in rows[0]} if rows else {}


def trim_history(history_path, epochs):
    """Drop rows for epochs the backup doesn't include, so none appear twice."""
    # Read as CSV rows, not lines: on Windows Keras leaves blank lines between rows.
    with open(history_path, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.reader(file) if row]
    with open(history_path, "w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(rows[:epochs + 1])  # header + epochs


class ResumableEarlyStopping(keras.callbacks.EarlyStopping):
    """Early stopping that carries on from an earlier, interrupted run.

    `previous_val_loss` lists val_loss for the epochs already finished.
    `best_model_path` is the best checkpoint saved so far; its weights are what
    early stopping restores at the end, as in an uninterrupted run.
    """

    def __init__(self, previous_val_loss=(), best_model_path=None, **kwargs):
        super().__init__(**kwargs)
        self.previous_val_loss = list(previous_val_loss)
        self.best_model_path = best_model_path

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if not self.previous_val_loss:
            return
        best_index = min(range(len(self.previous_val_loss)),
                         key=self.previous_val_loss.__getitem__)
        self.best = self.previous_val_loss[best_index]
        self.best_epoch = best_index
        # Epochs since the best one, counted as if the run never stopped.
        self.wait = len(self.previous_val_loss) - 1 - best_index
        if self.restore_best_weights and self.best_model_path:
            self.best_weights = keras.models.load_model(self.best_model_path).get_weights()
