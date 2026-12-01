"""Tests for running a checkpoint over a split and saving the results.

The end-to-end test builds a tiny model and fake Jester frames, so it needs
TensorFlow but no real data.

Run from the project root:
    python -m pytest tests/test_evaluate.py
"""

import csv
import json
import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.evaluation.evaluate import (  # noqa: E402
    compare_predictions,
    evaluate_model,
    model_input_settings,
)

CLASS_FILE = project_root / "config" / "gesture_classes.json"


def test_frame_count_and_image_size_come_from_the_model():
    class FakeModel:
        input_shape = (None, 8, 100, 176, 3)   # frames, height, width, channels
    assert model_input_settings(FakeModel()) == (8, (176, 100))


def write_predictions(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "true_id", "predicted_id", "confidence"])
        writer.writerows(rows)


def test_compare_refuses_different_videos(tmp_path):
    write_predictions(tmp_path / "a.csv", [["1", 0, 0, 0.9], ["2", 1, 1, 0.9]])
    write_predictions(tmp_path / "b.csv", [["1", 0, 0, 0.9], ["3", 1, 1, 0.9]])
    with pytest.raises(ValueError):
        compare_predictions(tmp_path / "a.csv", tmp_path / "b.csv")


def test_test_split_needs_explicit_permission(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        evaluate_model("unused.keras", "test", tmp_path)


def make_fake_split(folder, num_videos=3, frames=5, size=(20, 16)):
    """Fake Jester folders (JPG frames) plus a split CSV and a data config."""
    from PIL import Image

    frames_folder = folder / "frames"
    rows = []
    for video in range(num_videos):
        video_folder = frames_folder / str(100 + video)
        video_folder.mkdir(parents=True)
        for frame in range(frames):
            Image.new("RGB", size, (video * 60, frame * 40, 90)).save(
                video_folder / f"{frame + 1:05d}.jpg")
        rows.append([str(100 + video), "Swiping Left", video % 7])

    split_csv = folder / "validation.csv"
    with open(split_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "gesture", "class_id"])
        writer.writerows(rows)

    config = folder / "data.yaml"
    config.write_text(
        f'frames_folder: "{frames_folder.as_posix()}"\n'
        f'validation_csv: "{split_csv.as_posix()}"\n'
        f'test_csv: "{split_csv.as_posix()}"\n'
        f'class_mapping: "{CLASS_FILE.as_posix()}"\n'
        "batch_size: 2\n", encoding="utf-8")
    return config


def tiny_model(path, frames=4, height=16, width=20):
    import keras

    # Width and height differ on purpose, to catch any mix-up between them.
    model = keras.Sequential([
        keras.Input((frames, height, width, 3)),
        keras.layers.GlobalAveragePooling3D(),
        keras.layers.Dense(7, activation="softmax"),
    ])
    model.save(path)
    return model


def test_evaluate_end_to_end(tmp_path):
    config = make_fake_split(tmp_path)
    model_path = tmp_path / "tiny.keras"
    tiny_model(model_path)

    metrics = evaluate_model(model_path, "validation", tmp_path / "out", config,
                             n_resamples=20)

    with open(tmp_path / "out" / "predictions.csv", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    assert [p["video_id"] for p in predictions] == ["100", "101", "102"]
    assert metrics["frames_per_clip"] == 4
    assert metrics["image_size"] == [20, 16]
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["model_size"]["sha256"] == metrics["model_size"]["sha256"]
    assert (tmp_path / "out" / "confusion_matrix.png").exists()
