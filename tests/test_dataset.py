"""Tests for the shared data loader.

Builds a few fake Jester videos (JPG frames) so no real data is needed.

Run from the project root:
    python -m pytest tests/test_dataset.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.gesture_recognition.data.dataset import make_tf_dataset  # noqa: E402
from src.gesture_recognition.data.preprocessing import load_sequence  # noqa: E402

SIZE = (20, 16)  # width, height: different on purpose, to catch mix-ups


@pytest.fixture
def fake_split(tmp_path):
    """Five fake videos with random pixels, and a split CSV listing them."""
    from PIL import Image

    rng = np.random.default_rng(0)
    frames_folder = tmp_path / "frames"
    rows = []
    for video in range(5):
        folder = frames_folder / str(200 + video)
        folder.mkdir(parents=True)
        for frame in range(6):
            pixels = rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{frame + 1:05d}.jpg")
        rows.append([str(200 + video), "Swiping Left", video])

    csv_path = tmp_path / "split.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "gesture", "class_id"])
        writer.writerows(rows)
    return csv_path, frames_folder


def clips_and_labels(dataset):
    clips, labels = [], []
    for batch_clips, batch_labels in dataset:
        clips.append(batch_clips.numpy())
        labels.extend(batch_labels.numpy().tolist())
    return np.concatenate(clips), labels


def test_validation_clips_are_unchanged_and_in_csv_order(fake_split):
    csv_path, frames_folder = fake_split
    dataset = make_tf_dataset(csv_path, frames_folder, batch_size=2,
                              num_frames=4, image_size=SIZE)
    clips, labels = clips_and_labels(dataset)

    assert labels == [0, 1, 2, 3, 4]
    assert clips.shape == (5, 4, SIZE[1], SIZE[0], 3)
    for i, video in enumerate(range(200, 205)):
        expected = load_sequence(frames_folder / str(video), num_frames=4, image_size=SIZE)
        np.testing.assert_array_equal(clips[i], expected)


def test_training_with_a_seed_is_repeatable(fake_split):
    csv_path, frames_folder = fake_split

    def first_epoch():
        dataset = make_tf_dataset(csv_path, frames_folder, batch_size=5, training=True,
                                  num_frames=4, image_size=SIZE, seed=7)
        return clips_and_labels(dataset)

    clips_a, labels_a = first_epoch()
    clips_b, labels_b = first_epoch()
    assert labels_a == labels_b
    np.testing.assert_array_equal(clips_a, clips_b)


def test_augmentation_changes_every_epoch(fake_split):
    csv_path, frames_folder = fake_split
    dataset = make_tf_dataset(csv_path, frames_folder, batch_size=5, training=True,
                              num_frames=4, image_size=SIZE, seed=7)
    epoch_1, labels_1 = clips_and_labels(dataset)
    epoch_2, labels_2 = clips_and_labels(dataset)

    # Compare each video with itself across epochs (the shuffle may reorder them).
    first = {label: clip for label, clip in zip(labels_1, epoch_1)}
    second = {label: clip for label, clip in zip(labels_2, epoch_2)}
    assert any(not np.array_equal(first[k], second[k]) for k in first)


def test_augmented_values_stay_between_0_and_1(fake_split):
    csv_path, frames_folder = fake_split
    dataset = make_tf_dataset(csv_path, frames_folder, batch_size=5, training=True,
                              num_frames=4, image_size=SIZE, seed=3)
    clips, _ = clips_and_labels(dataset)
    assert clips.min() >= 0.0 and clips.max() <= 1.0


def test_frames_folder_comes_from_settings_by_default(monkeypatch):
    from src.gesture_recognition.data.dataset import frames_folder_from

    monkeypatch.delenv("JESTER_FRAMES_FOLDER", raising=False)
    assert frames_folder_from({"frames_folder": "C:/JesterData/frames"}) == "C:/JesterData/frames"


def test_frames_folder_environment_variable_wins(monkeypatch):
    from src.gesture_recognition.data.dataset import frames_folder_from

    monkeypatch.setenv("JESTER_FRAMES_FOLDER", "/content/jester_frames")
    assert frames_folder_from({"frames_folder": "C:/JesterData/frames"}) == "/content/jester_frames"
