import csv
import os
from pathlib import Path

import numpy as np

from .preprocessing import load_sequence

# Set this environment variable to use a different frames folder without
# editing configs/data.yaml, e.g. on another computer or on Colab.
FRAMES_FOLDER_ENV = "JESTER_FRAMES_FOLDER"


def frames_folder_from(settings):
    """The extracted Jester frames folder.

    JESTER_FRAMES_FOLDER wins when it is set; otherwise frames_folder from
    the data settings (configs/data.yaml) is used.
    """
    return os.environ.get(FRAMES_FOLDER_ENV) or settings["frames_folder"]


def read_split(csv_path):
    """Video IDs and class IDs from a split CSV, in file order."""
    with open(csv_path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [row["video_id"] for row in rows], [int(row["class_id"]) for row in rows]


def load_clip(video_folder, augment=False, rng=None, num_frames=16,
              image_size=(112, 112)):
    """Load one video, rotating and brightening it when augmenting.

    Returns the frames plus the contrast and saturation factors, which
    make_tf_dataset applies afterwards with TensorFlow. Random values are
    drawn in the original order: rotation, brightness, contrast, saturation.
    Each clip uses one setting for all its frames, to keep the motion consistent.
    """
    rotation_angle = rng.uniform(-5.0, 5.0) if augment else 0.0
    sequence = load_sequence(video_folder, num_frames=num_frames,
                             image_size=image_size, rotation_angle=rotation_angle)
    if not augment:
        return sequence, np.float32(1.0), np.float32(1.0)

    brightness = np.float32(rng.uniform(0.8, 1.2))
    contrast = np.float32(rng.uniform(0.9, 1.1))
    saturation = np.float32(rng.uniform(0.9, 1.1))
    return np.clip(sequence * brightness, 0.0, 1.0), contrast, saturation


def make_tf_dataset(csv_path, frames_folder, batch_size=8, training=False,
                    num_frames=16, image_size=(112, 112), seed=None):
    """Prepare video batches for TensorFlow.

    Videos load in parallel on all CPU cores, and the next batch is prepared
    while the model trains on the current one. Clips still come out in the
    CSV's order (before the small training shuffle), so taking the first N
    batches still means the first N videos.

    In training, every clip gets its own random seed for augmentation, new
    each epoch. With `seed` set (or keras.utils.set_random_seed called
    first), reruns produce exactly the same clips.
    """
    import tensorflow as tf

    video_ids, labels = read_split(csv_path)
    folders = [str(Path(frames_folder) / video_id) for video_id in video_ids]
    dataset = tf.data.Dataset.from_tensor_slices((folders, labels))

    if training:
        clip_seeds = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=True)
        dataset = tf.data.Dataset.zip(dataset, clip_seeds).map(
            lambda pair, clip_seed: (pair[0], pair[1], clip_seed))
    else:
        dataset = dataset.map(lambda folder, label: (folder, label, tf.constant(0, tf.int64)))

    def load(folder, clip_seed):
        # Runs in plain Python (Pillow and NumPy) on several threads at once.
        rng = np.random.default_rng(int(clip_seed) % 2**63) if training else None
        return load_clip(folder.decode(), training, rng, num_frames, image_size)

    def load_and_augment(folder, label, clip_seed):
        frames, contrast, saturation = tf.numpy_function(
            load, [folder, clip_seed], [tf.float32, tf.float32, tf.float32])
        frames.set_shape((num_frames, image_size[1], image_size[0], 3))
        if training:
            frames = tf.clip_by_value(tf.image.adjust_contrast(frames, contrast), 0.0, 1.0)
            frames = tf.clip_by_value(tf.image.adjust_saturation(frames, saturation), 0.0, 1.0)
        return frames, tf.cast(label, tf.int32)

    # Parallel loading keeps the output order the same as the CSV.
    dataset = dataset.map(load_and_augment, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(buffer_size=32, seed=42)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def dataset_from_config(split, config_path="configs/data.yaml", seed=None):
    """Build a dataset using our shared settings."""
    import yaml

    if split not in ["train", "validation", "test"]:
        raise ValueError("Choose train, validation or test")

    with open(config_path, encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    return make_tf_dataset(
        csv_path=settings[f"{split}_csv"],
        frames_folder=frames_folder_from(settings),
        batch_size=settings["batch_size"],
        training=(split == "train"),
        num_frames=settings["num_frames"],
        image_size=tuple(settings["image_size"]),
        seed=seed,
    )
