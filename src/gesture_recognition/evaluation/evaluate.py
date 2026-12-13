"""Run a saved model over a split and save everything needed to judge it.

Saves to the output folder:
    predictions.csv       one row per video: true and predicted gesture, confidence
    metrics.json          scores with 95% intervals, error types, size, run details
    confusion_matrix.csv  counts: rows = true gesture, columns = predicted gesture
    confusion_matrix.png  the same matrix as percentages per row

predictions.csv is the important one. The statistics (intervals, McNemar)
are computed from it, so they can be redone without running the model again.
"""

import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.gesture_recognition.evaluation.latency import model_size
from src.gesture_recognition.evaluation.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    evaluation_report,
    mcnemar_exact,
)
from src.gesture_recognition.training.analyze_cnn import (
    load_class_names,
    save_matrix_png,
)

SPLITS = ("validation", "test")


def model_input_settings(model):
    """Frame count and image size the model expects, read from the model.

    Taking these from the model (not from configs/data.yaml) means an
    8-frame checkpoint is fed 8 frames without anyone editing a config.
    Keras shape is (batch, frames, height, width, 3); the data loader
    wants image_size as (width, height), like Pillow.
    """
    _, frames, height, width, _ = model.input_shape
    return int(frames), (int(width), int(height))


def read_split(csv_path):
    """Video IDs and true class IDs, in file order (the loader's order)."""
    with open(csv_path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [r["video_id"] for r in rows], [int(r["class_id"]) for r in rows]


def predict_probabilities(model, dataset):
    """Class probabilities and true labels for every clip, in dataset order."""
    probabilities, labels = [], []
    for batch_number, (clips, batch_labels) in enumerate(dataset, start=1):
        probabilities.append(model.predict_on_batch(clips))
        labels.extend(np.asarray(batch_labels).tolist())
        if batch_number % 100 == 0:
            print(f"  {len(labels)} videos done")
    return np.concatenate(probabilities), labels


def run_info(model_path):
    """Who/what/where of a run, so a result can be reproduced or questioned."""
    import keras
    import tensorflow as tf

    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        # Uncommitted changes mean the commit alone does not describe the code.
        "git_uncommitted_changes": git("status", "--porcelain") not in ("", "unknown"),
        "model_path": str(model_path),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "machine": f"{platform.system()} {platform.release()}, {platform.processor()}",
    }


def write_predictions(path, video_ids, y_true, probabilities):
    y_pred = probabilities.argmax(axis=1)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "true_id", "predicted_id", "confidence"])
        for video_id, true, pred, probs in zip(video_ids, y_true, y_pred, probabilities):
            writer.writerow([video_id, true, int(pred), round(float(probs[pred]), 4)])


def read_predictions(path):
    """Returns (video_ids, true_ids, predicted_ids) from a predictions.csv."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return ([r["video_id"] for r in rows],
            np.array([int(r["true_id"]) for r in rows]),
            np.array([int(r["predicted_id"]) for r in rows]))


def write_confusion_csv(path, matrix, class_names):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true \\ predicted"] + class_names)
        for name, row in zip(class_names, matrix):
            writer.writerow([name] + list(row))


def evaluate_model(model_path, split, output_dir, data_config="configs/data.yaml",
                   limit=None, allow_test=False, n_resamples=BOOTSTRAP_RESAMPLES,
                   seed=BOOTSTRAP_SEED):
    """Evaluate one checkpoint on one split and save the results. Returns metrics."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    # The protocol allows one test run per final model, after settings are
    # frozen. Asking for it explicitly prevents a test run by accident.
    if split == "test" and not allow_test:
        raise ValueError("The test set is reserved for the final evaluation. "
                         "Pass allow_test=True (--allow-test) only for that run.")

    import keras
    import yaml
    from src.gesture_recognition.data.dataset import frames_folder_from, make_tf_dataset

    with open(data_config, encoding="utf-8") as file:
        data_cfg = yaml.safe_load(file)
    class_names = load_class_names(data_cfg["class_mapping"])

    model = keras.models.load_model(model_path, compile=False)
    num_frames, image_size = model_input_settings(model)
    split_csv = data_cfg[f"{split}_csv"]
    video_ids, csv_labels = read_split(split_csv)

    # training=False: no augmentation and no shuffling, so clips arrive in
    # the CSV's order and each prediction can be matched to its video ID.
    dataset = make_tf_dataset(split_csv, frames_folder_from(data_cfg),
                              batch_size=data_cfg["batch_size"], training=False,
                              num_frames=num_frames, image_size=image_size)
    if limit:
        dataset = dataset.take(int(np.ceil(limit / data_cfg["batch_size"])))

    print(f"Evaluating {model_path} on {split} ({num_frames} frames per clip)...")
    probabilities, y_true = predict_probabilities(model, dataset)
    video_ids = video_ids[:len(y_true)]
    if y_true != csv_labels[:len(y_true)]:
        raise RuntimeError("Loader order does not match the split CSV; "
                           "predictions cannot be matched to video IDs.")

    y_pred = probabilities.argmax(axis=1).tolist()
    metrics = evaluation_report(y_true, y_pred, class_names, n_resamples, seed)
    metrics.update({
        "split": split,
        "frames_per_clip": num_frames,
        "image_size": list(image_size),
        "model_size": model_size(model, model_path),
        "run_info": run_info(model_path),
    })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(output_dir / "predictions.csv", video_ids, y_true, probabilities)
    write_confusion_csv(output_dir / "confusion_matrix.csv",
                        metrics["confusion_matrix"], class_names)
    save_matrix_png(np.array(metrics["confusion_matrix"]), class_names,
                    output_dir / "confusion_matrix.png",
                    f"{Path(model_path).stem}, {split} "
                    f"(macro-F1 {metrics['macro_f1']:.3f})")
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print_summary(metrics)
    print(f"\nResults saved to {output_dir}")
    return metrics


def compare_predictions(path_a, path_b):
    """McNemar's test between two models' predictions.csv files."""
    ids_a, true_a, pred_a = read_predictions(path_a)
    ids_b, true_b, pred_b = read_predictions(path_b)
    # The test is only valid on the same videos with the same labels.
    if ids_a != ids_b or not np.array_equal(true_a, true_b):
        raise ValueError("The two files must cover the same videos in the same order.")

    result = mcnemar_exact(true_a, pred_a, pred_b)
    return {"model_a": str(path_a), "model_b": str(path_b),
            "videos": len(ids_a), **result}


def print_summary(metrics):
    low, high = metrics["macro_f1_ci95"]
    print(f"\nMacro-F1: {metrics['macro_f1']:.4f}  (95% CI {low:.4f} to {high:.4f})")
    low, high = metrics["accuracy_ci95"]
    print(f"Accuracy: {metrics['accuracy']:.2%}  (95% CI {low:.2%} to {high:.2%}) "
          f"on {metrics['videos']} videos")
    print("\nPer gesture (precision / recall / F1):")
    for row in metrics["per_class"]:
        print(f"  {row['gesture']:<27} {row['precision']:.3f} / "
              f"{row['recall']:.3f} / {row['f1']:.3f}")
    errors = metrics["errors"]
    print(f"\nOf {errors['total_errors']} mistakes: "
          f"{errors['direction_errors']} wrong direction, "
          f"{errors['hand_shape_errors']} wrong hand shape")
