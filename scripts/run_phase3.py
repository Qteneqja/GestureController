"""Run all Phase 3 CNN-GRU training runs, most important first.

Run from the project root, after pointing frames_folder in configs/data.yaml
at your extracted Jester frames:

    python scripts/run_phase3.py            # everything still to do
    python scripts/run_phase3.py --list     # show the runs and their status
    python scripts/run_phase3.py --only P3-LC-ALL P3-SEED-2

Safe to stop and start again: finished runs are skipped, and a run that was
cut off carries on from its last finished epoch. Each run's output is also
saved to experiments/phase3/<experiment_id>/train.log.
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINERS = {
    "cnn_gru": PROJECT_ROOT / "src/gesture_recognition/training/train_cnn_gru.py",
    "cnn": PROJECT_ROOT / "src/gesture_recognition/training/train_cnn.py",
}

# (settings file, trainer). Most important first, so stopping early still
# answers the main questions.
RUNS = [
    ("lc_all.yaml", "cnn_gru"),            # Q1: all 23,786 training videos
    ("lr_cosine.yaml", "cnn_gru"),         # Q2: lower the learning rate over time
    ("dropout_05.yaml", "cnn_gru"),        # Q2: more dropout at the end
    ("frame_dropout_05.yaml", "cnn_gru"),  # Q2: dropout earlier, before the GRU
    ("seed_2.yaml", "cnn_gru"),            # run-to-run spread (with EXP-003)
    ("seed_3.yaml", "cnn_gru"),            # run-to-run spread (with EXP-003)
    ("lc_16000.yaml", "cnn_gru"),          # learning curve
    ("lc_4000.yaml", "cnn_gru"),           # learning curve
    ("cnn_all.yaml", "cnn"),               # fairness: CNN on all videos, if P3-LC-ALL wins
]


def load_yaml(path):
    with open(PROJECT_ROOT / path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_status(config):
    """'done', 'cut off' (will resume) or 'to do'."""
    run_dir = PROJECT_ROOT / config["output_dir"] / config["experiment_id"]
    if (run_dir / "backup").exists():
        return "cut off"
    return "done" if (run_dir / "run_info.json").exists() else "to do"


def check_gpu():
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    print("TensorFlow", tf.__version__, "| GPU:", gpus or "NONE")
    return bool(gpus)


def missing_frames(data_config, train_videos):
    """Video folders without frames among the first train_videos and all validation."""
    # Same rule as dataset.frames_folder_from: the environment variable wins.
    frames = Path(os.environ.get("JESTER_FRAMES_FOLDER") or data_config["frames_folder"])
    missing = []
    for split, limit in [("train", train_videos), ("validation", None)]:
        with open(PROJECT_ROOT / data_config[f"{split}_csv"], encoding="utf-8", newline="") as file:
            ids = [row["video_id"] for row in csv.DictReader(file)][:limit]
        missing += [i for i in ids if not any((frames / i).glob("*.jpg"))]
    return missing


def train(config_path, config, trainer):
    """Run one training and copy its output into the run's train.log."""
    run_dir = PROJECT_ROOT / config["output_dir"] / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(TRAINERS[trainer]), "--config", str(config_path)]
    with open(run_dir / "train.log", "ab") as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            log.write(line)
    return process.wait()


def main():
    parser = argparse.ArgumentParser(description="Run the Phase 3 training runs.")
    parser.add_argument("--list", action="store_true", help="show the runs and stop")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these experiment IDs")
    parser.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow)")
    args = parser.parse_args()

    runs = [(f"configs/phase3/{name}", load_yaml(f"configs/phase3/{name}"), trainer)
            for name, trainer in RUNS]
    if args.only:
        runs = [run for run in runs if run[1]["experiment_id"] in args.only]

    for path, cfg, trainer in runs:
        limit = cfg["training"]["train_limit"] or "all"
        print(f"{cfg['experiment_id']:20} {run_status(cfg):8} {trainer:8} "
              f"train videos: {limit:<6} {path}")
    if args.list:
        return

    if not check_gpu() and not args.allow_cpu:
        sys.exit("No GPU found. TensorFlow only sees a GPU on Linux or WSL2, not plain Windows.")

    to_run = [run for run in runs if run_status(run[1]) != "done"]
    if not to_run:
        print("All runs are done.")
        return

    # Check the frames once, for the largest training set needed.
    data_config = load_yaml(to_run[0][1]["data_config"])
    largest = max((cfg["training"]["train_limit"] or float("inf")) for _, cfg, _ in to_run)
    missing = missing_frames(data_config, None if largest == float("inf") else int(largest))
    if missing:
        folder = os.environ.get("JESTER_FRAMES_FOLDER") or data_config["frames_folder"]
        sys.exit(f"{len(missing)} videos have no frames in {folder}, e.g. {missing[:5]}. "
                 "Fix frames_folder in configs/data.yaml or set JESTER_FRAMES_FOLDER.")

    for path, cfg, trainer in to_run:
        print(f"\n===== {cfg['experiment_id']} ({path}) =====", flush=True)
        if train(path, cfg, trainer) != 0:
            sys.exit(f"{cfg['experiment_id']} failed; see its train.log. "
                     "Running this script again resumes it.")
    print("\nAll Phase 3 runs finished.")


if __name__ == "__main__":
    main()
