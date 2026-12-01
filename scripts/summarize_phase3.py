"""Summarize Phase 3: evaluate new checkpoints on validation, then compare runs.

Run from the project root, after pulling Qlirim's results and putting the
best checkpoints in checkpoints/:

    python scripts/summarize_phase3.py                # evaluate what's missing, then summarize
    python scripts/summarize_phase3.py --no-evaluate  # summarize existing results only

Each new checkpoint is evaluated once on the 5,946 validation videos (5-20
minutes each on a laptop CPU); results already in experiments/evaluation/
are reused. Writes to experiments/phase3/summary/:
    summary.md          the comparison table and the baseline/spread, for the log and report
    summary.csv         the same numbers, one row per run
    learning_curve.png  validation macro-F1 against the number of training videos
"""

import argparse
import csv
import json
import os
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_phase3 import RUNS, load_yaml  # noqa: E402
from src.gesture_recognition.evaluation.phase3_summary import (  # noqa: E402
    baseline_and_spread,
    stitch_histories,
    training_signs,
    verdict,
)

OUTPUT_DIR = Path("experiments/phase3/summary")
BASELINE_IDS = ("EXP-003", "P3-SEED-2", "P3-SEED-3")   # identical settings, 3 seeds
CNN_REFERENCE = "EXP-006"
CURVE_IDS = ("P3-LC-4000", "EXP-003", "P3-LC-16000", "P3-LC-ALL")

# What each run tests: (question, what changes from its reference model).
PURPOSE = {
    "EXP-003": ("spread", "none (seed 42), the chosen CNN-GRU"),
    "P3-SEED-2": ("spread", "seed 2"),
    "P3-SEED-3": ("spread", "seed 3"),
    "P3-LC-4000": ("1", "4,000 training videos"),
    "P3-LC-16000": ("1", "16,000 training videos"),
    "P3-LC-ALL": ("1", "all 23,786 training videos"),
    "P3-LR-COSINE": ("2", "learning rate lowered to 0 (cosine)"),
    "P3-DROPOUT-05": ("2", "dropout 0.5 at the end (was 0.3)"),
    "P3-FRAME-DROPOUT-05": ("2", "dropout 0.5 before the GRU"),
    "EXP-006": ("reference", "none, the chosen CNN"),
    "P3-CNN-ALL": ("fairness", "CNN on all 23,786 training videos"),
}

# Models trained before Phase 3 that the comparison needs.
REFERENCE_RUNS = [
    {"id": "EXP-003", "trainer": "cnn_gru", "train_videos": 8000,
     "checkpoint": "checkpoints/cnn_gru_EXP-003-retry-01-continuation-01_best.keras",
     # Trained in three pieces; together they cover epochs 1 to 20.
     "histories": ["experiments/cnn_gru_baseline/EXP-003-retry-01/history.csv",
                   "experiments/cnn_gru_baseline/EXP-003-retry-01-continuation-01/history.csv",
                   "experiments/cnn_gru_baseline/EXP-003-retry-01-continuation-02-local/history.csv"]},
    {"id": "EXP-006", "trainer": "cnn", "train_videos": 8000,
     "checkpoint": "checkpoints/cnn_baseline_EXP-006.keras",
     "histories": ["experiments/cnn_baseline/EXP-006/history.csv"]},
]


def phase3_runs():
    """The runs in run_phase3.py, with where their files land."""
    data_cfg = load_yaml("configs/data.yaml")
    with open(data_cfg["train_csv"], encoding="utf-8") as file:
        all_videos = sum(1 for _ in file) - 1
    runs = []
    for name, trainer in RUNS:
        cfg = load_yaml(f"configs/phase3/{name}")
        run_id = cfg["experiment_id"]
        prefix = "cnn_gru" if trainer == "cnn_gru" else "cnn_baseline"
        runs.append({"id": run_id, "trainer": trainer,
                     "train_videos": cfg["training"]["train_limit"] or all_videos,
                     "checkpoint": f"{cfg['checkpoint_dir']}/{prefix}_{run_id}.keras",
                     "histories": [f"{cfg['output_dir']}/{run_id}/history.csv"]})
    return runs


def metrics_path(run):
    """Same place run_evaluation.py uses: experiments/evaluation/<model>/validation/."""
    return Path("experiments/evaluation") / Path(run["checkpoint"]).stem / "validation" / "metrics.json"


def evaluate_missing(runs):
    from src.gesture_recognition.evaluation.evaluate import evaluate_model

    for run in runs:
        if Path(run["checkpoint"]).exists() and not metrics_path(run).exists():
            evaluate_model(run["checkpoint"], "validation", metrics_path(run).parent)


def collect(run):
    """One summary row: purpose, validation scores and training signs."""
    question, change = PURPOSE[run["id"]]
    row = {"run": run["id"], "trainer": run["trainer"], "question": question,
           "change": change, "train_videos": run["train_videos"]}
    if metrics_path(run).exists():
        metrics = json.loads(metrics_path(run).read_text(encoding="utf-8"))
        row.update(macro_f1=metrics["macro_f1"], ci_low=metrics["macro_f1_ci95"][0],
                   ci_high=metrics["macro_f1_ci95"][1], accuracy=metrics["accuracy"])
    if all(Path(path).exists() for path in run["histories"]):
        row.update(training_signs(stitch_histories(run["histories"])))
    return row


def add_verdicts(rows):
    """Compare each run with its reference; returns the CNN-GRU baseline and spread."""
    by_id = {row["run"]: row for row in rows}
    stats = baseline_and_spread([by_id[i]["macro_f1"] for i in BASELINE_IDS
                                 if "macro_f1" in by_id.get(i, {})])
    for row in rows:
        if "macro_f1" not in row or row["run"] in BASELINE_IDS + (CNN_REFERENCE,):
            continue
        # The CNN is compared with the CNN; there are no CNN seed repeats, so
        # the CNN-GRU's spread stands in for the CNN's.
        reference = (by_id[CNN_REFERENCE]["macro_f1"] if row["trainer"] == "cnn"
                     else stats["baseline"])
        row.update(verdict(row["macro_f1"], reference, stats["spread"]))
    return stats


def write_csv(rows, path):
    columns = ["run", "question", "change", "train_videos", "macro_f1", "ci_low", "ci_high",
               "accuracy", "gain_points", "outcome", "best_epoch", "epochs_run", "loss_gap"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, stats, path):
    status = (f"**Provisional:** only {stats['runs']} of 3 identical runs have results, so the "
              f"protocol's 1-point spread is used until the seed runs are in."
              if stats["provisional"] else
              f"Spread measured from {stats['runs']} identical runs (highest minus lowest).")
    lines = [
        "# Phase 3 summary (validation, 5,946 videos)", "",
        f"Generated {date.today().isoformat()} by `scripts/summarize_phase3.py`.", "",
        f"**Baseline (EXP-003 settings, 8,000 videos):** average macro-F1 "
        f"{stats['baseline']:.4f}; spread {stats['spread'] * 100:.2f} points. {status}", "",
        "A run is **better** if it beats its reference by more than the spread, **worse** if it "
        "falls below by more than the spread, otherwise **no real difference**. CNN-GRU runs are "
        "compared with the baseline; P3-CNN-ALL with CNN EXP-006, using the CNN-GRU's spread "
        "(no CNN seed repeats exist).", "",
        "| Run | Question | What changes | Train videos | Macro-F1 (95% interval) | vs reference "
        "| Verdict | Best epoch | Val - train loss at best |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        score = (f"{row['macro_f1']:.4f} ({row['ci_low']:.3f}-{row['ci_high']:.3f})"
                 if "macro_f1" in row else "no results yet")
        gain = f"{row['gain_points']:+.2f} pts" if "gain_points" in row else ""
        best = f"{row['best_epoch']} of {row['epochs_run']}" if "best_epoch" in row else ""
        gap = f"{row['loss_gap']:.3f}" if "loss_gap" in row else ""
        lines.append(f"| {row['run']} | {row['question']} | {row['change']} | "
                     f"{row['train_videos']:,} | {score} | {gain} | {row.get('outcome', '')} | "
                     f"{best} | {gap} |")
    lines += ["",
              "- **Best epoch:** the epoch with the lowest validation loss (the checkpoint kept). "
              "EXP-003's was 14 of 20; later means the model kept improving longer.",
              "- **Val - train loss:** the gap at the best epoch; smaller means less overfitting.",
              "- EXP-003 was trained in three pieces (restarted twice); the Phase 3 runs train in one go.",
              "- Learning curve: `learning_curve.png`."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_learning_curve(rows, path):
    """Macro-F1 against training videos, with 95% intervals; other seeds as grey dots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_id = {row["run"]: row for row in rows if "macro_f1" in row}
    points = sorted((by_id[i] for i in CURVE_IDS if i in by_id), key=lambda r: r["train_videos"])
    if not points:
        return False
    videos = [r["train_videos"] for r in points]
    scores = [r["macro_f1"] for r in points]
    errors = [[r["macro_f1"] - r["ci_low"] for r in points],
              [r["ci_high"] - r["macro_f1"] for r in points]]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.errorbar(videos, scores, yerr=errors, color="#257de0", marker="o", capsize=4,
                label="CNN-GRU (seed 42), 95% interval")
    seeds = [by_id[i] for i in ("P3-SEED-2", "P3-SEED-3") if i in by_id]
    if seeds:
        ax.scatter([r["train_videos"] for r in seeds], [r["macro_f1"] for r in seeds],
                   color="#9a9a9a", zorder=3, label="same settings, other seeds")
    for r in points:
        ax.annotate(f"{r['macro_f1']:.3f}", (r["train_videos"], r["macro_f1"]),
                    textcoords="offset points", xytext=(8, -12), fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(videos)
    ax.set_xticklabels([f"{v:,}" for v in videos])
    ax.minorticks_off()
    ax.set_xlabel("Training videos")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Does more training data help?")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Summarize the Phase 3 runs.")
    parser.add_argument("--no-evaluate", action="store_true",
                        help="don't evaluate new checkpoints; summarize existing results only")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)  # all paths in the configs are relative to the project root

    runs = REFERENCE_RUNS + phase3_runs()
    if not args.no_evaluate:
        evaluate_missing(runs)

    order = ["EXP-003", "P3-SEED-2", "P3-SEED-3", "P3-LC-4000", "P3-LC-16000", "P3-LC-ALL",
             "P3-LR-COSINE", "P3-DROPOUT-05", "P3-FRAME-DROPOUT-05", "EXP-006", "P3-CNN-ALL"]
    rows = sorted((collect(run) for run in runs), key=lambda r: order.index(r["run"]))
    stats = add_verdicts(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(rows, OUTPUT_DIR / "summary.csv")
    write_markdown(rows, stats, OUTPUT_DIR / "summary.md")
    curve = save_learning_curve(rows, OUTPUT_DIR / "learning_curve.png")

    print((OUTPUT_DIR / "summary.md").read_text(encoding="utf-8"))
    print(f"Saved to {OUTPUT_DIR}/" + (" (with learning_curve.png)" if curve else ""))


if __name__ == "__main__":
    main()
