"""Confidence threshold vs accuracy, from a saved predictions.csv.

The webcam app only acts when the model is at least `confidence_threshold`
sure (0.80 in configs/inference.yaml). A higher threshold means the model
answers less often (lower coverage) but is right more often when it does.
Goodfellow et al. (Deep Learning, 11.1) call this trading coverage for
accuracy. Measuring it shows whether 0.80 is a sensible setting.

No model is run here: everything comes from predictions.csv.
"""

import csv

import numpy as np

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
APP_THRESHOLD = 0.8
NO_GESTURE_ID = 6  # "No gesture" maps to no_action (config/gesture_classes.json)


def read_confidences(path):
    """True IDs, predicted IDs and confidence for every video in predictions.csv."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return (np.array([int(r["true_id"]) for r in rows]),
            np.array([int(r["predicted_id"]) for r in rows]),
            np.array([float(r["confidence"]) for r in rows]))


def threshold_table(y_true, y_pred, confidence, thresholds=THRESHOLDS,
                    no_action_id=NO_GESTURE_ID):
    """One row per threshold.

    coverage                 share of videos the model answers (confident enough)
    accuracy_when_answering  share of those answers that are right
    wrong_commands           share of all videos where the app would fire the
                             wrong command: answered, wrong, and the predicted
                             gesture is an action (predicting "No gesture" does nothing)
    """
    y_true, y_pred, confidence = (np.asarray(a) for a in (y_true, y_pred, confidence))
    total = len(y_true)
    rows = []
    for threshold in thresholds:
        answered = confidence >= threshold
        right = answered & (y_pred == y_true)
        wrong_command = answered & (y_pred != y_true) & (y_pred != no_action_id)
        n_answered = int(answered.sum())
        rows.append({
            "threshold": threshold,
            "coverage": round(n_answered / total, 4),
            "accuracy_when_answering": (round(int(right.sum()) / n_answered, 4)
                                        if n_answered else None),
            "wrong_commands": round(int(wrong_command.sum()) / total, 4),
        })
    return rows


def save_threshold_png(rows, path, title, app_threshold=APP_THRESHOLD):
    """Coverage and accuracy against the threshold, with the app's setting marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Two series from the validated categorical palette (blue, orange); text
    # stays in text colours, and each line is labelled directly.
    blue, orange, text, muted = "#257de0", "#f47230", "#191919", "#666666"
    x = [r["threshold"] for r in rows]
    series = [("Accuracy when answering", [r["accuracy_when_answering"] for r in rows], blue),
              ("Coverage (share answered)", [r["coverage"] for r in rows], orange)]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, values, colour in series:
        ax.plot(x, [v * 100 for v in values], color=colour, linewidth=2,
                marker="o", markersize=6, label=label)
        ax.annotate(f"{label}\n{values[-1]:.1%}", (x[-1], values[-1] * 100),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=text)

    ax.axvline(app_threshold, color=muted, linestyle="--", linewidth=1)
    ax.text(app_threshold, ax.get_ylim()[1], " app setting (0.80)", va="top",
            fontsize=9, color=muted)

    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("% of videos")
    ax.set_title(title, color=text, fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.set_xticks(x, [f"{t:.2f}" for t in x])
    ax.set_xlim(min(x) - 0.02, max(x) + 0.16)  # room for the end labels
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
