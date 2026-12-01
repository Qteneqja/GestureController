"""Scores, confidence intervals and the model comparison test.

Pure NumPy, scikit-learn and SciPy, so everything here can be tested
without TensorFlow. The rules (main metric, bootstrap, McNemar) come from
the team's evaluation protocol, "Evaluation Protocol: CNN vs CNN-GRU".
"""

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.gesture_recognition.training.analyze_cnn import (
    confusion_counts,
    summarize_errors,
)

# Fixed so that anyone rerunning the evaluation gets the same intervals.
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 2000


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, num_classes=7):
    """Unweighted mean of the per-gesture F1 scores (the main metric).

    `labels` pins the class list. Without it, a gesture that happens to be
    missing from a small sample would silently drop out of the average.
    """
    return float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                          average="macro", zero_division=0))


def per_class_scores(y_true, y_pred, class_names):
    """Precision, recall and F1 for each gesture."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0)
    return [
        {
            "gesture": name,
            "videos": int(support[i]),
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
        }
        for i, name in enumerate(class_names)
    ]


def bootstrap_ci(y_true, y_pred, metric, n_resamples=BOOTSTRAP_RESAMPLES,
                 seed=BOOTSTRAP_SEED, level=0.95):
    """Percentile confidence interval for `metric(y_true, y_pred)`.

    The model stays fixed and only its predictions are resampled: draw as
    many videos as there are, with replacement, score them, repeat, then
    take the middle 95% of the scores (Raschka 2022, "Method 3").
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.integers(0, n, size=n)
        scores[i] = metric(y_true[sample], y_pred[sample])
    tail = (1 - level) / 2 * 100
    return float(np.percentile(scores, tail)), float(np.percentile(scores, 100 - tail))


def mcnemar_exact(y_true, pred_a, pred_b):
    """Compare two models on the same videos (McNemar's exact test).

    Only the videos where exactly one model is right carry information.
    If the models were equally good, those disagreements would split 50/50,
    so the p-value is a two-sided binomial test on that split
    (Raschka 2018, sections 4.3 and 4.4).
    """
    y_true = np.asarray(y_true)
    a_right = np.asarray(pred_a) == y_true
    b_right = np.asarray(pred_b) == y_true

    only_a = int(np.sum(a_right & ~b_right))
    only_b = int(np.sum(~a_right & b_right))
    disagreements = only_a + only_b
    p_value = 1.0 if disagreements == 0 else binomtest(only_a, disagreements, 0.5).pvalue

    return {
        "both_correct": int(np.sum(a_right & b_right)),
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": int(np.sum(~a_right & ~b_right)),
        "p_value": float(p_value),
    }


def evaluation_report(y_true, y_pred, class_names, n_resamples=BOOTSTRAP_RESAMPLES,
                      seed=BOOTSTRAP_SEED):
    """Everything the protocol asks for, for one model on one split."""
    num_classes = len(class_names)
    matrix = confusion_counts(y_true, y_pred, num_classes)
    errors = summarize_errors(matrix, class_names)

    def f1_metric(t, p):
        return macro_f1(t, p, num_classes)

    return {
        "videos": len(y_true),
        "macro_f1": round(macro_f1(y_true, y_pred, num_classes), 4),
        "macro_f1_ci95": [round(x, 4) for x in bootstrap_ci(
            y_true, y_pred, f1_metric, n_resamples, seed)],
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "accuracy_ci95": [round(x, 4) for x in bootstrap_ci(
            y_true, y_pred, accuracy, n_resamples, seed)],
        "bootstrap": {"resamples": n_resamples, "seed": seed},
        "per_class": per_class_scores(y_true, y_pred, class_names),
        # Error types reuse Anika's definitions from analyze_cnn.py.
        "errors": {key: errors[key] for key in (
            "total_errors", "direction_errors", "hand_shape_errors",
            "direction_share_of_errors", "hand_shape_share_of_errors",
            "top_mixups")},
        "confusion_matrix": matrix.tolist(),
    }
