"""The sums behind the Phase 3 summary: baseline, run-to-run spread, verdicts.

Protocol rule: a change counts only if its gain is bigger than the spread
between identical runs. Here:
- baseline = the average validation macro-F1 of the identical runs
  (EXP-003 and its seed repeats);
- spread   = highest minus lowest of those runs;
- a run is "better" when (its macro-F1 - baseline) > spread, "worse" when
  it is below the baseline by more than the spread, and otherwise
  "no real difference".
With fewer than 3 identical runs the spread is not measured yet, so the
protocol's fallback of 1 point is used and the result is marked provisional.

Scores are macro-F1 between 0 and 1; gains and spreads are reported in
points (1 point = 0.01).
"""

import numpy as np

from src.gesture_recognition.training.resume import read_history

FALLBACK_SPREAD = 0.01   # the protocol's 1 point, used until 3 runs exist
RUNS_FOR_SPREAD = 3


def stitch_histories(paths):
    """One history from several history.csv files of the same run, in order.

    EXP-003 was trained in pieces (a retry and two continuations), each with
    its own history.csv; together they cover epochs 1 to 20.
    """
    history = {}
    for path in paths:
        for key, values in read_history(path).items():
            history.setdefault(key, []).extend(values)
    return history


def training_signs(history):
    """The overfitting signs from question 2, read from one run's history.

    best_epoch: the epoch with the lowest validation loss (counted from 1),
        which is the checkpoint we keep. Later than about 11 = improving longer.
    loss_gap: validation loss minus training loss at that epoch. Smaller =
        the model fits the training videos less tightly than the new ones.

    A run stopped before its first epoch ended leaves an empty history.csv
    (P3-LC-ALL); it has no training signs, so nothing is returned.
    """
    if not history.get("val_loss"):
        return {}
    best = int(np.argmin(history["val_loss"]))
    return {
        "best_epoch": best + 1,
        "epochs_run": len(history["val_loss"]),
        "loss_gap": float(history["val_loss"][best] - history["loss"][best]),
    }


def baseline_and_spread(scores):
    """Baseline (average), spread (highest - lowest) and whether it's provisional."""
    if not scores:
        raise ValueError("No baseline runs have results yet.")
    provisional = len(scores) < RUNS_FOR_SPREAD
    spread = FALLBACK_SPREAD if provisional else max(scores) - min(scores)
    return {"baseline": float(np.mean(scores)), "spread": float(spread),
            "runs": len(scores), "provisional": provisional}


def verdict(score, baseline, spread):
    """Gain over the baseline in points, and what it means against the spread."""
    gain = score - baseline
    if gain > spread:
        outcome = "better"
    elif gain < -spread:
        outcome = "worse"
    else:
        outcome = "no real difference"
    return {"gain_points": round(gain * 100, 2), "outcome": outcome}
