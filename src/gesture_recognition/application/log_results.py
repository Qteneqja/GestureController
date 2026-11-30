"""Read webcam test logs and count results per session.

Used by the Streamlit Results tab. Works on the logs already in the repo
(experiments/webcam_live/*/logs) and on new local logs
(data/webcam_tests/logs).

How a session is scored:
  - The target gesture comes from the JSON file ("target_gesture", saved
    by the Streamlit test mode) or, for older logs, from the session name
    (e.g. "gru002_swipe_left_x5" -> swipe_left).
  - correct = commands fired that match the target gesture
  - wrong   = commands fired that do not match
  - For "talking" sessions every fired command is a false trigger.

These are counts from the logs. The READMEs report counts made by the
tester, which can differ slightly (for example a try that fired twice).
"""

import csv
import json
import re
from pathlib import Path

import numpy as np

# Session-name key -> (display name, command it should fire)
GESTURES = {
    "swipe_right": ("Swipe Right", "next_slide"),
    "swipe_left": ("Swipe Left", "previous_slide"),
    "two_fingers_right": ("Two Fingers Right", "next_tab"),
    "two_fingers_left": ("Two Fingers Left", "previous_tab"),
    "thumb_up": ("Thumb Up", "start_presentation"),
    "stop_sign": ("Stop Sign", "pause_or_end_presentation"),
    "talking": ("Talking (false triggers)", None),
}


def find_target(session_name, info):
    """Return the gesture key for a session, or None if it can't be told."""
    target = info.get("target_gesture")
    if target in GESTURES:
        return target
    name = session_name.lower()
    # Longest keys first, so "two_fingers_right" wins over anything shorter.
    for key in sorted(GESTURES, key=len, reverse=True):
        if key in name:
            return key
    return None


def find_tries(session_name, info):
    if info.get("tries"):
        return int(info["tries"])
    match = re.search(r"_x(\d+)", session_name)
    return int(match.group(1)) if match else None


def summarize_session(csv_path, group=None):
    """Return one dict of results for one log file, or None if unusable."""
    csv_path = Path(csv_path)
    info_path = csv_path.with_suffix(".json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    session = info.get("session", csv_path.stem)

    with open(csv_path, encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["source"] == "model"]
    if not rows:
        return None

    target = find_target(session, info)
    expected = GESTURES[target][1] if target else None
    fired = [r["command"] for r in rows if r["fired"] == "1"]
    if target == "talking":
        correct, wrong = 0, len(fired)
    elif expected:
        correct = sum(c == expected for c in fired)
        wrong = len(fired) - correct
    else:
        correct, wrong = None, None

    # Skip the first prediction: TensorFlow's warm-up call is always slow.
    ms = np.array([float(r["model_ms"]) for r in rows if r["model_ms"]])[1:]

    model_path = info.get("model_path") or ""
    return {
        "group": group or csv_path.parent.parent.name,
        "session": session,
        "started": info.get("started", ""),
        "model": Path(model_path).stem if model_path else "",
        "tester": info.get("tester", ""),
        "condition": info.get("condition", ""),
        "gesture": GESTURES[target][0] if target else "(unknown)",
        "tries": find_tries(session, info),
        "correct": correct,
        "wrong": wrong,
        "fired": len(fired),
        "predictions": len(rows),
        "median_ms": float(np.median(ms)) if ms.size else None,
        "file": str(csv_path),
    }


def load_results(project_root):
    """Summarize every log in the repo's test folders and the local folder."""
    project_root = Path(project_root)
    results = []
    for csv_path in sorted(project_root.glob("experiments/webcam_live/*/logs/*.csv")):
        row = summarize_session(csv_path)
        if row:
            results.append(row)
    local = project_root / "data" / "webcam_tests" / "logs"
    for csv_path in sorted(local.glob("*.csv")):  # not subfolders like discarded/
        row = summarize_session(csv_path, group="local (not in repo yet)")
        if row:
            results.append(row)
    return results
