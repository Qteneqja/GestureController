"""Streamlit interface for the webcam gesture controller (Member 5).

Same model, safety rules and logs as scripts/run_demo.py, with a browser
interface on top:
  - Live tab: webcam, predicted gesture, confidence for all 7 classes,
    commands fired, and a model picker (CNN vs CNN-GRU).
  - Test mode: pick tester, condition and gesture. The session name and
    the log's JSON file record them, so each test is evidence.
  - Results tab: correct and wrong commands per gesture, read straight
    from the logs in experiments/webcam_live/ and data/webcam_tests/logs/.

Usage (from the project folder, with .venv active):
    pip install -r requirements.txt
    streamlit run scripts/streamlit_app.py

The app runs on your laptop and uses the laptop camera directly (OpenCV),
the same way the command-line app does, so results from both are
comparable.
"""

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))
os.chdir(project_root)  # relative paths in the config are read from here

from gesture_recognition.application.inference import GesturePredictor  # noqa: E402
from gesture_recognition.application.live_session import LiveSession  # noqa: E402
from gesture_recognition.application.log_results import GESTURES, load_results  # noqa: E402
from gesture_recognition.application.webcam import Webcam  # noqa: E402

CONFIG_PATH = project_root / "configs" / "inference.yaml"
CONDITIONS = ["normal", "dim", "backlit", "busybg", "close", "far"]
DISPLAY_FPS = 15  # redraw the video at most this often, so capture stays fast

st.set_page_config(page_title="Gesture Controller", layout="wide")


# ---------- helpers ----------

def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_resource(show_spinner="Loading model (first time takes a few seconds)...")
def load_predictor(model_path, class_mapping):
    predictor = GesturePredictor(model_path, class_mapping)
    # Warm-up call. TensorFlow's first prediction is slow (about 9 s on a
    # laptop), so do it now instead of during the first gesture.
    predictor.predict_probabilities(np.zeros((16, 112, 112, 3), dtype=np.float32))
    return predictor


def model_tag(model_path):
    """Short name for session names: cnn_baseline_EXP-006 -> cnn006."""
    stem = Path(model_path).stem
    match = re.search(r"EXP-(\d+)", stem)
    if not match:
        return re.sub(r"[^a-z0-9]", "", stem.lower())[:12]
    return ("gru" if "gru" in stem.lower() else "cnn") + match.group(1)


def draw_overlay(frame, prediction, settings_line):
    if prediction is not None:
        color = (0, 200, 0) if prediction.acted else (255, 255, 255)
        cv2.putText(frame, f"{prediction.label}  {prediction.confidence:.0%}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    # Settings stay on the video, so a screen recording shows them.
    cv2.putText(frame, settings_line, (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return frame


def stop_camera():
    state = st.session_state
    if state.get("live"):
        state.last_log = str(state.live.log.path)
        state.last_fired = list(state.live.fired)
        state.live.close()
    if state.get("webcam"):
        state.webcam.release()
    state.live = None
    state.webcam = None
    state.running = False


for key, default in [("running", False), ("live", None), ("webcam", None),
                     ("last_log", None), ("last_fired", [])]:
    st.session_state.setdefault(key, default)

config = load_config()
running = st.session_state.running


# ---------- sidebar: model, mode and settings ----------

with st.sidebar:
    st.header("Setup")
    if running:
        st.caption("Stop the camera to change these.")

    models = sorted(str(p.as_posix()) for p in Path("checkpoints").glob("*.keras"))
    if not models:
        st.error("No models in checkpoints/. Copy the .keras files there first.")
        st.stop()
    default_model = config["model_path"] if config["model_path"] in models else models[0]
    model_path = st.selectbox("Model", models, index=models.index(default_model),
                              format_func=lambda p: Path(p).stem, disabled=running)

    mode = st.radio("Mode", ["Free use", "Test session"], disabled=running,
                    help="Test session names the log after the tester, condition "
                         "and gesture, so it can be counted in the Results tab.")
    extra_info = {"mode": mode}
    if mode == "Test session":
        tester = st.text_input("Tester", value="troy", disabled=running).strip().lower()
        condition = st.selectbox("Condition", CONDITIONS, disabled=running)
        gesture = st.selectbox("Gesture", list(GESTURES),
                               format_func=lambda g: GESTURES[g][0], disabled=running)
        tries = 0 if gesture == "talking" else st.number_input(
            "Tries", min_value=1, max_value=20, value=5, disabled=running)
        suffix = "talking_1min" if gesture == "talking" else f"{gesture}_x{tries}"
        session_name = f"{model_tag(model_path)}_{condition}_{tester or 'anon'}_{suffix}"
        extra_info.update({"tester": tester, "condition": condition,
                           "target_gesture": gesture, "tries": tries or None})
        st.caption(f"Session name: `{session_name}`")
    else:
        session_name = f"{model_tag(model_path)}_streamlit"

    with st.expander("Settings"):
        window = st.slider("Window (seconds)", 1.0, 3.0,
                           float(config["window_seconds"]), 0.5, disabled=running)
        threshold = st.slider("Confidence threshold", 0.5, 0.99,
                              float(config["confidence_threshold"]), 0.01,
                              disabled=running)
        cooldown = st.slider("Cooldown (seconds)", 0.5, 3.0,
                             float(config["cooldown_seconds"]), 0.5, disabled=running)
        live_keys = st.checkbox("Send real key presses", value=not config["dry_run"],
                                disabled=running,
                                help="Off = dry run: commands are only shown and "
                                     "logged. On = keys go to whichever window "
                                     "has focus (click into PowerPoint first).")
    if live_keys:
        st.warning("Real key presses are ON.")


# ---------- tabs ----------

live_tab, results_tab = st.tabs(["Live", "Results"])

# Results is drawn first: the Live tab's camera loop runs until stopped,
# and anything after it in this script would not be drawn.
def draw_results():
    st.subheader("Live webcam test results")
    st.caption("Counted from the logs: correct = commands fired that match the "
               "gesture, wrong = any other command fired. The READMEs use the "
               "tester's own counts, which can differ slightly.")
    results = pd.DataFrame(load_results(project_root))
    if results.empty:
        st.info("No logs yet.")
        return

    groups = list(dict.fromkeys(results["group"]))
    chosen = st.multiselect("Test runs to compare", groups, default=groups)
    data = results[results["group"].isin(chosen)].copy()
    if st.checkbox("Split local logs by model and condition", value=True):
        local = data["group"].str.startswith("local")
        data.loc[local, "group"] = ("local: " + data.loc[local, "model"] + " / "
                                    + data.loc[local, "condition"].replace("", "-"))

    talking = GESTURES["talking"][0]
    scored = data[data["correct"].notna()]
    gestures = scored[(scored["gesture"] != talking) & scored["tries"].notna()]
    if gestures.empty:
        st.info("No gesture sessions in the chosen runs.")
        return

    # One cell per gesture and test run: "correct / tries"
    sums = gestures.groupby(["gesture", "group"])[["correct", "tries"]].sum()
    cells = (sums["correct"].astype(int).astype(str) + " / "
             + sums["tries"].astype(int).astype(str))
    order = [GESTURES[g][0] for g in GESTURES]
    table = cells.unstack().reindex([g for g in order if g in set(gestures["gesture"])])

    by_group = gestures.groupby("group")[["correct", "wrong", "tries"]].sum()
    false = scored[scored["gesture"] == talking].groupby("group")["fired"].sum()
    table.loc["Correct (total)"] = (by_group["correct"].astype(int).astype(str) + " / "
                                    + by_group["tries"].astype(int).astype(str))
    table.loc["Wrong commands"] = by_group["wrong"].astype(int).astype(str)
    table.loc["False triggers (talking)"] = (false.astype(int).astype(str)
                                             .reindex(table.columns).fillna("-"))
    st.dataframe(table.fillna("-").astype(str), width="stretch")

    accuracy = (by_group["correct"] / by_group["tries"] * 100).round(0)
    st.caption("Correct commands, % of tries")
    st.bar_chart(accuracy.rename("% correct"), horizontal=True)

    with st.expander("All sessions"):
        st.dataframe(data.drop(columns=["file"]), width="stretch", hide_index=True)


# Results is drawn first: the Live tab's camera loop runs until stopped,
# and anything after it in this script would not be drawn.
with results_tab:
    draw_results()


with live_tab:
    buttons = st.columns([1, 1, 4])
    if not running:
        if buttons[0].button("Start camera", type="primary"):
            predictor = load_predictor(model_path, config["class_mapping"])
            session_config = {**config, "model_path": model_path,
                              "window_seconds": window,
                              "confidence_threshold": threshold,
                              "cooldown_seconds": cooldown,
                              "dry_run": not live_keys}
            try:
                st.session_state.webcam = Webcam(config["camera_index"])
            except RuntimeError as error:
                st.error(str(error))
                st.stop()
            st.session_state.live = LiveSession(session_config, predictor,
                                                session_name, extra_info)
            st.session_state.running = True
            st.rerun()
    else:
        if buttons[0].button("Stop camera", type="primary"):
            stop_camera()
            st.rerun()
        live = st.session_state.live
        label = "Commands: ON" if live.controller.enabled else "Commands: OFF"
        if buttons[1].button(label):
            live.toggle_commands()
            st.rerun()

    if not st.session_state.running:
        if st.session_state.last_log:
            fired = st.session_state.last_fired
            st.success(f"Log saved: `{st.session_state.last_log}`  \n"
                       f"Commands fired: {len(fired)}"
                       + (f" ({', '.join(c for _, c in fired)})" if fired else ""))
        st.info("Commands start OFF, like the command-line app. Start the camera, "
                "wait for the first prediction, then turn commands on.")
        st.stop()

    live = st.session_state.live
    webcam = st.session_state.webcam
    settings_line = (f"Model: {Path(live.config['model_path']).stem}  "
                     f"Window: {live.config['window_seconds']} s  "
                     f"Threshold: {live.config['confidence_threshold']:.0%}  "
                     f"Session: {live.log.path.stem}")

    video_col, panel_col = st.columns([3, 2])
    video_slot = video_col.empty()
    video_col.caption(settings_line)
    status_slot = panel_col.empty()
    probs_slot = panel_col.empty()
    fired_slot = panel_col.empty()

    def draw_panel(prediction, fps):
        with status_slot.container():
            mode_text = "dry run" if live.controller.dry_run else "REAL KEYS"
            st.markdown(f"**Commands {'ON' if live.controller.enabled else 'OFF'}** "
                        f"({mode_text}) · camera {fps:.0f} fps")
            if prediction is None:
                st.markdown("### Filling buffer...")
                return
            st.markdown(f"### {prediction.label}  {prediction.confidence:.0%}")
            action = f"Fired: `{prediction.command}`" if prediction.acted else \
                f"Not fired: {prediction.reason}"
            st.markdown(f"{action} · model {prediction.latency_ms:.0f} ms")
        with probs_slot.container():
            st.caption(f"All classes (threshold {live.config['confidence_threshold']:.0%})")
            for name, p in prediction.probabilities.items():
                st.progress(min(max(p, 0.0), 1.0), text=f"{name}: {p:.0%}")
        with fired_slot.container():
            st.caption(f"Commands fired this session: {len(live.fired)}")
            for t, command in reversed(live.fired[-5:]):
                st.markdown(f"- {t:.1f} s · `{command}`")

    last_draw = 0.0
    frame_times = []
    draw_panel(live.last, 0)
    try:
        while True:
            frame, now = webcam.read()
            frame_times = [t for t in frame_times if now - t < 1.0] + [now]
            prediction = live.step(frame, now)
            if prediction is not None:
                draw_panel(prediction, len(frame_times))
            if now - last_draw >= 1 / DISPLAY_FPS:
                last_draw = now
                preview = cv2.flip(frame, 1) if config["mirror_preview"] else frame.copy()
                preview = draw_overlay(preview, live.last, settings_line)
                video_slot.image(preview[:, :, ::-1], channels="RGB", width="stretch")
    except RuntimeError as error:  # camera unplugged or taken by another app
        stop_camera()
        st.error(str(error))
