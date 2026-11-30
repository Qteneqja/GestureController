"""One live run of the gesture app, one frame at a time.

The Streamlit app calls step() for every webcam frame. It runs the same
pipeline as main.py (the command-line app):

  frame -> preprocess -> FrameBuffer -> model every N seconds
        -> GestureController safety rules -> SessionLog

Nothing here touches the webcam, the screen or Streamlit, so it can be
tested with a fake model (see tests/test_live_session.py).
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .gesture_controller import GestureController
from .inference import FrameBuffer, preprocess_frame
from .session_log import SessionLog

# Same list as main.py, so Streamlit logs and command-line logs match.
LOGGED_SETTINGS = ["model_path", "window_seconds", "predict_every_seconds",
                   "confidence_threshold", "cooldown_seconds",
                   "rearm_seconds", "mirror_model_input", "dry_run"]


@dataclass
class Prediction:
    """What the screen shows after each model call."""
    label: str
    command: str
    confidence: float
    acted: bool
    reason: str
    latency_ms: float
    probabilities: dict = field(default_factory=dict)  # label -> 0..1


class LiveSession:
    def __init__(self, config, predictor, session_name, extra_info=None,
                 start_time=None):
        """
        config      the dict from configs/inference.yaml (with any
                    changes made in the app's sidebar)
        predictor   a GesturePredictor (or a fake one in tests)
        extra_info  more fields for the log's JSON file, e.g. tester,
                    condition and target gesture in test mode
        """
        self.config = config
        self.predictor = predictor
        self.image_size = tuple(config["image_size"])
        self.controller = GestureController(
            command_keys=config["command_keys"],
            confidence_threshold=config["confidence_threshold"],
            cooldown_seconds=config["cooldown_seconds"],
            start_enabled=config["start_enabled"],
            dry_run=config["dry_run"],
            rearm_seconds=config.get("rearm_seconds", 0.5),
        )
        self.buffer = FrameBuffer(config["window_seconds"], config["num_frames"])

        start_time = time.monotonic() if start_time is None else start_time
        settings = {key: config.get(key) for key in LOGGED_SETTINGS}
        settings["rearm_seconds"] = config.get("rearm_seconds", 0.5)
        settings["app"] = "streamlit"
        settings.update(extra_info or {})
        self.log = SessionLog(config.get("log_dir", "data/webcam_tests/logs"),
                              session_name, settings, start_time=start_time)

        self.last_predict_time = 0.0
        self.last = None             # latest Prediction
        self.fired = []              # (time_s, command) for every command sent
        self.predictions = 0

    def step(self, frame_bgr, now):
        """Feed one webcam frame. Returns a new Prediction, or None if the
        model did not run on this frame."""
        model_frame = cv2.flip(frame_bgr, 1) if self.config["mirror_model_input"] else frame_bgr
        self.buffer.add(preprocess_frame(model_frame, self.image_size), now)

        if not self.buffer.is_ready():
            return None
        if now - self.last_predict_time < self.config["predict_every_seconds"]:
            return None
        self.last_predict_time = now

        start = time.perf_counter()
        probabilities = np.asarray(
            self.predictor.predict_probabilities(self.buffer.get_sequence()))
        latency_ms = (time.perf_counter() - start) * 1000

        best = int(np.argmax(probabilities))
        item = self.predictor.classes[best]
        label, command, confidence = item["label"], item["command"], float(probabilities[best])

        acted, reason = self.controller.handle(command, confidence, now)
        self.log.write(now, "model", label, command, confidence,
                       self.controller.enabled, acted, reason, latency_ms)
        if acted:
            self.buffer.clear()  # start fresh so one gesture is not counted twice
            self.fired.append((round(now - self.log.start_time, 1), command))

        self.predictions += 1
        self.last = Prediction(
            label, command, confidence, acted, reason, latency_ms,
            {c["label"]: float(p) for c, p in zip(self.predictor.classes, probabilities)},
        )
        return self.last

    def toggle_commands(self):
        return self.controller.toggle()

    def close(self):
        self.log.close()
