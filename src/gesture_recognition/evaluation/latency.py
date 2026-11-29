"""How fast and how big each model is.

Method (from the evaluation protocol):
- Batch of one clip, each call starting when the previous one ends
  (MLPerf Inference "Single Stream").
- The first calls are a warm-up and are not counted, because TensorFlow
  builds and caches its graph on the first calls (LiteRT and PyTorch
  benchmark guides).
- Report the median and the 90th percentile.

We time `model.predict(batch, verbose=0)`, the exact call the webcam app
makes (application/inference.py), so the 0.5 s budget is checked against
what the app really does. Frame capture and resizing are not included.
"""

import hashlib
import time
from pathlib import Path

import numpy as np

WARMUP_CALLS = 20
TIMED_CALLS = 200


def latency_summary(seconds):
    """Turn a list of call times in seconds into the reported numbers (ms)."""
    ms = np.asarray(seconds) * 1000
    return {
        "median_ms": round(float(np.median(ms)), 2),
        "p90_ms": round(float(np.percentile(ms, 90)), 2),
        "timed_calls": len(ms),
    }


def measure_latency(model, warmup_calls=WARMUP_CALLS, timed_calls=TIMED_CALLS, seed=0):
    """Time single-clip predictions on a random clip of the model's input shape.

    The pixel values do not change the speed of these models, so random
    input is enough and no dataset is needed.
    """
    shape = (1,) + tuple(model.input_shape[1:])
    clip = np.random.default_rng(seed).random(shape, dtype=np.float32)

    for _ in range(warmup_calls):
        model.predict(clip, verbose=0)

    seconds = []
    for _ in range(timed_calls):
        start = time.perf_counter()
        model.predict(clip, verbose=0)
        seconds.append(time.perf_counter() - start)

    return {**latency_summary(seconds), "warmup_calls": warmup_calls}


def file_sha256(path):
    """Fingerprint of a checkpoint, so results can be traced to the exact file.

    This is how we would notice, for example, that a "_last" file was
    evaluated instead of the best one.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_size(model, model_path):
    return {
        "parameters": int(model.count_params()),
        "file_mb": round(Path(model_path).stat().st_size / 1e6, 2),
        "sha256": file_sha256(model_path),
    }
