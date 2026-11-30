"""The videos a model got wrong while most confident, and a picture of them.

Goodfellow et al. (Deep Learning, 11.5) recommend looking at the model's
most confident mistakes: they often reveal problems the scores hide, such as
mislabelled videos or a preprocessing bug. The sheet also gives real
examples for the report and slides.

Everything comes from a saved predictions.csv plus the video frames.
"""

import csv
from pathlib import Path

import numpy as np


def read_prediction_rows(path):
    """Every row of a predictions.csv, with numbers converted."""
    with open(path, encoding="utf-8", newline="") as file:
        return [{"video_id": r["video_id"], "true_id": int(r["true_id"]),
                 "predicted_id": int(r["predicted_id"]),
                 "confidence": float(r["confidence"])}
                for r in csv.DictReader(file)]


def worst_mistakes(rows, class_names, top=20):
    """The `top` wrong predictions, most confident first, with gesture names."""
    wrong = [r for r in rows if r["predicted_id"] != r["true_id"]]
    wrong.sort(key=lambda r: r["confidence"], reverse=True)
    return [{**r, "true": class_names[r["true_id"]],
             "predicted": class_names[r["predicted_id"]]}
            for r in wrong[:top]]


def sample_frame_paths(video_folder, count):
    """`count` frame files spread evenly from start to end, like the data loader."""
    paths = sorted(Path(video_folder).glob("*.jpg"))
    indices = np.linspace(0, len(paths) - 1, count).astype(int)
    return [paths[i] for i in indices]


def save_mistake_sheet(mistakes, frames_folder, path, title, frames_per_video=6):
    """One row per mistake: evenly spaced frames, labelled true -> predicted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = len(mistakes)
    # Jester frames are about 176 x 100 pixels, so each cell is wide and short.
    fig, axes = plt.subplots(rows, frames_per_video,
                             figsize=(frames_per_video * 2.2, rows * 1.6 + 0.5),
                             squeeze=False)
    for row, mistake in enumerate(mistakes):
        frames = sample_frame_paths(Path(frames_folder) / mistake["video_id"],
                                    frames_per_video)
        for col, frame_path in enumerate(frames):
            ax = axes[row][col]
            with Image.open(frame_path) as image:
                ax.imshow(image.convert("RGB"), aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row][0].set_title(
            f"video {mistake['video_id']}: {mistake['true']} → "
            f"{mistake['predicted']} ({mistake['confidence']:.0%} sure)",
            loc="left", fontsize=9, color="#191919")
    fig.suptitle(title, fontsize=11, color="#191919")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01,
                        top=1 - 0.9 / fig.get_figheight(), wspace=0.03, hspace=0.35)
    fig.savefig(path, dpi=110)
    plt.close(fig)
