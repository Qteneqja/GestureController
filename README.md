# Dynamic Hand Gesture Recognition with a CNN and a CNN-GRU

COMP-3704 Neural Networks and Deep Learning, group project, Fall 2026.
TensorFlow / Keras.

## 1. Overview

We trained two models to recognize seven hand gestures from short webcam-style
videos and used the better one to control slides and browser tabs from a
laptop webcam.

- **CNN baseline:** looks at each frame separately and averages what it sees,
  so it ignores the order of the frames.
- **CNN-GRU:** the same frame encoder followed by a GRU that reads the frames
  in order, so it can learn the direction of a movement.

The main question was whether adding a GRU improves recognition over a
CNN-only baseline while staying fast enough for live use. It does: on the
held-out test set the CNN-GRU reached a macro-F1 of 0.927 against 0.727 for
the CNN, mostly because it stopped confusing left and right.

### Objectives

1. Build a CNN baseline.
2. Build a CNN-GRU that learns spatial and temporal features.
3. Optimize the CNN-GRU with controlled experiments.
4. Compare both models with the same data and metrics.
5. Run the selected model in a real-time webcam application.
6. Measure accuracy, speed, model size and false triggers.

## 2. Team

| Member | Area | Main contributions |
|---|---|---|
| Sandeep | Data | Class selection, split CSVs, shared data loader, preprocessing and augmentation (`src/gesture_recognition/data/`, `scripts/prepare_data.py`, `docs/dataset.md`) |
| Anika | CNN baseline | CNN models and training, CNN experiments EXP-000 to EXP-006, error analysis (`models/cnn.py`, `training/train_cnn.py`, `training/analyze_cnn.py`, `experiments/cnn_baseline/`) |
| Qlirim | CNN-GRU | CNN-GRU model and training, CNN-GRU experiments EXP-001 to EXP-004, ran the Phase 3 training runs on his GPU (`models/cnn_gru.py`, `experiments/cnn_gru_baseline/`, `experiments/phase3/`) |
| Zainab ([mosunmola-zainab](https://github.com/mosunmola-zainab)) | Optimization and evaluation | Evaluation protocol and module (macro-F1, confidence intervals, McNemar's test, latency, threshold and mistake analysis), parallel data loading, resumable training, Phase 3 design, configs, runner and summary, Colab notebook, final validation and test evaluation (`src/gesture_recognition/evaluation/`, `scripts/run_evaluation.py`, `scripts/run_phase3.py`, `scripts/summarize_phase3.py`, `configs/phase3/`, `experiments/evaluation/`) |
| Troy | Webcam application | Webcam capture, frame buffer, safety controls, command mapping, session logs, Streamlit interface, live tests (`src/gesture_recognition/application/`, `scripts/run_demo.py`, `scripts/streamlit_app.py`, `experiments/webcam_live/`) |

## 3. Dataset

**Source:** 20BN-Jester V1, https://www.qualcomm.com/developer/software/jester-dataset
(about 148,000 three-second clips of 27 gestures, recorded by over 1,300 people
on their own webcams).

### Gesture classes and commands

The class list is defined once in `config/gesture_classes.json` and used by
training, evaluation and the app. Keys are set in `configs/inference.yaml`.

| ID | Jester class | Command | Key |
|---|---|---|---|
| 0 | Swiping Left | previous_slide | Left arrow |
| 1 | Swiping Right | next_slide | Right arrow |
| 2 | Sliding Two Fingers Left | previous_tab | Ctrl+Shift+Tab |
| 3 | Sliding Two Fingers Right | next_tab | Ctrl+Tab |
| 4 | Thumb Up | start_presentation | F5 |
| 5 | Stop Sign | pause_or_end_presentation | Esc |
| 6 | No gesture | no_action | none |

The proposal's "switch between applications" command was not implemented, and
Jester's "Doing other things" class was not used (see Limitations).

### Splits

| Split | Videos | Source |
|---|---:|---|
| Training | 23,786 | Official Jester training set, 80% of each class (seed 42) |
| Validation | 5,946 | Official Jester training set, the other 20% of each class |
| Test | 3,623 | Official Jester validation set (the official test labels are not public) |

No video ID appears in more than one split. Per-class counts are in
`docs/dataset.md`. The split CSVs are in `data/splits/` and are tracked in Git.

**Standard training subset:** every model in this repository was trained on
the first 8,000 rows of `data/splits/train.csv` (`train_limit: 8000`), because
of compute limits. The CSV is already shuffled, so these rows are a random
sample. All 5,946 validation videos were always used. One Phase 3 run used
4,000 videos; runs with 16,000 and all 23,786 videos could not be completed.

### Preparing the data

1. Download the Jester label CSVs into `data/raw/jester_labels/`
   (`labels.csv`, `train.csv`, `validation.csv`, `test.csv`, `test-answers.csv`).
2. Download and extract the frame archives (JPG frames, one folder per video).
   Only the 33,355 videos in our three splits are needed.
3. Point the code at the frames folder, either by editing `frames_folder` in
   `configs/data.yaml` or by setting an environment variable, which takes
   priority:

   ```powershell
   $env:JESTER_FRAMES_FOLDER = "D:/jester/20bn-jester-v1"      # PowerShell
   ```
   ```bash
   export JESTER_FRAMES_FOLDER=/data/jester/20bn-jester-v1     # macOS / Linux
   ```

4. Optional: rebuild the split CSVs (they are already in Git) and check frames.

   ```bash
   python scripts/prepare_data.py
   python scripts/check_frames.py
   ```

Expected layout of the frames folder: `<frames_folder>/<video_id>/00001.jpg`, ...

`data/raw/`, `data/processed/` and the frames are not in Git.

## 4. Preprocessing and augmentation

Shared by both models (`src/gesture_recognition/data/`):

- 16 frames sampled evenly across the whole clip (short clips repeat frames).
- Resized to 112 x 112 with Pillow, RGB, float32 scaled to 0 to 1.
- Inside the model, values are rescaled to -1 to 1 for MobileNetV2.

Training only, with one random setting per clip so the motion stays consistent:
brightness 0.8 to 1.2, rotation -5 to +5 degrees, contrast 0.9 to 1.1,
saturation 0.9 to 1.1, and a shuffle buffer of 32. Validation and test clips
are not augmented or shuffled. Clips are loaded in parallel and each training
clip gets its own seed, so reruns with the same seed see the same clips.

The webcam app applies the same steps to live frames
(`application/inference.py`, `preprocess_frame` and `FrameBuffer`).

## 5. Models

Both models take `(batch, 16, 112, 112, 3)` and return 7 class probabilities.
Both use MobileNetV2 (width 0.35, ImageNet weights) as a frame encoder, applied
to every frame with `TimeDistributed`, and the whole network is fine-tuned.

**CNN baseline (final: EXP-006)**

```text
16 frames -> MobileNetV2 per frame -> global average pooling per frame
          -> average over the 16 frames -> Dense 128 (ReLU) -> Dropout 0.3
          -> Dense 7 (softmax)
```

575,079 parameters (560,999 learned, 14,080 fixed BatchNorm statistics), 7.51 MB.

**CNN-GRU (final: P3-FRAME-DROPOUT-05)**

```text
16 frames -> MobileNetV2 per frame -> global average pooling per frame
          -> Dropout 0.5 on each frame's features
          -> GRU 64 -> Dense 128 (ReLU) -> Dropout 0.3 -> Dense 7 (softmax)
```

677,863 parameters (663,783 learned, 14,080 fixed BatchNorm statistics), 8.76 MB.
Without the frame dropout layer (`frame_dropout: 0`), this is the original
CNN-GRU used in EXP-001 to EXP-004.

**Training settings (both models):** Adam, learning rate 0.0001, batch size 8,
sparse categorical cross-entropy, up to 20 epochs, early stopping after 6
epochs without a lower validation loss, seed 42, 8,000 training videos. The
checkpoint with the lowest validation loss is kept (`<name>.keras`), along
with the last epoch (`<name>_last.keras`). Training can resume after a
disconnect (`training/resume.py`).

## 6. Experiments

CNN and CNN-GRU experiment IDs are numbered separately, so "EXP-004" means a
different run in each folder. "Validation accuracy" in the first two tables is
what Keras reported during training at the best epoch.

### CNN baseline (`experiments/cnn_baseline/README.md`)

| Run | Change | Validation accuracy |
|---|---|---:|
| EXP-001, EXP-002 | Small CNN from scratch | about 15% (did not learn) |
| EXP-003 | Pretrained MobileNetV2, brightness augmentation | 70.6% |
| EXP-004 | Plus rotation | 74.6% |
| EXP-005 | Repeat of EXP-004 | 73.5% |
| **EXP-006** | Plus contrast and saturation (final CNN) | 73.3% |

EXP-004 and EXP-005 are identical settings that differ by about 1 point, which
showed that single runs are noisy. The CNN was trained on a laptop CPU.

### Original CNN-GRU (`experiments/cnn_gru_baseline/README.md`)

| Run | Change | Validation accuracy |
|---|---|---:|
| EXP-001 | GRU 64, brightness and rotation | 92.62% |
| EXP-002 | GRU 128, plus contrast and saturation | 92.43% |
| EXP-003 | GRU 64, plus contrast and saturation (Phase 3 baseline) | 92.72% |
| EXP-004 | As EXP-003 with 8 frames instead of 16 | 90.65% |

Trained on Google Colab GPUs and an RTX 4060 laptop GPU. EXP-002 and EXP-003
were interrupted and resumed, so they are not identical to uninterrupted runs.
16 frames were kept: 8 frames lost 2.1 points of validation macro-F1 (0.9060
vs 0.9267) for about 18% less median time per prediction
(`experiments/evaluation/latency_interleaved.csv`).

### Phase 3 optimization (`experiments/phase3/`)

Each round asked one question with one change from EXP-003. All runs used
8,000 training videos (except P3-LC-4000) and were trained on an RTX 4060
laptop GPU. Scores are macro-F1 on the 5,946 validation videos, from the
evaluation module (`experiments/phase3/summary/summary.md`).

| Run | Question | Change | Val macro-F1 | vs baseline |
|---|---|---|---:|---:|
| EXP-003, P3-SEED-2, P3-SEED-3 | Run-to-run spread | Seeds 42, 2, 3 | 0.9267, 0.9249, 0.9278 (mean 0.9265) | |
| P3-LC-4000 | More data | 4,000 training videos | 0.8876 | -3.89 pts |
| P3-LR-COSINE | Less overfitting | Cosine learning-rate decay to 0 | 0.9183 | -0.82 pts |
| P3-DROPOUT-05 | Less overfitting | Final dropout 0.5 (was 0.3) | 0.9294 | +0.29 pts |
| **P3-FRAME-DROPOUT-05** | Less overfitting | Dropout 0.5 before the GRU | **0.9319** | **+0.54 pts** |

Not completed because of compute: P3-LC-16000 and P3-LC-ALL (all 23,786
videos; `experiments/phase3/P3-LC-ALL/` holds only the log of the stopped
run). P3-CNN-ALL, a CNN retrained on all videos for a fair comparison, was
only needed if P3-LC-ALL won, so it was not run and both final models use the
same 8,000 videos. The comparison between 4,000 and 8,000 videos shows that
more data still helps a lot.

**Decision rule, written before the results:** a change counts as better only
if it beats the 3-run baseline mean by more than the spread of those runs
(highest minus lowest, 0.29 points). This is a practical rule of thumb from
three runs, not a statistical test. P3-DROPOUT-05 passed it by 0.003 points,
so it is at the edge. P3-FRAME-DROPOUT-05 passed it clearly and was selected.
Only the baseline was repeated with different seeds; the finalists were
trained once.

## 7. Evaluation method

Rules were written before any result was computed:

- **Main metric:** macro-F1, the F1 score of each gesture averaged so every
  gesture counts equally. Accuracy and per-class precision, recall and F1 are
  also reported.
- **Uncertainty:** 95% bootstrap intervals (2,000 resamples, seed 42).
- **Model selection:** validation data only. First, the 90th-percentile
  prediction time must be under 0.5 s; then the highest validation macro-F1
  wins; on a tie, the smaller model.
- **Checkpoint:** always the lowest-validation-loss file, never `_last`.
- **Test set:** evaluated once per final model, after the choice was frozen.
  The code refuses the test split unless `--allow-test` is given.
- **Significance:** McNemar's exact test on the same test videos.
- **Error types:** direction errors (right hand shape, wrong direction, for
  example Swiping Left read as Swiping Right) and hand-shape errors (right
  direction, wrong hand shape, for example swipe read as two-finger slide).

Each evaluation folder in `experiments/evaluation/<model>/<split>/` holds
`metrics.json` (with the model's SHA-256, git commit and library versions),
`predictions.csv` (one row per video), the confusion matrix and, for
validation, the threshold and worst-mistake analyses.

### EXP-003 has three slightly different validation records

All three come from the same checkpoint,
`cnn_gru_EXP-003-retry-01-continuation-01_best.keras` (epoch 14). They are
kept as they are and should not be mixed:

| Record | Where | Accuracy | Mistakes |
|---|---|---:|---:|
| Keras log during training (Colab GPU) | `experiments/cnn_gru_baseline/EXP-003/EXP-003_history.csv` | 92.72% | |
| Validation analysis (Colab) | `experiments/cnn_gru_baseline/EXP-003/validation_analysis/summary.json` | 92.77% | 430 |
| Evaluation module (laptop CPU) | `experiments/evaluation/cnn_gru_EXP-003-retry-01-continuation-01_best/validation/metrics.json` | 92.72% (macro-F1 0.9267) | 433 |

The 3-video difference most likely comes from running on different hardware
and library builds; the cause was not confirmed. All model comparisons in this
README use the evaluation-module records, which were all produced on the same
laptop with the same code.

## 8. Results

### Validation (5,946 videos, used for all choices)

| Model | Macro-F1 | Accuracy | Mistakes | Direction | Hand shape |
|---|---:|---:|---:|---:|---:|
| CNN EXP-006 | 0.7282 | 73.34% | 1,585 | 1,056 | 137 |
| CNN-GRU EXP-003 | 0.9267 | 92.72% | 433 | 44 | 194 |
| CNN-GRU P3-FRAME-DROPOUT-05 | 0.9319 | 93.24% | 402 | 49 | 186 |

### Held-out test (3,623 videos, evaluated once)

| | CNN EXP-006 | CNN-GRU P3-FRAME-DROPOUT-05 |
|---|---:|---:|
| Macro-F1 (95% interval) | 0.7269 (0.712 to 0.740) | 0.9271 (0.918 to 0.936) |
| Accuracy (95% interval) | 73.39% (71.85 to 74.74) | 92.80% (91.91 to 93.65) |
| Mistakes | 964 | 261 |
| Direction errors | 621 | 37 |
| Hand-shape errors | 76 | 106 |

**McNemar's exact test:** both right 2,585; only the CNN-GRU right 777; only
the CNN right 74; both wrong 187; p = 1.1e-148, so p < 0.001
(`experiments/evaluation/mcnemar_test_cnn_vs_cnn_gru.json`).

Test scores are within 0.5 points of validation for both models. The CNN-GRU
removes almost all direction errors. Its remaining mistakes are mostly hand
shape: swipes and two-finger slides in the same direction.

### Confidence threshold (validation, final CNN-GRU)

The app acts only when the top probability is at least 0.80. At that
threshold the final CNN-GRU acts on 91.88% of validation videos, is right on
96.67% of those, and gives a wrong command on 2.61% of all videos
(`experiments/evaluation/cnn_gru_P3-FRAME-DROPOUT-05/validation/threshold.csv`).

## 9. Computational performance

Three different measurements, on different machines. Do not compare across
them.

**1. Model benchmark (`experiments/evaluation/latency_final.csv`).**
Laptop CPU, Intel Core i7-8665U, no GPU, TensorFlow 2.21.0. One clip per call
with `model.predict`, 20 warm-up calls, 200 timed calls, models timed in turns
so laptop heating affects all of them equally.

| Model | Median | 90th percentile | Parameters | File |
|---|---:|---:|---:|---:|
| CNN EXP-006 | 169.6 ms | 291.7 ms | 575,079 | 7.51 MB |
| CNN-GRU EXP-003 | 172.3 ms | 277.9 ms | 677,863 | 8.74 MB |
| CNN-GRU P3-FRAME-DROPOUT-05 | 175.2 ms | 271.6 ms | 677,863 | 8.76 MB |

The GRU adds almost no time, and every model is well under the 0.5 s limit.
The other latency files are earlier runs on the same laptop with the older
checkpoints. `latency.csv` and `latency_repeat_reversed.csv` timed the models
one after another and shifted by up to about 45 ms with the order, as the
laptop heated up; `latency_interleaved.csv` and `latency_final.csv` time them
in turns. Absolute times also vary from day to day on this laptop, so compare
models only within one file.

**2. Model time inside the webcam app.** The app logs the time of every
prediction (first call excluded; it takes about 9 s). On the laptop used for
the live tests:

- Nov 11 to 29 sessions (CNN EXP-004 and EXP-006, CNN-GRU EXP-002 and
  EXP-003, command-line app): median about 65 to 70 ms.
- Dec 6 sessions with the final CNN-GRU (Streamlit app, 24 sessions,
  1,942 predictions): median 117 ms, 90th percentile 211 ms.

**3. End-to-end response in live use.** This includes the 1.5 s frame window,
predictions every 0.5 s and the safety rules, not just the model. In the live
test of the final model, a command came about 0.25 s after the end of a
gesture. This was observed by the tester; the logs do not record when a
gesture ends, so it cannot be checked from them.

**Training time** (as recorded in each `run_info.json`): about 230 minutes for
the CNN on a laptop CPU; about 140 to 320 minutes per CNN-GRU run on GPUs.

## 10. Webcam application

The app reads the webcam, keeps the last 1.5 s of frames, samples 16 of them
every 0.5 s, runs the model and, if the safety rules allow, presses a key.

**Safety rules (`configs/inference.yaml`, final demo configuration):**

- **Dry run** by default (`dry_run: true`): commands are shown and logged but
  no key is pressed. Set `dry_run: false`, or tick "Send real key presses" in
  the Streamlit sidebar, only when you want real key presses. Keys go to
  whichever window has focus.
- Commands are switched **on** when the app starts (`start_enabled: true`),
  so with dry run off, keys can be pressed straight away. Press `E` (or the
  Commands button) to switch them off.
- Confidence threshold 0.80, cooldown 1.5 s after a command, and the hand must
  rest 0.5 s before the next command.
- `no_action` never presses a key.

The default model is the final CNN-GRU,
`checkpoints/cnn_gru_P3-FRAME-DROPOUT-05.keras`.

**Command-line app (OpenCV window):**

```bash
python scripts/run_demo.py
python scripts/run_demo.py --session swipe_right_x5      # names the log file
python scripts/run_demo.py --window 3.0                  # override window_seconds
```

Keys in the window: `E` turns commands on or off, `1` to `7` simulate a
prediction for that class, `Q` quits. Each session writes a CSV and JSON log to
`data/webcam_tests/logs/`. That folder is ignored by Git; the logs committed
there were added on purpose. Summarize one with
`python scripts/summarize_log.py <log.csv>`.

**Streamlit app (browser):**

```bash
streamlit run scripts/streamlit_app.py
```

Opens at http://localhost:8501. It has a model picker (any `.keras` file in
`checkpoints/`), a test-session mode that names logs by tester, condition and
gesture, and a results tab that counts correct and wrong commands from the
logs.

**Mirroring:** the preview is mirrored so it feels natural, but the model sees
the unmirrored frame (`mirror_model_input: false`), which gave the correct
left and right in the live tests.

### Live test results

**Logs:**
- `experiments/webcam_live/` holds the CNN EXP-004 tests (Nov 11, and the
  Nov 15 window-length retest, each with a README) and the Nov 29 logs for
  CNN EXP-006 and CNN-GRU EXP-002 and EXP-003.
- `data/webcam_tests/logs/` holds every session from Nov 5 to Dec 11
  (94 sessions), including the final-model tests. 84 of its 188 files are
  exact copies of files in `experiments/webcam_live/`.

**Final CNN-GRU, Dec 6** (24 sessions, one tester, Streamlit test mode,
dry run, 1.5 s window, threshold 0.80). Counted from the logs with
`application/log_results.py`, the same code as the Streamlit Results tab:

| Condition | Correct commands | Wrong commands | Fired while talking (1 min) |
|---|---:|---:|---:|
| Normal | 26 / 30 | 5 | 0 |
| Dim | 24 / 30 | 8 | 0 |
| Backlit | 14 / 30 | 16 | 0 |
| Far (Swipe Right and Stop Sign only) | 0 / 15 | 0 | not tested |

- Each condition has 5 tries per gesture. In far sessions nothing fired.
- The session file `2026-12-06_041732_cnngrup3fram_normal_troy_two_fingers_right_x5`
  is named "normal" but its JSON records `condition: dim`. It is counted as
  dim, as recorded, which gives dim its 30 tries.
- Of the 29 wrong commands, 12 were `pause_or_end_presentation` (Stop Sign)
  and 7 were `start_presentation` (Thumb Up); about 5 were the opposite
  direction. The tester's explanation was the hand moving back after a
  gesture; the logs show which command fired, not why.
- The three Dec 11 sessions are free-use Streamlit sessions with real key
  presses on (`dry_run: false`), not scored tests.

## 11. Installation

Python 3.10 to 3.13. Tested with Python 3.13.7, TensorFlow 2.21.0,
Keras 3.15.1 on Windows 11 (CPU).

```bash
git clone https://github.com/Qteneqja/GestureController.git
cd GestureController
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

On Windows, if installing TensorFlow fails because of long file paths, create
the environment in a short path outside OneDrive, for example
`python -m venv C:\venvs\gesture`.

Run every command below from the repository root.

## 12. Model checkpoints

Checkpoints are `.keras` files in `checkpoints/`.

| Model | File | In Git |
|---|---|---|
| Final CNN-GRU | `cnn_gru_P3-FRAME-DROPOUT-05.keras` | yes |
| Other Phase 3 runs | `cnn_gru_P3-*.keras` | yes |
| CNN-GRU EXP-001 to EXP-004 | `cnn_gru_EXP-*.keras` | yes |
| Final CNN | `cnn_baseline_EXP-006.keras` | yes |
| Earlier CNN runs | `cnn_baseline_EXP-003/004/005.keras` | no, kept by the team outside Git |

`_last` files are the last epoch of a run; use the file without `_last`.
`checkpoints/fake_cnn_gru/` holds a pipeline test on random data, not a real
model. To check you have the evaluated file, compare its SHA-256 with
`model_size.sha256` in the model's `metrics.json`.

`.gitignore` ignores `checkpoints/`, so new checkpoints stay local. Files
already tracked are unaffected. To add a new one on purpose:
`git add -f checkpoints/<name>.keras`.

## 13. Commands

### Tests

```bash
python -m pytest              # all tests, no dataset or checkpoints needed
python -m pytest tests/test_evaluation_metrics.py -q
```

### Training

The training scripts are run directly with a settings file. `--fake` checks
the pipeline on random data without the dataset (2 epochs). It writes to
`checkpoints/fake_run/` (CNN) or `checkpoints/fake_cnn_gru/` (CNN-GRU, which
overwrites the two tracked test files there).

```bash
python src/gesture_recognition/training/train_cnn.py --config configs/cnn.yaml
python src/gesture_recognition/training/train_cnn_gru.py --config configs/phase3/frame_dropout_05.yaml
python src/gesture_recognition/training/train_cnn_gru.py --fake
```

Each run writes `history.csv`, `curves.png` and `run_info.json` to
`<output_dir>/<experiment_id>/` and checkpoints to `checkpoints/`. **Change
`experiment_id` before retraining**, otherwise the run overwrites the saved
results and checkpoint of that ID. `configs/cnn_gru.yaml` holds the original
EXP-001 settings; the EXP-002 to EXP-004 settings are recorded in each
experiment folder's `provenance.json` or `experiment.yaml`.

All Phase 3 runs (needs a GPU; skips finished runs and resumes cut-off ones):

```bash
python scripts/run_phase3.py --list
python scripts/run_phase3.py --only P3-FRAME-DROPOUT-05
```

`notebooks/colab_training.ipynb` runs the same training on Google Colab.

### Evaluation

```bash
# Score a checkpoint on validation (writes experiments/evaluation/<model>/validation/)
python scripts/run_evaluation.py evaluate --model checkpoints/cnn_gru_P3-FRAME-DROPOUT-05.keras

# Quick check on 80 videos
python scripts/run_evaluation.py evaluate --model checkpoints/cnn_gru_P3-FRAME-DROPOUT-05.keras --limit 80 --output experiments/evaluation/quick_check

# Final test evaluation (already done; only for a frozen final model)
python scripts/run_evaluation.py evaluate --model checkpoints/cnn_gru_P3-FRAME-DROPOUT-05.keras --split test --allow-test

# McNemar's test between two models' predictions on the same split
python scripts/run_evaluation.py compare experiments/evaluation/cnn_baseline_EXP-006/test/predictions.csv experiments/evaluation/cnn_gru_P3-FRAME-DROPOUT-05/test/predictions.csv

# Speed and size (no dataset needed)
python scripts/run_evaluation.py latency checkpoints/cnn_baseline_EXP-006.keras checkpoints/cnn_gru_P3-FRAME-DROPOUT-05.keras --output experiments/evaluation/latency_check.csv

# Confidence threshold table and chart (from saved predictions, no dataset needed)
python scripts/run_evaluation.py threshold experiments/evaluation/cnn_gru_P3-FRAME-DROPOUT-05/validation/predictions.csv

# Most confident mistakes, with a sheet of their frames (needs the frames)
python scripts/run_evaluation.py mistakes experiments/evaluation/cnn_gru_P3-FRAME-DROPOUT-05/validation/predictions.csv

# Phase 3 summary table and learning curve from existing results
python scripts/summarize_phase3.py --no-evaluate

# CNN error analysis used for experiments/cnn_baseline/*/weaknesses/
python src/gesture_recognition/training/analyze_cnn.py --model checkpoints/cnn_baseline_EXP-006.keras --output experiments/cnn_baseline/EXP-006/weaknesses
```

By default, `evaluate`, `latency`, `threshold` and `summarize_phase3.py`
write into `experiments/evaluation/` and `experiments/phase3/summary/`, over
the committed results. For checks, pass a new path with `--output` or
`--output-dir`, or restore the files afterwards with `git checkout -- experiments/`.

## 14. Repository structure

```text
GestureController/
├── README.md, requirements.txt, .gitignore
├── config/gesture_classes.json     class IDs, labels and commands (shared)
├── configs/
│   ├── data.yaml                   frames folder, split CSVs, 16 frames, 112 x 112, batch 8
│   ├── cnn.yaml                    CNN EXP-006 settings
│   ├── cnn_gru.yaml                CNN-GRU EXP-001 settings
│   ├── inference.yaml              webcam app settings and key mapping
│   └── phase3/                     one settings file per Phase 3 run
├── data/
│   ├── splits/                     train, validation and test CSVs
│   └── webcam_tests/logs/          webcam session logs, Nov 5 to Dec 11
├── docs/dataset.md                 dataset preparation and class counts
├── notebooks/colab_training.ipynb  training on Google Colab
├── scripts/
│   ├── prepare_data.py, filter_labels.py, create_splits.py, prepare_test_labels.py
│   ├── inspect_labels.py, split_statistics.py, check_frames.py
│   ├── preview_frame.py, preview_sequence.py
│   ├── run_evaluation.py           evaluate, compare, latency, threshold, mistakes
│   ├── run_phase3.py, summarize_phase3.py
│   ├── run_demo.py, streamlit_app.py, summarize_log.py, make_dummy_model.py
├── src/gesture_recognition/
│   ├── data/                       dataset.py, preprocessing.py
│   ├── models/                     cnn.py, cnn_gru.py
│   ├── training/                   train_cnn.py, train_cnn_gru.py, resume.py, analyze_cnn.py
│   ├── evaluation/                 metrics.py, evaluate.py, latency.py, threshold.py,
│   │                               mistakes.py, phase3_summary.py
│   └── application/                webcam.py, inference.py, gesture_controller.py,
│                                   live_session.py, session_log.py, log_results.py, main.py
├── tests/                          pytest tests for every module
├── experiments/
│   ├── cnn_baseline/               CNN runs EXP-000 to EXP-006, README
│   ├── cnn_gru_baseline/           CNN-GRU runs EXP-000 to EXP-004, README
│   ├── phase3/                     Phase 3 runs and summary/
│   ├── evaluation/                 validation and test results, latency, McNemar
│   └── webcam_live/                live webcam test logs
└── checkpoints/                    .keras model files (see section 12)
```

## 15. Limitations

- Trained on 8,000 of the 23,786 training videos. The 4,000-video run scored
  almost 4 points lower, so more data would probably help, but the larger
  runs could not be completed.
- Only the Phase 3 baseline was run with three seeds. The chosen model was
  trained once, and its margin (+0.54 points) is small.
- The validation set was split at random from Jester's training set, so the
  same people likely appear in training and validation. The test set comes
  from Jester's validation set; test scores were close to validation anyway.
- Jester clips (about 176 x 100) and webcam frames (640 x 480) are both
  squashed to 112 x 112, which changes the hand's shape differently.
- No "Doing other things" class, so ordinary movements, such as bringing the
  hand back after a swipe, can be read as gestures.
- Live tests used one tester. Backlit (14/30) and far (0/15) conditions were
  weak, and most wrong commands were Stop Sign or Thumb Up.
- Blank input is not rejected. An all-black clip is read as Swiping Right
  with 98.5% confidence and an all-white clip with 99.7% (a mid-grey clip is
  No gesture, 70.7%). A covered, failed or overexposed camera can therefore
  fire "next slide" when commands are on and dry run is off. The app has no
  check for this.
- The app does not check that the model's frame count matches `num_frames`
  in `configs/inference.yaml`; an 8-frame model needs `num_frames: 8`.

## 16. Future work

- Add Jester's "Doing other things" class to reduce wrong commands.
- Skip predictions when the frames are nearly blank (very dark or very bright).
- Train on all 23,786 videos and repeat the final settings with more seeds.
- Keep the original aspect ratio (padding instead of squashing).
- Run live tests with more people, distances and lighting conditions.

## 17. References

- Materzynska, J., Berger, G., Bax, I. and Memisevic, R. (2019). The Jester
  Dataset: A Large-Scale Video Dataset of Human Gestures. ICCV Workshops.
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear
  Bottlenecks. CVPR.
- Cho, K. et al. (2014). Learning Phrase Representations using RNN
  Encoder-Decoder for Statistical Machine Translation. EMNLP.
- Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press.
- Godbole, V. et al. (2023). Deep Learning Tuning Playbook. Google.
  https://github.com/google-research/tuning_playbook
- Raschka, S. (2018). Model Evaluation, Model Selection, and Algorithm
  Selection in Machine Learning. arXiv:1811.12808.
- Bouthillier, X. et al. (2021). Accounting for Variance in Machine Learning
  Benchmarks. MLSys.
- Cawley, G. and Talbot, N. (2010). On Over-fitting in Model Selection and
  Subsequent Selection Bias in Performance Evaluation. JMLR 11.
- McNemar, Q. (1947). Note on the sampling error of the difference between
  correlated proportions or percentages. Psychometrika 12.
- Chollet, F. and Watson, M. (2025). Deep Learning with Python, 3rd ed. Manning.

**Acknowledgements:** the Jester dataset by 20BN (now Qualcomm); the Keras
CNN-RNN video classification example, MIT Han Lab's Temporal Shift Module
gesture demo and Köpüklü et al.'s Real-time-GesRec, which informed the design;
TensorFlow, Keras, OpenCV and Streamlit.
