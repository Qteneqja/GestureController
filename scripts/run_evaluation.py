"""Evaluate saved models, compare two of them, or time them.

Run from the project root (rules: "Evaluation Protocol: CNN vs CNN-GRU").

Score one checkpoint on the validation set:
    python scripts/run_evaluation.py evaluate --model checkpoints/cnn_gru_EXP-004.keras

Compare two evaluated models on the same videos (McNemar's exact test):
    python scripts/run_evaluation.py compare experiments/evaluation/A/validation/predictions.csv experiments/evaluation/B/validation/predictions.csv

Time models and record their size (no dataset needed):
    python scripts/run_evaluation.py latency checkpoints/cnn_baseline_EXP-004.keras checkpoints/cnn_gru_EXP-004.keras

Coverage and accuracy at different confidence thresholds (from saved predictions):
    python scripts/run_evaluation.py threshold experiments/evaluation/A/validation/predictions.csv

The most confident mistakes, with a picture of their frames:
    python scripts/run_evaluation.py mistakes experiments/evaluation/A/validation/predictions.csv

The test set needs --allow-test and is only for the final evaluation.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gesture_recognition.evaluation.evaluate import (  # noqa: E402
    compare_predictions,
    evaluate_model,
    run_info,
)
from src.gesture_recognition.evaluation.latency import (  # noqa: E402
    TIMED_CALLS,
    WARMUP_CALLS,
    measure_latency,
    model_size,
)
from src.gesture_recognition.evaluation.mistakes import (  # noqa: E402
    read_prediction_rows,
    save_mistake_sheet,
    worst_mistakes,
)
from src.gesture_recognition.evaluation.threshold import (  # noqa: E402
    read_confidences,
    save_threshold_png,
    threshold_table,
)

DEFAULT_OUTPUT = Path("experiments/evaluation")


def run_evaluate(args):
    output = args.output or DEFAULT_OUTPUT / Path(args.model).stem / args.split
    evaluate_model(args.model, args.split, output, args.data_config,
                   limit=args.limit, allow_test=args.allow_test)


def run_compare(args):
    result = compare_predictions(args.a, args.b)
    print(f"{result['videos']} videos")
    print(f"  only A correct: {result['only_a_correct']}")
    print(f"  only B correct: {result['only_b_correct']}")
    print(f"  McNemar exact p-value: {result['p_value']:.4g}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        print(f"Saved to {args.output}")


def run_latency(args):
    import keras

    models = [keras.models.load_model(path, compile=False) for path in args.models]
    print(f"Timing {len(models)} models in turns "
          f"({args.warmup} warm-up + {args.calls} timed calls each)...")
    timings = measure_latency(models, args.warmup, args.calls)

    rows = []
    for path, model, timing in zip(args.models, models, timings):
        rows.append({"model": Path(path).stem,
                     "frames_per_clip": int(model.input_shape[1]),
                     **timing, **model_size(model, path)})
        print(f"  {Path(path).stem}: median {timing['median_ms']} ms, "
              f"90th percentile {timing['p90_ms']} ms")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Timings depend on the machine and library versions, so keep those too.
    info = run_info(args.models[0])
    info.pop("model_path")
    with open(output.with_name(output.stem + "_run_info.json"), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)
    print(f"\nSaved to {output}")


def run_threshold(args):
    predictions = Path(args.predictions)
    rows = threshold_table(*read_confidences(predictions))

    # Saved next to predictions.csv unless told otherwise.
    output = Path(args.output_dir) if args.output_dir else predictions.parent
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "threshold.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    model_name = predictions.parent.parent.name
    save_threshold_png(rows, output / "threshold.png",
                       f"{model_name}, {predictions.parent.name}: confidence threshold")

    print(f"{'threshold':>9}  {'coverage':>8}  {'accuracy':>8}  {'wrong commands':>14}")
    for r in rows:
        print(f"{r['threshold']:>9.2f}  {r['coverage']:>8.1%}  "
              f"{r['accuracy_when_answering']:>8.1%}  {r['wrong_commands']:>14.2%}")
    print(f"\nSaved to {output}")


def run_mistakes(args):
    import yaml
    from src.gesture_recognition.data.dataset import frames_folder_from
    from src.gesture_recognition.training.analyze_cnn import load_class_names

    with open(args.data_config, encoding="utf-8") as file:
        data_cfg = yaml.safe_load(file)
    predictions = Path(args.predictions)
    mistakes = worst_mistakes(read_prediction_rows(predictions),
                              load_class_names(data_cfg["class_mapping"]), args.top)

    output = predictions.parent
    with open(output / "worst_mistakes.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(mistakes[0]))
        writer.writeheader()
        writer.writerows(mistakes)
    model_name = predictions.parent.parent.name
    save_mistake_sheet(mistakes[:args.sheet], frames_folder_from(data_cfg),
                       output / "worst_mistakes.png",
                       f"{model_name}: most confident mistakes ({predictions.parent.name})")

    for m in mistakes[:args.sheet]:
        print(f"  video {m['video_id']:>7}: {m['true']} -> {m['predicted']} "
              f"({m['confidence']:.1%})")
    print(f"\nSaved to {output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser("evaluate", help="score one checkpoint on a split")
    evaluate.add_argument("--model", required=True, help="path to a .keras file")
    evaluate.add_argument("--split", default="validation", choices=["validation", "test"])
    evaluate.add_argument("--output", help="results folder (default: "
                          "experiments/evaluation/<model name>/<split>)")
    evaluate.add_argument("--data-config", default="configs/data.yaml")
    evaluate.add_argument("--limit", type=int, help="only use this many videos (quick check)")
    evaluate.add_argument("--allow-test", action="store_true",
                          help="required for --split test (final evaluation only)")
    evaluate.set_defaults(run=run_evaluate)

    compare = commands.add_parser("compare", help="McNemar's test between two models")
    compare.add_argument("a", help="predictions.csv of model A")
    compare.add_argument("b", help="predictions.csv of model B")
    compare.add_argument("--output", help="optional .json file for the result")
    compare.set_defaults(run=run_compare)

    latency = commands.add_parser("latency", help="time models and record their size")
    latency.add_argument("models", nargs="+", help="paths to .keras files")
    latency.add_argument("--output", default=str(DEFAULT_OUTPUT / "latency.csv"))
    latency.add_argument("--warmup", type=int, default=WARMUP_CALLS)
    latency.add_argument("--calls", type=int, default=TIMED_CALLS)
    latency.set_defaults(run=run_latency)

    threshold = commands.add_parser(
        "threshold", help="coverage and accuracy at different confidence thresholds")
    threshold.add_argument("predictions", help="a predictions.csv from the evaluate command")
    threshold.add_argument("--output-dir", help="default: the folder of predictions.csv")
    threshold.set_defaults(run=run_threshold)

    mistakes = commands.add_parser("mistakes", help="the most confident mistakes, with frames")
    mistakes.add_argument("predictions", help="a predictions.csv from the evaluate command")
    mistakes.add_argument("--top", type=int, default=20, help="mistakes listed in the CSV")
    mistakes.add_argument("--sheet", type=int, default=8, help="mistakes shown in the picture")
    mistakes.add_argument("--data-config", default="configs/data.yaml")
    mistakes.set_defaults(run=run_mistakes)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    os.chdir(PROJECT_ROOT)  # relative paths in configs are from the project root
    arguments.run(arguments)
