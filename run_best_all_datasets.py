#!/usr/bin/env python3
"""Run a saved ML-DynED configuration on complete ARFF datasets."""

import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from dyned_hierarchy import TwoStageConfig
from main_realdata import run_experiment_realdata


PROJECT_DIR = Path(__file__).resolve().parent


def load_config(path):
    """Load either a raw config object or a {"config": ...} result object."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("The JSON root must be an object.")

    config_values = payload.get("config", payload)
    if not isinstance(config_values, dict):
        raise ValueError(
            "The JSON must be a config object or contain a 'config' object."
        )

    try:
        config = TwoStageConfig(**config_values)
        config.validate()
    except (TypeError, ValueError) as exc:
        raise ValueError("The saved configuration is not valid: %s" % exc) from exc
    return config


def select_datasets(datasets_path, requested):
    paths = sorted(datasets_path.glob("*.arff"), key=lambda path: path.name.lower())
    if requested:
        requested_names = {
            Path(value).stem.lower()
            for value in requested
        }
        paths = [path for path in paths if path.stem.lower() in requested_names]
    return paths


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a saved ML-DynED configuration on every complete ARFF "
            "stream in the datasets directory."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_DIR / "best_run.json",
        help="Saved JSON configuration (default: best_run.json).",
    )
    parser.add_argument(
        "--datasets-path",
        type=Path,
        default=PROJECT_DIR / "datasets",
        help="Directory containing ARFF datasets (default: datasets).",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Run only this dataset filename or stem; repeat for several.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path; defaults to a timestamped file in the project.",
    )
    parser.add_argument(
        "--max-samples",
        type=positive_integer,
        default=None,
        help="Optional per-dataset limit for a quick test; omitted means full streams.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config_path = args.config.expanduser().resolve()
    datasets_path = args.datasets_path.expanduser().resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            "Saved configuration not found: %s\n"
            "Place best_run.json next to this script or pass --config PATH."
            % config_path
        )
    if not datasets_path.is_dir():
        raise FileNotFoundError("Dataset directory not found: %s" % datasets_path)

    config = load_config(config_path)
    datasets = select_datasets(datasets_path, args.dataset)
    if not datasets:
        raise ValueError("No matching .arff datasets found in %s" % datasets_path)

    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = PROJECT_DIR / (
            "results_best_run_all_%s.csv" % timestamp
        )
    else:
        output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Configuration: %s" % config_path)
    print("Datasets: %d from %s" % (len(datasets), datasets_path))
    print(
        "Samples: %s"
        % ("all" if args.max_samples is None else args.max_samples)
    )
    print("Output: %s" % output_path)

    results = []
    failures = []
    for index, dataset_path in enumerate(datasets, start=1):
        dataset_name = dataset_path.stem
        print(
            "\n[%d/%d] Running %s"
            % (index, len(datasets), dataset_name)
        )
        try:
            result = run_experiment_realdata(
                str(dataset_path),
                dataset_name,
                config=config,
                max_samples=args.max_samples,
            )
            results.append(result)
            pd.DataFrame(results).to_csv(output_path, index=False)
            print("Saved completed results to %s" % output_path)
        except Exception as exc:
            failures.append((dataset_name, str(exc)))
            print("ERROR in %s: %s" % (dataset_name, exc))
            traceback.print_exc()

    print("\nFinished: %d/%d datasets succeeded." % (len(results), len(datasets)))
    print("Results: %s" % output_path)
    if failures:
        print("Failed datasets:")
        for dataset_name, error in failures:
            print("  - %s: %s" % (dataset_name, error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
