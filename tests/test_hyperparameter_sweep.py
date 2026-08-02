import contextlib
from dataclasses import asdict
import io
import json
import math
import os
import tempfile
import unittest

import pandas as pd

from dyned_hierarchy import TwoStageConfig
from sweep_hyperparameters import (
    DEFAULT_DATASETS_PATH,
    accuracy_compute_pareto,
    build_jobs,
    build_trial_configs,
    maximum_effective_samples,
    memory_half_life,
    summarize_results,
    main as sweep_main,
    parse_args as parse_sweep_args,
)


class HyperparameterSweepTests(unittest.TestCase):
    def test_default_dataset_path_is_anchored_to_the_project(self):
        self.assertEqual(
            os.path.normcase(parse_sweep_args([]).datasets_path),
            os.path.normcase(DEFAULT_DATASETS_PATH),
        )
        self.assertTrue(os.path.isfile(os.path.join(
            DEFAULT_DATASETS_PATH, "Enron.arff"
        )))

    def test_memory_horizon_and_effective_sample_limit(self):
        self.assertEqual(memory_half_life(0.001), 1000.0)
        self.assertTrue(math.isinf(memory_half_life(0.0)))
        self.assertTrue(math.isinf(maximum_effective_samples(0.0)))
        self.assertGreater(maximum_effective_samples(0.005), 500.0)
        self.assertLess(maximum_effective_samples(0.005), 600.0)

    def test_random_configs_are_deterministic_unique_and_valid(self):
        first = build_trial_configs(
            30, space_name="core", search_seed=17, model_seed=9
        )
        second = build_trial_configs(
            30, space_name="core", search_seed=17, model_seed=9
        )
        self.assertEqual(first, second)
        self.assertEqual(len({item["trial_id"] for item in first}), 30)
        self.assertEqual(first[0]["config"], asdict(
            TwoStageConfig(random_state=9)
        ))
        for trial in first:
            config = trial["config"]
            TwoStageConfig(**config).validate()
            self.assertGreaterEqual(config["threshold_history_size"], 200)
            self.assertLessEqual(
                config["threshold_min_samples"],
                config["threshold_history_size"],
            )
            self.assertLessEqual(
                config["cohesion_min_effective_samples"],
                config["global_min_effective_samples"],
            )
            self.assertLessEqual(
                config["global_min_effective_samples"],
                maximum_effective_samples(config["cooccurrence_decay"]),
            )

    def _manifest(self):
        configs = build_trial_configs(3, "memory", 4, 5)
        return {
            "objective": "micro_f1",
            "objective_direction": "max",
            "datasets": [
                {"dataset": "a", "path": "a.arff"},
                {"dataset": "b", "path": "b.arff"},
            ],
            "trials": configs,
            "max_samples": None,
        }

    def test_summary_ranking_and_accuracy_compute_pareto(self):
        manifest = self._manifest()
        values = (
            (0.80, 0.80),
            (0.75, 0.40),
            (0.70, 0.90),
        )
        records = {}
        for trial, (micro_f1, compute) in zip(manifest["trials"], values):
            for dataset in ("a", "b"):
                record = {
                    "trial_index": trial["trial_index"],
                    "trial_id": trial["trial_id"],
                    "dataset": dataset,
                    "status": "ok",
                    "duration_seconds": 1.0,
                    "micro_f1": micro_f1,
                    "scoring_fraction_of_flat": compute,
                }
                records[(trial["trial_id"], dataset)] = record

        summary = summarize_results(manifest, records)
        by_trial = summary.set_index("trial_id")
        self.assertEqual(
            by_trial.loc[manifest["trials"][0]["trial_id"], "rank"], 1.0
        )
        self.assertEqual(
            by_trial.loc[manifest["trials"][2]["trial_id"], "rank"], 3.0
        )
        pareto = accuracy_compute_pareto(summary)
        self.assertEqual(
            set(pareto["trial_id"]),
            {
                manifest["trials"][0]["trial_id"],
                manifest["trials"][1]["trial_id"],
            },
        )

    def test_resume_jobs_skip_successes_and_optionally_retry_errors(self):
        manifest = self._manifest()
        manifest["trials"] = manifest["trials"][:1]
        trial = manifest["trials"][0]
        existing = {
            (trial["trial_id"], "a"): {
                "trial_id": trial["trial_id"],
                "dataset": "a",
                "status": "ok",
            },
            (trial["trial_id"], "b"): {
                "trial_id": trial["trial_id"],
                "dataset": "b",
                "status": "error",
            },
        }
        self.assertEqual(build_jobs(manifest, existing), [])
        retried = build_jobs(manifest, existing, retry_errors=True)
        self.assertEqual(len(retried), 1)
        self.assertEqual(retried[0]["dataset"], "b")

    def test_end_to_end_sweep_honors_sample_and_model_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            datasets = os.path.join(directory, "datasets")
            output = os.path.join(directory, "sweep")
            os.makedirs(datasets)
            arff_path = os.path.join(datasets, "toy.arff")
            with open(arff_path, "w", encoding="utf-8") as handle:
                handle.write("""
@relation 'toy -C 2'
@attribute label0 {0,1}
@attribute label1 {0,1}
@attribute x numeric
@data
1,0,0.0
0,1,1.0
1,0,0.1
0,1,1.1
""")
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = sweep_main([
                    "--datasets-path", datasets,
                    "--dataset", "toy",
                    "--space", "memory",
                    "--trials", "2",
                    "--model-seed", "7",
                    "--max-samples", "3",
                    "--output-dir", output,
                ])
            self.assertEqual(exit_code, 0)
            results = pd.read_csv(os.path.join(output, "results.csv"))
            self.assertEqual(len(results), 2)
            self.assertEqual(set(results["status"]), {"ok"})
            self.assertEqual(set(results["n_test"]), {3})
            self.assertEqual(set(results["sample_limit"]), {3})
            self.assertEqual(set(results["random_state"]), {7})
            summary = pd.read_csv(os.path.join(output, "summary.csv"))
            self.assertEqual(int(summary["complete"].sum()), 2)
            self.assertTrue(os.path.isfile(os.path.join(
                output, "pareto.csv"
            )))
            with open(
                os.path.join(output, "best_config.json"),
                "r",
                encoding="utf-8",
            ) as handle:
                best = json.load(handle)
            self.assertEqual(best["config"]["random_state"], 7)


if __name__ == "__main__":
    unittest.main()
