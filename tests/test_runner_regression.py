import os
import tempfile
import unittest

from dyned_hierarchy import TwoStageConfig, TwoStageMLDynED
from dyned_arff_stream import inspect_arff_schema
from dyned_experiment_diagnostics import compact_model_diagnostics
from generate_comparison import (
    METRICS,
    friedman_nemenyi,
    result_model_name,
    run_comparison,
)
from main import load_synthetic_arff, run_experiment
from main_realdata import (
    experiment_variant,
    parse_args,
    resolve_feature_mode,
    run_experiment_realdata,
)


class RealDataRunnerRegressionTests(unittest.TestCase):
    def test_cli_exposes_independent_scaler_decay(self):
        args = parse_args([
            "--feature-scaler-decay", "0.001",
            "--stage2-preprocessing", "shared",
            "--stage2-scaler-decay", "0.002",
            "--stage2-scaler-floor", "0.02",
            "--stage2-scaler-clip", "7.5",
        ])
        self.assertEqual(args.feature_scaler_decay, 0.001)
        self.assertEqual(args.stage2_preprocessing, "shared")
        self.assertEqual(args.stage2_scaler_decay, 0.002)
        self.assertEqual(args.stage2_scaler_floor, 0.02)
        self.assertEqual(args.stage2_scaler_clip, 7.5)

        for preprocessing in ("sparse-rms", "rms", "none", "shared"):
            with self.subTest(preprocessing=preprocessing):
                parsed = parse_args([
                    "--stage2-preprocessing", preprocessing,
                ])
                self.assertEqual(
                    parsed.stage2_preprocessing, preprocessing
                )

    def _arff_file(self):
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".arff", delete=False, encoding="utf-8"
        )
        handle.write("""
@relation 'runner-toy -C -2'
@attribute label0 {0,1}
@attribute label1 {0,1}
@attribute x numeric
@data
1,0,0.0
1,0,0.1
0,1,1.0
0,1,1.1
""")
        handle.close()
        self.addCleanup(
            lambda: os.path.exists(handle.name) and os.unlink(handle.name)
        )
        return handle.name

    def _binary_arff_file(self):
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".arff", delete=False, encoding="utf-8"
        )
        handle.write("""
@relation 'binary-runner -C -1'
@attribute label0 {0,1}
@attribute bit0 {0,1}
@attribute bit1 {0,1}
@data
1,0,1
0,1,0
""")
        handle.close()
        self.addCleanup(
            lambda: os.path.exists(handle.name) and os.unlink(handle.name)
        )
        return handle.name

    def test_two_stage_runner_uses_full_prequential_stream_and_identity(self):
        config = TwoStageConfig(
            feature_decay=0.0,
            standardize_features=False,
            microcluster_radius=10.0,
            mature_microcluster_weight=1.0,
            cooccurrence_decay=0.0,
            global_min_effective_samples=2.0,
            cohesion_min_effective_samples=2.0,
            cluster_method="greedy_modularity",
            threshold_min_samples=2,
            threshold_update_frequency=2,
            stage2_preprocessing="sparse_rms",
            stage2_scaler_decay=0.002,
            stage2_scaler_clip=7.5,
            stage2_scaler_floor=0.02,
            random_state=3,
        )
        result = run_experiment_realdata(
            self._arff_file(), "runner-toy", show_progress=False,
            model_kind="two-stage", config=config,
            injected_drift_sample=2,
        )

        self.assertEqual(result["model"], "TwoStageMLDynED")
        self.assertEqual(result["variant"], experiment_variant(config))
        self.assertEqual(result["protocol"], "full_stream_test_then_train")
        self.assertEqual(result["n_train"], 0)
        self.assertEqual(result["n_test"], 4)
        self.assertEqual(result["n_stream"], 4)
        self.assertEqual(result["n_labels"], 2)
        self.assertEqual(result["feature_mode"], "numeric")
        self.assertEqual(result["feature_decay"], 0.0)
        self.assertEqual(result["feature_scaler_decay"], 0.0)
        self.assertEqual(result["stage2_preprocessing"], "sparse_rms")
        self.assertEqual(result["stage2_scaler_decay"], 0.002)
        self.assertEqual(result["stage2_scaler_clip"], 7.5)
        self.assertEqual(result["stage2_scaler_floor"], 0.02)
        self.assertIn("partition_change_count", result)
        self.assertIn("scoring_fraction_of_flat", result)
        self.assertEqual(result["injected_drift_sample"], 2)
        self.assertIn("trigger_time_to_fire_after_drift", result)

    def test_standard_loader_honours_declared_label_count(self):
        X, Y, feature_names, label_names = load_synthetic_arff(
            self._arff_file()
        )
        self.assertEqual(len(X), 4)
        self.assertEqual(len(Y), 4)
        self.assertEqual(feature_names, ["x"])
        self.assertEqual(label_names, ["label0", "label1"])

    def test_feature_mode_auto_detects_binary_and_allows_override(self):
        schema = inspect_arff_schema(self._binary_arff_file())
        resolved_config, resolved = resolve_feature_mode(
            TwoStageConfig(), schema, "auto"
        )
        self.assertEqual(resolved, "binary")
        self.assertTrue(resolved_config.binary_features)
        model = TwoStageMLDynED(1, config=resolved_config)
        self.assertEqual(model.model.stage1.theta, 0.495)
        self.assertFalse(model.model.stage1.standardize)

        numeric_config, numeric = resolve_feature_mode(
            TwoStageConfig(binary_features=True), schema, "numeric"
        )
        self.assertEqual(numeric, "numeric")
        self.assertFalse(numeric_config.binary_features)

    def test_standard_runner_keeps_warmup_out_of_prequential_count(self):
        result = run_experiment(
            self._arff_file(), "runner-toy", batch_train_ratio=0.5,
            config=TwoStageConfig(
                feature_decay=0.0,
                standardize_features=False,
                microcluster_radius=10.0,
                mature_microcluster_weight=1.0,
                cooccurrence_decay=0.0,
                global_min_effective_samples=2.0,
                cohesion_min_effective_samples=2.0,
                cluster_method="greedy_modularity",
                stage2_preprocessing="sparse_rms",
                stage2_scaler_decay=0.003,
                stage2_scaler_clip=6.5,
                stage2_scaler_floor=0.03,
                random_state=3,
            ),
        )
        self.assertEqual(result["protocol"], "warmup_then_prequential")
        self.assertEqual(result["batch_train_samples"], 2)
        self.assertEqual(result["preq_eval_samples"], 2)
        self.assertEqual(result["stage2_preprocessing"], "sparse_rms")
        self.assertEqual(result["stage2_scaler_decay"], 0.003)
        self.assertEqual(result["stage2_scaler_clip"], 6.5)
        self.assertEqual(result["stage2_scaler_floor"], 0.03)

    def test_comparison_prefers_explicit_model_identity(self):
        class Frame:
            columns = ("model",)

            def __getitem__(self, key):
                import pandas as pd
                return pd.Series(["TwoStageMLDynED", "TwoStageMLDynED"])

        self.assertEqual(
            result_model_name(Frame(), "results_realdata_20200101_000000.csv"),
            "TwoStageMLDynED",
        )

    def test_variant_names_match_trigger_configuration(self):
        self.assertTrue(experiment_variant(TwoStageConfig()).startswith(
            "q-plus-cohesion_"
        ))
        self.assertTrue(experiment_variant(TwoStageConfig(
            enable_cohesion_trigger=False
        )).startswith("q-only_"))
        self.assertTrue(experiment_variant(TwoStageConfig(
            enable_global_trigger=False
        )).startswith("cohesion-only_"))
        self.assertTrue(experiment_variant(TwoStageConfig(
            enable_global_trigger=False, enable_cohesion_trigger=False
        )).startswith("triggers-disabled_"))
        variants = {
            experiment_variant(TwoStageConfig(stage2_preprocessing=mode))
            for mode in ("sparse_rms", "rms", "none", "shared")
        }
        self.assertEqual(len(variants), 4)
        self.assertIn(
            "stage2-sparse-rms-d0-floor0.01-clip10", experiment_variant(
            TwoStageConfig()
            )
        )

    def test_friedman_nemenyi_reports_significant_rank_separation(self):
        import pandas as pd

        values = pd.DataFrame({
            "best": [10.0 + index for index in range(10)],
            "middle": [5.0 + index for index in range(10)],
            "worst": [float(index) for index in range(10)],
        })
        result = friedman_nemenyi(values)
        self.assertLess(result["friedman_pvalue"], 0.05)
        comparison = result["pairwise"]
        row = comparison[
            (comparison["model_a"] == "best") &
            (comparison["model_b"] == "worst")
        ].iloc[0]
        self.assertTrue(bool(row["significant"]))

    def test_ranking_metrics_compare_multiple_result_arms_without_sota(self):
        import pandas as pd

        self.assertIn("ranking_loss", METRICS)
        self.assertIn("average_precision", METRICS)
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for arm, values in (
                ("adaptive", [0.1, 0.2, 0.1]),
                ("frozen", [0.3, 0.4, 0.3]),
                ("flat", [0.6, 0.5, 0.6]),
            ):
                path = os.path.join(directory, arm + ".csv")
                pd.DataFrame({
                    "dataset": ["a", "b", "c"],
                    "model": ["TwoStageMLDynED"] * 3,
                    "variant": [arm] * 3,
                    "ranking_loss": values,
                }).to_csv(path, index=False)
                paths.append(path)
            output = os.path.join(directory, "comparison")
            run_comparison(
                "ranking_loss", paths[0], sota_dir=directory,
                output_dir=output, additional_results=paths[1:],
            )
            statistic = pd.read_csv(os.path.join(
                output, "statistics_ranking_loss.csv"
            )).iloc[0]
            self.assertEqual(int(statistic["n_models"]), 3)
            self.assertTrue(os.path.isfile(os.path.join(
                output, "nemenyi_ranking_loss.csv"
            )))

    def test_injected_drift_delay_uses_first_subsequent_trigger(self):
        class FakeModel:
            @staticmethod
            def diagnostics():
                return {
                    "partition": [[0]],
                    "partition_manager": {
                        "trigger_fire_history": [
                            {"sample_index": 8, "reason": "cohesion",
                             "changed": True},
                            {"sample_index": 12, "reason": "global_fitness",
                             "changed": False},
                            {"sample_index": 15, "reason": "forced_interval",
                             "changed": True},
                        ],
                    },
                }

        result = compact_model_diagnostics(
            FakeModel(), injected_drift_sample=10
        )
        self.assertEqual(
            result["first_trigger_fire_after_drift_sample"], 12
        )
        self.assertEqual(result["trigger_time_to_fire_after_drift"], 2)
        self.assertEqual(
            result["first_trigger_reason_after_drift"], "global_fitness"
        )

    def test_persistent_trigger_watch_survives_history_truncation(self):
        class FakeModel:
            @staticmethod
            def diagnostics():
                return {
                    "partition": [[0]],
                    "partition_manager": {
                        "trigger_fire_history": [
                            {"sample_index": 99, "reason": "forced_interval",
                             "changed": True},
                        ],
                        "trigger_fire_history_truncated": True,
                        "trigger_watch": {
                            "start_sample": 10,
                            "first_fire": {
                                "sample_index": 12,
                                "reason": "cohesion",
                                "changed": False,
                            },
                        },
                    },
                }

        result = compact_model_diagnostics(
            FakeModel(), injected_drift_sample=10
        )
        self.assertEqual(result["trigger_time_to_fire_after_drift"], 2)
        self.assertTrue(result["trigger_time_to_fire_exact"])
        self.assertEqual(
            result["trigger_time_to_fire_source"], "persistent_watch"
        )


if __name__ == "__main__":
    unittest.main()
