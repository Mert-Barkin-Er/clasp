import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

from dyned_hierarchy import TwoStageConfig
from dyned_experiment_diagnostics import compact_model_diagnostics
from generate_comparison import (
    METRICS,
    friedman_nemenyi,
    result_model_name,
    run_comparison,
)
from main import (
    SYNTHETIC_DATASET_NAMES,
    _save_results,
    _synthetic_output_filename,
    discover_synthetic_arffs,
    load_synthetic_arff,
    main as run_synthetic_main,
    parse_args as parse_synthetic_args,
    run_experiment,
)
from main_realdata import (
    experiment_variant,
    main as run_realdata_main,
    parse_args,
    run_experiment_realdata,
)


class RealDataRunnerRegressionTests(unittest.TestCase):
    def test_synthetic_result_filenames_are_unique_and_saves_are_direct(self):
        first_name = _synthetic_output_filename()
        second_name = _synthetic_output_filename()
        self.assertNotEqual(first_name, second_name)
        self.assertTrue(first_name.endswith(".csv"))

        with tempfile.TemporaryDirectory() as directory:
            output_path = os.path.join(directory, first_name)
            with mock.patch(
                "main.pd.DataFrame.to_csv"
            ) as write_csv:
                _save_results([{"dataset": "SynHPInc"}], output_path)

            write_csv.assert_called_once_with(output_path, index=False)

    def test_synthetic_discovery_selects_exact_five_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in SYNTHETIC_DATASET_NAMES + ("Medical.arff",):
                with open(
                    os.path.join(directory, name), "w", encoding="utf-8"
                ) as handle:
                    handle.write("@relation placeholder\n")

            discovered = discover_synthetic_arffs(directory)
            self.assertEqual(
                [os.path.basename(path) for path in discovered],
                list(SYNTHETIC_DATASET_NAMES),
            )
            selected = discover_synthetic_arffs(
                directory, requested=["synhpinc", "SynRBFRec.arff"]
            )
            self.assertEqual(
                [os.path.basename(path) for path in selected],
                ["SynRBFRec.arff", "SynHPInc.arff"],
            )

    def test_synthetic_cli_defaults_to_retraining_on_every_adwin_alarm(self):
        args = parse_synthetic_args([])
        self.assertTrue(os.path.isabs(args.datasets_path))
        self.assertFalse(args.disable_adwin)
        self.assertFalse(args.compare_adwin)
        self.assertFalse(args.adwin_deterioration_only)
        self.assertTrue(
            parse_synthetic_args([
                "--adwin-worse-only"
            ]).adwin_deterioration_only
        )
        for option, value in (
            ("--adwin-delta", "1"),
            ("--adwin-clock", "0"),
            ("--adwin-retrain-window-size", "0"),
        ):
            with self.subTest(option=option):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_synthetic_args([option, value])

    def test_synthetic_main_runs_only_five_matched_adwin_arms(self):
        paths = [
            os.path.join("synthetic", name)
            for name in SYNTHETIC_DATASET_NAMES
        ]

        def fake_run(_path, dataset_name, batch_train_ratio=0.0, config=None):
            return {
                "dataset": dataset_name,
                "adwin_arm": "on" if config.enable_adwin else "off",
            }

        output = io.StringIO()
        with mock.patch(
            "main.discover_synthetic_arffs", return_value=paths
        ) as discover:
            with mock.patch(
                "main.run_experiment", side_effect=fake_run
            ) as run_dataset:
                with mock.patch("main._save_results"):
                    with mock.patch("main._print_summary"):
                        with mock.patch("main._print_adwin_comparison"):
                            with contextlib.redirect_stdout(output):
                                status = run_synthetic_main([
                                    "--compare-adwin"
                                ])

        discover.assert_called_once()
        self.assertEqual(run_dataset.call_count, 10)
        configs = [
            call.kwargs["config"] for call in run_dataset.call_args_list
        ]
        self.assertEqual(
            [config.enable_adwin for config in configs],
            [True, False] * 5,
        )
        self.assertTrue(all(
            not config.adwin_deterioration_only for config in configs
        ))
        self.assertEqual(status, 0)
        self.assertIn("Found 5 datasets", output.getvalue())

    def test_synthetic_main_propagates_save_failure(self):
        path = os.path.join("synthetic", "SynHPInc.arff")
        output = io.StringIO()
        with mock.patch(
            "main.discover_synthetic_arffs", return_value=[path]
        ):
            with mock.patch(
                "main.run_experiment",
                return_value={"dataset": "SynHPInc"},
            ):
                with mock.patch(
                    "main._save_results",
                    side_effect=OSError("disk full"),
                ):
                    with contextlib.redirect_stdout(output):
                        with self.assertRaisesRegex(OSError, "disk full"):
                            run_synthetic_main([
                                "--dataset", "SynHPInc"
                            ])

        self.assertNotIn("Results saved to:", output.getvalue())

    def test_synthetic_main_propagates_evaluation_failure(self):
        path = os.path.join("synthetic", "SYNHPINC.ARFF")
        output = io.StringIO()
        with mock.patch(
            "main.discover_synthetic_arffs", return_value=[path]
        ):
            with mock.patch(
                "main.run_experiment",
                side_effect=RuntimeError("dataset failed"),
            ) as run_dataset:
                with mock.patch("main._save_results") as save_results:
                    with contextlib.redirect_stdout(output):
                        with self.assertRaisesRegex(
                            RuntimeError, "dataset failed"
                        ):
                            run_synthetic_main([
                                "--dataset", "SynHPInc"
                            ])

        run_dataset.assert_called_once()
        save_results.assert_not_called()

    def test_realdata_main_propagates_dataset_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("toy-a.arff", "toy-b.arff"):
                dataset_path = os.path.join(directory, name)
                with open(dataset_path, "w", encoding="utf-8") as handle:
                    handle.write("@relation toy\n")
            output = io.StringIO()
            with mock.patch(
                "main_realdata.run_experiment_realdata",
                side_effect=RuntimeError("dataset failed"),
            ) as run_dataset:
                with contextlib.redirect_stdout(output):
                    with self.assertRaisesRegex(
                        RuntimeError, "dataset failed"
                    ):
                        run_realdata_main([
                            "--datasets-path", directory,
                            "--workers", "1",
                            "--disable-adwin",
                        ])

        run_dataset.assert_called_once()

    def test_default_dataset_path_is_anchored_to_the_project(self):
        datasets_path = parse_args([]).datasets_path
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertTrue(os.path.isabs(datasets_path))
        self.assertEqual(
            os.path.normcase(datasets_path),
            os.path.normcase(os.path.join(project_dir, "datasets")),
        )

    def test_cli_exposes_logistic_activation_gate_and_independent_scaling(self):
        args = parse_args([
            "--activation-learning-rate", "0.07",
            "--activation-l2", "0.003",
            "--activation-preprocessing", "rms",
            "--activation-scaler-decay", "0.004",
            "--activation-scaler-floor", "0.03",
            "--activation-scaler-clip", "6.5",
            "--activation-threshold", "0.5",
            "--activation-margin", "0",
            "--gamma", "0.8",
            "--stage2-preprocessing", "rms",
            "--stage2-scaler-decay", "0.002",
            "--stage2-scaler-floor", "0.02",
            "--stage2-scaler-clip", "7.5",
            "--adwin-delta", "0.003",
            "--adwin-clock", "16",
            "--adwin-retrain-window-size", "750",
            "--adwin-two-sided",
        ])
        self.assertEqual(args.activation_learning_rate, 0.07)
        self.assertEqual(args.activation_l2, 0.003)
        self.assertEqual(args.activation_preprocessing, "rms")
        self.assertEqual(args.activation_scaler_decay, 0.004)
        self.assertEqual(args.activation_scaler_floor, 0.03)
        self.assertEqual(args.activation_scaler_clip, 6.5)
        self.assertEqual(args.activation_threshold, 0.5)
        self.assertEqual(args.activation_margin, 0)
        self.assertEqual(args.gamma, 0.8)
        self.assertEqual(args.stage2_preprocessing, "rms")
        self.assertEqual(args.stage2_scaler_decay, 0.002)
        self.assertEqual(args.stage2_scaler_floor, 0.02)
        self.assertEqual(args.stage2_scaler_clip, 7.5)
        self.assertFalse(args.disable_adwin)
        self.assertEqual(args.adwin_delta, 0.003)
        self.assertEqual(args.adwin_clock, 16)
        self.assertEqual(args.adwin_retrain_window_size, 750)
        self.assertTrue(args.adwin_two_sided)
        self.assertTrue(parse_args(["--disable-adwin"]).disable_adwin)
        for removed_attribute in (
            "feature_scaler_decay", "feature_mode", "microcluster_radius",
        ):
            self.assertFalse(hasattr(args, removed_attribute))

        for preprocessing in ("sparse-rms", "rms", "none"):
            with self.subTest(preprocessing=preprocessing):
                parsed = parse_args([
                    "--activation-preprocessing", preprocessing,
                    "--stage2-preprocessing", preprocessing,
                ])
                self.assertEqual(
                    parsed.activation_preprocessing, preprocessing
                )
                self.assertEqual(
                    parsed.stage2_preprocessing, preprocessing
                )

        for option in (
            "--activation-preprocessing", "--stage2-preprocessing",
        ):
            with self.subTest(option=option):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_args([option, "shared"])

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--model", "two-stage"])

    def _arff_file(self):
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".arff", delete=False, encoding="utf-8"
        )
        handle.write("""
@relation 'runner-toy -C 2'
@attribute label0 {0,1}
@attribute label1 {0,1}
@attribute x numeric
@data
1,0,0.0
0,1,1.0
1,0,0.1
0,1,1.1
""")
        handle.close()
        self.addCleanup(
            lambda: os.path.exists(handle.name) and os.unlink(handle.name)
        )
        return handle.name

    def test_two_stage_runner_uses_full_prequential_stream_and_identity(self):
        config = TwoStageConfig(
            cooccurrence_decay=0.0,
            global_min_effective_samples=2.0,
            cohesion_min_effective_samples=2.0,
            nursery_min_label_mass=1.0,
            forced_recluster_interval=1,
            cluster_method="greedy_modularity",
            threshold_min_samples=2,
            threshold_update_frequency=2,
            activation_learning_rate=0.1,
            activation_preprocessing="none",
            gate_threshold=0.51,
            gate_margin=0,
            stage2_preprocessing="sparse_rms",
            stage2_scaler_decay=0.002,
            stage2_scaler_clip=7.5,
            stage2_scaler_floor=0.02,
            random_state=3,
        )
        result = run_experiment_realdata(
            self._arff_file(), "runner-toy", show_progress=False,
            config=config,
            injected_drift_sample=2,
        )

        self.assertEqual(result["model"], "TwoStageMLDynED")
        self.assertEqual(result["variant"], experiment_variant(config))
        self.assertEqual(result["protocol"], "full_stream_test_then_train")
        self.assertEqual(result["n_train"], 0)
        self.assertEqual(result["n_test"], 4)
        self.assertEqual(result["n_stream"], 4)
        self.assertEqual(result["n_labels"], 2)
        self.assertEqual(result["random_state"], 3)
        self.assertIsNone(result["sample_limit"])
        self.assertFalse(result["feature_microclusters_enabled"])
        self.assertEqual(result["activation_learning_rate"], 0.1)
        self.assertEqual(result["activation_preprocessing"], "none")
        self.assertEqual(result["activation_threshold"], 0.51)
        self.assertEqual(result["activation_margin"], 0)
        self.assertEqual(result["final_gamma"], 1.0)
        self.assertEqual(result["stage2_preprocessing"], "sparse_rms")
        self.assertEqual(result["stage2_scaler_decay"], 0.002)
        self.assertEqual(result["stage2_scaler_clip"], 7.5)
        self.assertEqual(result["stage2_scaler_floor"], 0.02)
        self.assertIn("label_miss_rate", result)
        self.assertIn("activation_cluster_miss_rate", result)
        self.assertIn("activation_label_miss_rate", result)
        self.assertIn("br_label_miss_rate", result)
        self.assertEqual(result["activators_scored"], 6)
        self.assertEqual(result["activators_trained"], 6)
        self.assertEqual(result["labels_scored"], 6)
        self.assertEqual(result["labels_trained"], 6)
        self.assertEqual(result["scoring_fraction_of_flat"], 0.75)
        self.assertEqual(result["training_fraction_of_flat"], 0.75)
        self.assertIn("partition_change_count", result)
        self.assertIn("scoring_fraction_of_flat", result)
        self.assertTrue(result["adwin_enabled"])
        self.assertEqual(result["adwin_drift_count"], 0)
        self.assertEqual(result["adwin_retrain_count"], 0)
        self.assertIn(
            "adwin-d0.002-clock32-window1000-worse-only",
            result["variant"],
        )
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

    def test_synthetic_partial_dict_config_keeps_every_alarm_policy(self):
        result = run_experiment(
            self._arff_file(), "runner-toy", config={"random_state": 7}
        )
        self.assertFalse(result["adwin_deterioration_only"])
        self.assertIn("two-sided", result["variant"])

    def test_standard_runner_keeps_warmup_out_of_prequential_count(self):
        result = run_experiment(
            self._arff_file(), "runner-toy", batch_train_ratio=0.5,
            config=TwoStageConfig(
                cooccurrence_decay=0.0,
                global_min_effective_samples=2.0,
                cohesion_min_effective_samples=2.0,
                nursery_min_label_mass=1.0,
                forced_recluster_interval=1,
                cluster_method="greedy_modularity",
                activation_learning_rate=0.1,
                activation_preprocessing="none",
                gate_threshold=0.51,
                gate_margin=0,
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
        self.assertFalse(result["feature_microclusters_enabled"])
        self.assertIn("label_miss_rate", result)
        self.assertEqual(result["activation_preprocessing"], "none")
        self.assertEqual(result["activation_threshold"], 0.51)
        self.assertEqual(result["activation_margin"], 0)
        self.assertEqual(result["activators_scored"], 4)
        self.assertEqual(result["activators_trained"], 6)
        self.assertEqual(result["labels_scored"], 2)
        self.assertEqual(result["labels_trained"], 6)
        self.assertEqual(result["scoring_fraction_of_flat"], 0.5)
        self.assertEqual(result["training_fraction_of_flat"], 0.75)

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
        variants_by_trigger = {
            "q-plus-cohesion": experiment_variant(TwoStageConfig()),
            "q-only": experiment_variant(TwoStageConfig(
                enable_cohesion_trigger=False
            )),
            "cohesion-only": experiment_variant(TwoStageConfig(
                enable_global_trigger=False
            )),
            "triggers-disabled": experiment_variant(TwoStageConfig(
                enable_global_trigger=False, enable_cohesion_trigger=False
            )),
        }
        for trigger_name, variant in variants_by_trigger.items():
            with self.subTest(trigger=trigger_name):
                self.assertTrue(variant.startswith(
                    "no-feature-clusters_"
                ))
                self.assertIn("_%s_" % trigger_name, variant)
                self.assertIn(
                    "_logistic-activation-threshold-0.05-margin-1_gamma-1_",
                    variant,
                )
        variants = {
            experiment_variant(TwoStageConfig(stage2_preprocessing=mode))
            for mode in ("sparse_rms", "rms", "none")
        }
        self.assertEqual(len(variants), 3)
        activation_variants = {
            experiment_variant(TwoStageConfig(
                activation_preprocessing=mode
            ))
            for mode in ("sparse_rms", "rms", "none")
        }
        self.assertEqual(len(activation_variants), 3)
        self.assertIn(
            "activator-lr0.05-l20-sparse-rms-d0-floor0.01-clip10",
            experiment_variant(TwoStageConfig()),
        )
        self.assertIn(
            "stage2-sparse-rms-d0-floor0.01-clip10", experiment_variant(
            TwoStageConfig()
            )
        )
        self.assertNotEqual(
            experiment_variant(TwoStageConfig()),
            experiment_variant(TwoStageConfig(
                gate_threshold=0.5,
                gate_margin=0,
                stage_coupling_gamma=0.8,
            )),
        )
        self.assertIn(
            "adwin-off",
            experiment_variant(TwoStageConfig(enable_adwin=False)),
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
