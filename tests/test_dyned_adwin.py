import math
import sys
import types
import unittest
from unittest import mock

from dyned_adwin import ADWINDetector


class FakeRiverADWIN:
    instances = []

    def __init__(self, delta=0.002, clock=32):
        self.delta = delta
        self.clock = clock
        self.width = 0.0
        self.estimation = 0.0
        self.drift_detected = False
        self.values = []
        self.__class__.instances.append(self)

    def update(self, value):
        self.values.append(value)
        self.width = float(len(self.values))
        self.estimation = sum(self.values) / len(self.values)
        self.drift_detected = value >= 0.75


class FakeMultiflowADWIN:
    instances = []

    def __init__(self, delta=0.002):
        self.delta = delta
        self.clock = None
        self.width = 0
        self.estimation = 0.0
        self._change = False
        self.values = []
        self.__class__.instances.append(self)

    def set_clock(self, clock):
        self.clock = clock

    def add_element(self, value):
        self.values.append(value)
        self.width = len(self.values)
        self.estimation = sum(self.values) / len(self.values)
        self._change = value >= 0.5

    def detected_change(self):
        return self._change


def fake_package(name):
    package = types.ModuleType(name)
    package.__path__ = []
    return package


class ADWINDetectorTests(unittest.TestCase):
    def setUp(self):
        FakeRiverADWIN.instances.clear()
        FakeMultiflowADWIN.instances.clear()

    def _fake_backends(self, river=True, multiflow=True):
        modules = {}
        if river:
            river_package = fake_package("river")
            river_drift = types.ModuleType("river.drift")
            river_drift.ADWIN = FakeRiverADWIN
            river_package.drift = river_drift
            modules.update({"river": river_package, "river.drift": river_drift})
        else:
            modules.update({"river": None, "river.drift": None})

        if multiflow:
            multiflow_package = fake_package("skmultiflow")
            multiflow_drift = types.ModuleType("skmultiflow.drift_detection")
            multiflow_drift.ADWIN = FakeMultiflowADWIN
            multiflow_package.drift_detection = multiflow_drift
            modules.update({
                "skmultiflow": multiflow_package,
                "skmultiflow.drift_detection": multiflow_drift,
            })
        else:
            modules.update({
                "skmultiflow": None,
                "skmultiflow.drift_detection": None,
            })
        return mock.patch.dict(sys.modules, modules)

    def test_prefers_river_and_normalizes_update_results(self):
        with self._fake_backends(river=True, multiflow=True):
            detector = ADWINDetector(delta=0.01, clock=7)
            self.assertEqual(detector.backend, "river")
            self.assertEqual(len(FakeRiverADWIN.instances), 1)
            self.assertEqual(len(FakeMultiflowADWIN.instances), 0)
            self.assertFalse(detector.update(0.25))
            self.assertTrue(detector.update(1.0))

        self.assertTrue(detector.drift_detected)
        self.assertEqual(detector.width, 2.0)
        self.assertEqual(detector.estimation, 0.625)
        self.assertEqual(detector.diagnostics(), {
            "backend": "river",
            "delta": 0.01,
            "clock": 7,
            "width": 2.0,
            "estimation": 0.625,
            "drift_detected": True,
        })

    def test_falls_back_to_multiflow_and_applies_clock(self):
        with self._fake_backends(river=False, multiflow=True):
            detector = ADWINDetector(delta=0.03, clock=11)
            self.assertEqual(detector.backend, "scikit-multiflow")
            backend = FakeMultiflowADWIN.instances[0]
            self.assertEqual(backend.delta, 0.03)
            self.assertEqual(backend.clock, 11)
            self.assertFalse(detector.update(0.1))
            self.assertTrue(detector.update(0.9))
            self.assertEqual(detector.width, 2.0)
            self.assertEqual(detector.estimation, 0.5)

    def test_fresh_returns_an_empty_detector_with_the_same_parameters(self):
        with self._fake_backends(river=True, multiflow=False):
            detector = ADWINDetector(delta=0.04, clock=5)
            detector.update(1.0)
            fresh = detector.fresh()

            self.assertIsNot(fresh, detector)
            self.assertEqual(fresh.backend, "river")
            self.assertEqual(fresh.delta, detector.delta)
            self.assertEqual(fresh.clock, detector.clock)
            self.assertEqual(fresh.width, 0.0)
            self.assertFalse(fresh.drift_detected)

    def test_acknowledge_keeps_the_cut_window_and_clears_the_alarm(self):
        with self._fake_backends(river=True, multiflow=False):
            detector = ADWINDetector(delta=0.04, clock=5)
            self.assertTrue(detector.update(1.0))
            width = detector.width
            estimate = detector.estimation

            detector.acknowledge_change()

            self.assertFalse(detector.drift_detected)
            self.assertFalse(FakeRiverADWIN.instances[0].drift_detected)
            self.assertEqual(detector.width, width)
            self.assertEqual(detector.estimation, estimate)

    def test_validates_delta_and_clock_before_loading_a_backend(self):
        invalid_deltas = (None, True, 0, 1, -0.1, math.inf, math.nan, "x")
        for value in invalid_deltas:
            with self.subTest(delta=value):
                with self.assertRaisesRegex(ValueError, "delta"):
                    ADWINDetector(delta=value)

        invalid_clocks = (None, True, 0, -1, 1.5, math.inf, math.nan, "x")
        for value in invalid_clocks:
            with self.subTest(clock=value):
                with self.assertRaisesRegex(ValueError, "clock"):
                    ADWINDetector(clock=value)

    def test_rejects_nonfinite_observations(self):
        with self._fake_backends(river=True, multiflow=False):
            detector = ADWINDetector()
            for value in (None, math.inf, -math.inf, math.nan, "bad"):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "observations"):
                        detector.update(value)

    def test_missing_backends_raise_an_actionable_import_error(self):
        with self._fake_backends(river=False, multiflow=False):
            with self.assertRaisesRegex(ImportError, "install.*river"):
                ADWINDetector()

    def test_real_adwin_detects_a_clear_mean_shift_when_available(self):
        try:
            detector = ADWINDetector(delta=0.1, clock=1)
        except ImportError:
            self.skipTest("no real ADWIN backend is installed")

        first_alarm = None
        for sample_index, value in enumerate(
            [0.0] * 64 + [1.0] * 128, start=1
        ):
            if detector.update(value):
                first_alarm = sample_index
                break

        self.assertIsNotNone(first_alarm)
        self.assertGreater(first_alarm, 64)
        self.assertLessEqual(first_alarm, 192)
        self.assertLess(detector.width, first_alarm)
        if detector.backend == "river":
            detector.acknowledge_change()
            detector.update(1.0)
            self.assertGreater(detector.width, 1.0)


if __name__ == "__main__":
    unittest.main()
