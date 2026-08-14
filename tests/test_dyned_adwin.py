import math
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
        self._drift_detected = False
        self.values = []
        self.__class__.instances.append(self)

    @property
    def drift_detected(self):
        return self._drift_detected

    def update(self, value):
        self.values.append(value)
        self.width = float(len(self.values))
        self.estimation = sum(self.values) / len(self.values)
        self._drift_detected = value >= 0.75


class ADWINDetectorTests(unittest.TestCase):
    def setUp(self):
        FakeRiverADWIN.instances.clear()

    def test_constructs_river_with_validated_parameters(self):
        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector(delta=0.01, clock=7)

        self.assertEqual(detector.backend, "river")
        self.assertEqual(detector.delta, 0.01)
        self.assertEqual(detector.clock, 7)
        self.assertEqual(len(FakeRiverADWIN.instances), 1)
        backend = FakeRiverADWIN.instances[0]
        self.assertEqual(backend.delta, 0.01)
        self.assertEqual(backend.clock, 7)

    def test_updates_and_reports_river_diagnostics(self):
        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector(delta=0.01, clock=7)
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

    def test_fresh_returns_an_empty_detector_with_the_same_parameters(self):
        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector(delta=0.04, clock=5)
            detector.update(1.0)
            fresh = detector.fresh()

        self.assertIsNot(fresh, detector)
        self.assertEqual(fresh.backend, "river")
        self.assertEqual(fresh.delta, detector.delta)
        self.assertEqual(fresh.clock, detector.clock)
        self.assertEqual(fresh.width, 0.0)
        self.assertFalse(fresh.drift_detected)
        self.assertEqual(len(FakeRiverADWIN.instances), 2)

    def test_acknowledge_keeps_the_cut_window_and_clears_the_alarm(self):
        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector(delta=0.04, clock=5)
            self.assertTrue(detector.update(1.0))
            width = detector.width
            estimate = detector.estimation
            detector.acknowledge_change()

        self.assertFalse(detector.drift_detected)
        self.assertFalse(detector._detector.drift_detected)
        self.assertEqual(detector.width, width)
        self.assertEqual(detector.estimation, estimate)

    def test_validates_delta_and_clock_before_constructing_river(self):
        with mock.patch("dyned_adwin.RiverADWIN") as river_adwin:
            for value in (True, 0, 1, -0.1, math.inf, math.nan):
                with self.subTest(delta=value):
                    with self.assertRaisesRegex(ValueError, "delta"):
                        ADWINDetector(delta=value)
            for value in (True, 0, -1, 1.5, math.inf, math.nan):
                with self.subTest(clock=value):
                    with self.assertRaisesRegex(ValueError, "clock"):
                        ADWINDetector(clock=value)
            river_adwin.assert_not_called()

    def test_conversion_failures_propagate_natively(self):
        with self.assertRaises(TypeError):
            ADWINDetector(delta=None)
        with self.assertRaises(ValueError):
            ADWINDetector(delta="not-a-number")
        with self.assertRaises(TypeError):
            ADWINDetector(clock=None)
        with self.assertRaises(ValueError):
            ADWINDetector(clock="not-a-number")

    def test_observation_and_river_failures_propagate_natively(self):
        update_error = RuntimeError("River update failed")
        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector()
            detector._detector.update = mock.Mock(side_effect=update_error)
            with self.assertRaises(RuntimeError) as raised:
                detector.update(0.5)
            self.assertIs(raised.exception, update_error)

        constructor_error = OSError("River constructor failed")

        class BrokenRiverADWIN:
            def __init__(self, **_kwargs):
                raise constructor_error

        with mock.patch("dyned_adwin.RiverADWIN", BrokenRiverADWIN):
            with self.assertRaises(OSError) as raised:
                ADWINDetector()
        self.assertIs(raised.exception, constructor_error)

        with mock.patch("dyned_adwin.RiverADWIN", FakeRiverADWIN):
            detector = ADWINDetector()
            with self.assertRaisesRegex(ValueError, "observations"):
                detector.update(math.inf)
            with self.assertRaises(TypeError):
                detector.update(None)

    def test_real_river_detects_a_clear_mean_shift(self):
        detector = ADWINDetector(delta=0.1, clock=1)
        first_alarm = None
        for sample_index, value in enumerate(
            [0.0] * 64 + [1.0] * 128, start=1
        ):
            if detector.update(value):
                first_alarm = sample_index
                break

        self.assertEqual(detector.backend, "river")
        self.assertIsNotNone(first_alarm)
        self.assertGreater(first_alarm, 64)
        self.assertLessEqual(first_alarm, 192)
        self.assertLess(detector.width, first_alarm)
        detector.acknowledge_change()
        detector.update(1.0)
        self.assertGreater(detector.width, 1.0)


if __name__ == "__main__":
    unittest.main()
