"""Tests for sensor measurement noise, resolution, rate, and latency."""

import unittest

import numpy as np

from parameters import SensorConfig
from sensors import SensorSuite


class SensorSuiteTests(unittest.TestCase):
    def test_ideal_sensor_channels_preserve_ground_truth(self) -> None:
        sensors = SensorSuite(SensorConfig())
        state = np.array([1.0, 2.0, 3.0, 4.0, 0.2, -0.3])
        actuators = np.array([9.81, 0.04, -0.1])

        measured = sensors.measure(0.0, state, actuators)

        np.testing.assert_array_equal(measured.physical_state, state)
        np.testing.assert_array_equal(measured.actuator_state, actuators)

    def test_channel_update_frequency_and_latency_hold_previous_measurement(self) -> None:
        sensors = SensorSuite(
            SensorConfig(
                position_update_frequency_hz=2.0,
                position_latency_s=0.25,
            )
        )
        initial = np.zeros(6)
        actuators = np.zeros(3)
        sensors.measure(0.0, initial, actuators)

        too_early = sensors.measure(
            0.1, np.array([10.0, 20.0, 0.0, 0.0, 0.0, 0.0]), actuators
        )
        sampled = sensors.measure(
            0.5, np.array([10.0, 20.0, 0.0, 0.0, 0.0, 0.0]), actuators
        )
        still_delayed = sensors.measure(
            0.7, np.array([30.0, 40.0, 0.0, 0.0, 0.0, 0.0]), actuators
        )
        delivered = sensors.measure(
            0.75, np.array([30.0, 40.0, 0.0, 0.0, 0.0, 0.0]), actuators
        )

        np.testing.assert_array_equal(too_early.physical_state[:2], [0.0, 0.0])
        np.testing.assert_array_equal(sampled.physical_state[:2], [0.0, 0.0])
        np.testing.assert_array_equal(still_delayed.physical_state[:2], [0.0, 0.0])
        np.testing.assert_array_equal(delivered.physical_state[:2], [10.0, 20.0])

    def test_sensor_noise_is_reproducible_and_resolution_is_applied(self) -> None:
        config = SensorConfig(
            position_noise_std_m=(0.2, 0.2),
            position_resolution_m=(0.1, 0.1),
            gyro_bias_rad_s=0.03,
            random_seed=42,
        )
        state = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        actuators = np.zeros(3)
        first = SensorSuite(config).measure(0.0, state, actuators)
        repeated = SensorSuite(config).measure(0.0, state, actuators)

        np.testing.assert_array_equal(
            first.physical_state, repeated.physical_state
        )
        self.assertAlmostEqual(first.physical_state[5], 0.03)
        np.testing.assert_allclose(
            first.physical_state[:2] * 10.0,
            np.round(first.physical_state[:2] * 10.0),
        )
        self.assertFalse(np.array_equal(first.physical_state[:2], state[:2]))

    def test_sensor_configuration_rejects_invalid_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "position_noise_std_m"):
            SensorConfig(position_noise_std_m=(-0.1, 0.0))
        with self.assertRaisesRegex(ValueError, "gyro_latency_s"):
            SensorConfig(gyro_latency_s=-0.1)
        with self.assertRaisesRegex(ValueError, "random_seed"):
            SensorConfig(random_seed=-1)


if __name__ == "__main__":
    unittest.main()
