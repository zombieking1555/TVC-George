"""Tests for sensor measurement noise, resolution, rate, and latency."""

import unittest

import numpy as np

from attitude import quaternion_from_euler
from parameters import SensorConfig, SensorConfig3D, VehicleParameters3D
from physics_3d import evaluate_dynamics_3d
from sensors import SensorSuite, SensorSuite3D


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


class SensorSuite3DTests(unittest.TestCase):
    @staticmethod
    def _state() -> np.ndarray:
        return np.array(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.1,
                0.2,
                0.3,
            ],
            dtype=float,
        )

    @staticmethod
    def _actuators() -> np.ndarray:
        return np.array([9.81, 0.01, -0.02, 0.1, -0.2], dtype=float)

    def test_ideal_3d_channels_preserve_state_and_sensor_frames(self) -> None:
        config = SensorConfig3D()
        state = self._state()
        actuators = self._actuators()
        specific_force = np.array([0.0, 0.0, 9.81])

        measured = SensorSuite3D(config).measure(
            0.0, state, actuators, specific_force
        )

        self.assertTrue(config.is_ideal)
        np.testing.assert_array_equal(measured.physical_state, state)
        np.testing.assert_array_equal(measured.actuator_state, actuators)
        np.testing.assert_array_equal(
            measured.accelerometer_specific_force_body_m_s2, specific_force
        )
        self.assertEqual(measured.physical_sample_time_s.shape, (16,))
        self.assertEqual(measured.actuator_sample_time_s.shape, (5,))

    def test_accelerometer_reports_gravity_excluded_body_specific_force(self) -> None:
        quaternion = quaternion_from_euler(0.0, np.pi / 2.0, 0.0)
        state = self._state()
        state[6:10] = quaternion
        dynamics = evaluate_dynamics_3d(
            state,
            [5.0, 0.0, 0.0],
            VehicleParameters3D(propulsion_point_body_m=(0.0, 0.0, 0.0)),
        )

        np.testing.assert_allclose(
            dynamics.specific_force_body_m_s2, [0.0, 0.0, 5.0], atol=1e-12
        )
        measured = SensorSuite3D(SensorConfig3D()).measure(
            0.0,
            state,
            self._actuators(),
            dynamics.specific_force_body_m_s2,
        )
        np.testing.assert_allclose(
            measured.accelerometer_specific_force_body_m_s2,
            [0.0, 0.0, 5.0],
            atol=1e-12,
        )

    def test_accelerometer_resolution_quantizes_each_body_axis(self) -> None:
        config = SensorConfig3D(
            accelerometer_resolution_m_s2=(0.1, 0.1, 0.1)
        )
        measured = SensorSuite3D(config).measure(
            0.0,
            self._state(),
            self._actuators(),
            [1.04, 2.06, 3.04],
        )

        np.testing.assert_allclose(
            measured.accelerometer_specific_force_body_m_s2, [1.0, 2.1, 3.0]
        )

    def test_3d_noise_bias_and_drift_are_seed_reproducible(self) -> None:
        config = SensorConfig3D(
            position_noise_std_m=(0.1, 0.2, 0.3),
            position_bias_m=(0.01, -0.02, 0.03),
            accelerometer_noise_std_m_s2=(0.1, 0.1, 0.1),
            accelerometer_bias_m_s2=(0.1, 0.0, -0.1),
            accelerometer_bias_drift_std_m_s2_sqrt_s=(0.01, 0.02, 0.03),
            gyro_noise_std_rad_s=(0.01, 0.02, 0.03),
            gyro_bias_rad_s=(0.001, -0.002, 0.003),
            gyro_bias_drift_std_rad_s_sqrt_s=(0.001, 0.002, 0.003),
            attitude_noise_std_rad=(0.001, 0.002, 0.003),
            random_seed=42,
        )
        first = SensorSuite3D(config)
        repeated = SensorSuite3D(config)
        state = self._state()
        actuators = self._actuators()
        samples = []

        for time_s in (0.0, 0.1, 0.4):
            samples.append(
                (
                    first.measure(time_s, state, actuators, [0.0, 0.0, 9.81]),
                    repeated.measure(time_s, state, actuators, [0.0, 0.0, 9.81]),
                )
            )

        for measurement, repeated_measurement in samples:
            np.testing.assert_array_equal(
                measurement.physical_state, repeated_measurement.physical_state
            )
            np.testing.assert_array_equal(
                measurement.accelerometer_specific_force_body_m_s2,
                repeated_measurement.accelerometer_specific_force_body_m_s2,
            )
            np.testing.assert_allclose(
                np.linalg.norm(measurement.physical_state[6:10]), 1.0, atol=1e-12
            )
        self.assertFalse(
            np.array_equal(
                samples[0][0].physical_state[:3], samples[1][0].physical_state[:3]
            )
        )

    def test_3d_channel_latency_and_gimbal_encoders(self) -> None:
        config = SensorConfig3D(
            position_update_frequency_hz=2.0,
            position_latency_s=0.25,
            gimbal_encoder_resolution_rad=(0.1, 0.1),
        )
        sensors = SensorSuite3D(config)
        state = self._state()
        actuators = self._actuators()
        sensors.measure(0.0, state, actuators, [0.0, 0.0, 0.0])

        changed_state = state.copy()
        changed_state[0:3] = [10.0, 20.0, 30.0]
        changed_actuators = actuators.copy()
        changed_actuators[1:3] = [0.14, 0.27]
        delayed = sensors.measure(
            0.5, changed_state, changed_actuators, [0.0, 0.0, 0.0]
        )
        delivered = sensors.measure(
            0.75, changed_state, changed_actuators, [0.0, 0.0, 0.0]
        )

        np.testing.assert_array_equal(delayed.physical_state[:3], state[:3])
        np.testing.assert_array_equal(delivered.physical_state[:3], changed_state[:3])
        np.testing.assert_allclose(delivered.actuator_state[1:3], [0.1, 0.3])

    def test_3d_sensor_config_rejects_invalid_vectors_and_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "accelerometer_noise_std_m_s2"):
            SensorConfig3D(accelerometer_noise_std_m_s2=(-0.1, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "gyro_latency_s"):
            SensorConfig3D(gyro_latency_s=-0.1)
        with self.assertRaisesRegex(ValueError, "gimbal_encoder_resolution_rad"):
            SensorConfig3D(gimbal_encoder_resolution_rad=(0.0, -0.1))

        with self.assertRaisesRegex(ValueError, "physical_state"):
            SensorSuite3D(SensorConfig3D()).measure(
                0.0, np.zeros(6), self._actuators(), np.zeros(3)
            )


if __name__ == "__main__":
    unittest.main()
