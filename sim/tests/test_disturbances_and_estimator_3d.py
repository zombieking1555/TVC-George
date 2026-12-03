"""Tests for 3D disturbances and the 3D error-state Extended Kalman Filter."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tvc_drone.controllers.lqr_3d import LQRConfig3D, design_lqr_3d
from tvc_drone.logging_viz.csv_export import save_simulation_3d_csv
from tvc_drone.physics.actuators import ActuatorParameters3D
from tvc_drone.physics.disturbances import DisturbanceConfig, DisturbanceProfile
from tvc_drone.physics.physics_3d import VehicleParameters3D
from tvc_drone.sensors_estimation.estimator import (
    EstimatorConfig,
    ExtendedKalmanFilter,
)
from tvc_drone.sensors_estimation.sensors import SensorConfig3D, SensorSuite3D
from tvc_drone.sim.references_3d import ReferenceState3D
from tvc_drone.sim.simulation_3d import run_simulation_3d, simulation_profile_3d


class Disturbances3DTests(unittest.TestCase):
    def test_disabled_disturbances_return_zero_vectors(self) -> None:
        profile = DisturbanceProfile(DisturbanceConfig())
        sample = profile.evaluate(1.5)
        np.testing.assert_array_equal(sample.force_world_n, np.zeros(3))
        np.testing.assert_array_equal(sample.torque_body_nm, np.zeros(3))

    def test_seeded_3d_disturbances_are_reproducible_and_respect_zero_yaw(self) -> None:
        config = DisturbanceConfig(
            enabled=True,
            constant_force_world_n=(0.1, -0.2, 0.05),
            periodic_force_amplitude_world_n=(0.2, 0.2, 0.1),
            constant_torque_body_nm=(0.01, -0.01, 0.0),
            stochastic_force_std_n=(0.05, 0.05, 0.05),
            stochastic_torque_std_body_nm=(0.005, 0.005, 0.0),
            random_seed=42,
        )
        first = DisturbanceProfile(config)
        second = DisturbanceProfile(config)
        for t in (0.0, 0.15, 0.42, 1.25):
            s1 = first.evaluate(t)
            s2 = second.evaluate(t)
            np.testing.assert_array_equal(s1.force_world_n, s2.force_world_n)
            np.testing.assert_array_equal(s1.torque_body_nm, s2.torque_body_nm)
            self.assertEqual(s1.torque_body_nm[2], 0.0)

    def test_mild_profile_enables_disturbances_with_zero_z_torque(self) -> None:
        config = simulation_profile_3d("mild")
        self.assertTrue(config.disturbance_config.enabled)
        self.assertEqual(config.disturbance_config.constant_torque_body_nm[2], 0.0)
        self.assertEqual(
            config.disturbance_config.periodic_torque_amplitude_body_nm[2], 0.0
        )
        self.assertEqual(
            config.disturbance_config.stochastic_torque_std_body_nm[2], 0.0
        )


class Estimator3DTests(unittest.TestCase):
    def test_ekf_estimates_accelerometer_bias_with_latency(self) -> None:
        vehicle = VehicleParameters3D()
        actuators = ActuatorParameters3D()
        sensor_config = SensorConfig3D(
            accelerometer_noise_std_m_s2=(0.02, 0.02, 0.02),
            accelerometer_bias_m_s2=(0.12, -0.08, 0.10),
            accelerometer_resolution_m_s2=(0.01, 0.01, 0.01),
            accelerometer_update_frequency_hz=100.0,
            accelerometer_latency_s=0.02,
            gyro_noise_std_rad_s=(0.002, 0.002, 0.002),
            position_noise_std_m=(0.01, 0.01, 0.01),
            velocity_noise_std_m_s=(0.01, 0.01, 0.01),
            attitude_noise_std_rad=(np.deg2rad(0.1),) * 3,
            random_seed=19,
        )
        sensors = SensorSuite3D(sensor_config)
        true_state = np.array(
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        true_actuators = np.array([9.81, 0.0, 0.0, 0.0, 0.0])
        hover = np.array([9.81, 0.0, 0.0])
        specific_force = np.array([0.0, 0.0, 9.81])

        initial = sensors.measure(0.0, true_state, true_actuators, specific_force)
        ekf = ExtendedKalmanFilter(
            vehicle,
            actuators,
            sensor_config,
            EstimatorConfig(enabled=True),
            initial,
            gravity_m_s2=9.81,
            initial_time_s=0.0,
        )
        for step in range(1, 101):
            time_s = step * 0.02
            measurement = sensors.measure(
                time_s, true_state, true_actuators, specific_force
            )
            ekf.update(time_s, measurement, hover)

        np.testing.assert_allclose(
            ekf.accelerometer_bias,
            sensor_config.accelerometer_bias_m_s2,
            atol=0.06,
        )
        for axis in range(3):
            self.assertIn(
                15 + axis,
                np.flatnonzero(
                    ekf._last_channel_times > -np.inf
                ).tolist(),
            )

    def test_ekf_estimates_gyro_bias_and_smooths_noisy_measurements(self) -> None:
        vehicle = VehicleParameters3D()
        actuators = ActuatorParameters3D()
        sensor_config = SensorConfig3D(
            position_noise_std_m=(0.03, 0.03, 0.03),
            velocity_noise_std_m_s=(0.05, 0.05, 0.05),
            attitude_noise_std_rad=(np.deg2rad(0.5),) * 3,
            gyro_noise_std_rad_s=(0.01, 0.01, 0.01),
            gyro_bias_rad_s=(0.04, -0.03, 0.02),
            random_seed=7,
        )
        sensors = SensorSuite3D(sensor_config)
        true_state = np.array(
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        true_actuators = np.array([9.81, 0.0, 0.0, 0.0, 0.0])
        specific_force = np.array([0.0, 0.0, 9.81])
        hover_cmd = np.array([9.81, 0.0, 0.0])

        init_meas = sensors.measure(0.0, true_state, true_actuators, specific_force)
        ekf = ExtendedKalmanFilter(
            vehicle,
            actuators,
            sensor_config,
            EstimatorConfig(enabled=True),
            init_meas,
            gravity_m_s2=9.81,
            initial_time_s=0.0,
        )
        raw_pos_errors = []
        est_pos_errors = []
        for step in range(1, 51):
            t = step * 0.02
            meas = sensors.measure(t, true_state, true_actuators, specific_force)
            est_phys, _ = ekf.update(t, meas, hover_cmd)
            raw_pos_errors.append(np.linalg.norm(meas.physical_state[:3] - true_state[:3]))
            est_pos_errors.append(np.linalg.norm(est_phys[:3] - true_state[:3]))

        self.assertLess(np.mean(est_pos_errors[-20:]), np.mean(raw_pos_errors[-20:]))
        np.testing.assert_allclose(ekf.gyro_bias, [0.04, -0.03, 0.02], atol=0.025)

    def test_simulation_with_disturbances_and_ekf_logs_and_exports_csv(self) -> None:
        vehicle = VehicleParameters3D()
        actuators = ActuatorParameters3D()
        hover = np.zeros(13, dtype=float)
        hover[2] = 1.0
        hover[6] = 1.0
        eq_cmd = np.array([9.81, 0.0, 0.0])
        lqr_cfg = LQRConfig3D()
        lqr = design_lqr_3d(
            vehicle,
            hover,
            eq_cmd,
            eq_cmd,
            lqr_cfg.q_matrix,
            lqr_cfg.r_matrix,
            actuators,
        )
        profile = simulation_profile_3d("mild", duration_s=0.5)
        result = run_simulation_3d(
            vehicle,
            actuators,
            hover,
            ReferenceState3D(position_world_m=(0.0, 0.0, 1.0)),
            lqr,
            duration_s=0.5,
            control_period_s=0.02,
            sensor_config=profile.sensor_config,
            disturbance_config=profile.disturbance_config,
            estimator_config=profile.estimator_config,
        )
        self.assertIsNotNone(result.estimated_state)
        self.assertIsNotNone(result.estimated_actuator_state)
        self.assertIsNotNone(result.disturbance_force_world_n)
        self.assertIsNotNone(result.disturbance_torque_body_nm)
        assert result.disturbance_torque_body_nm is not None
        np.testing.assert_array_equal(result.disturbance_torque_body_nm[:, 2], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = save_simulation_3d_csv(
                result, {"TEST": True}, output_directory=Path(tmp)
            )
            with csv_path.open("r", encoding="utf-8") as handle:
                rows = [
                    row
                    for row in csv.reader(handle)
                    if row and not row[0].startswith("#")
                ]
            header = rows[0]
            self.assertIn("estimated_x_m", header)
            self.assertIn("estimated_thrust_n", header)
            self.assertIn("disturbance_force_x_n", header)
            self.assertIn("disturbance_torque_z_nm", header)
