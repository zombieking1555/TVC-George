"""Regression tests for configurable 3D sensors and actuator limits."""

import unittest
from dataclasses import replace

import numpy as np

from tvc_drone.physics.actuators import evaluate_actuator_dynamics_3d
from tvc_drone.physics.attitude import quaternion_from_euler
from tvc_drone.controllers.hybrid_controller_3d import HybridHandoffConfig3D
from tvc_drone.controllers.lqr_3d import design_lqr_3d
from tvc_drone.controllers.nmpc_3d import NMPCConfig3D
from tvc_drone.physics.actuators import ActuatorParameters3D
from tvc_drone.physics.physics_3d import VehicleParameters3D
from tvc_drone.sensors_estimation.sensors import SensorConfig3D, SensorSuite3D
from tvc_drone.sim.references_3d import ReferenceState3D
from tvc_drone.sim.simulation_3d import (
    SimulationConfig3D,
    run_simulation_3d,
    simulation_profile_3d,
)


class Phase2Configuration3DTests(unittest.TestCase):
    def test_mild_profile_translates_planar_sensor_characteristics(self) -> None:
        config = simulation_profile_3d("mild")

        self.assertEqual(config.profile_name, "mild")
        self.assertEqual(config.sensor_config.position_noise_std_m, (0.01,) * 3)
        self.assertEqual(config.sensor_config.velocity_noise_std_m_s, (0.02,) * 3)
        np.testing.assert_allclose(
            config.sensor_config.attitude_noise_std_rad,
            (np.deg2rad(0.3),) * 3,
        )
        self.assertEqual(config.sensor_config.position_update_frequency_hz, 25.0)
        self.assertEqual(config.sensor_config.position_latency_s, 0.025)
        self.assertEqual(config.sensor_config.random_seed, 81)
        self.assertEqual(
            config.actuator_parameters.maximum_gimbal_angular_velocity_rad_s,
            (np.deg2rad(270.0),) * 2,
        )
        self.assertEqual(
            config.actuator_parameters.maximum_gimbal_angular_acceleration_rad_s2,
            (np.deg2rad(720.0),) * 2,
        )

    def test_sensor_and_actuator_configuration_overrides_are_supported(self) -> None:
        base = simulation_profile_3d("mild")
        sensors = replace(base.sensor_config, position_noise_std_m=(0.0,) * 3)
        actuators = replace(
            base.actuator_parameters,
            maximum_gimbal_angular_velocity_rad_s=(1.0, 2.0),
        )
        configured = SimulationConfig3D(
            sensor_config=sensors,
            actuator_parameters=actuators,
            profile_name="custom",
        )

        self.assertEqual(configured.sensor_config.position_noise_std_m, (0.0,) * 3)
        self.assertEqual(
            configured.actuator_parameters.maximum_gimbal_angular_velocity_rad_s,
            (1.0, 2.0),
        )

    def test_controller_configs_are_available_from_the_simulation_profile(self) -> None:
        nmpc = NMPCConfig3D(horizon_steps=4, solver_maxls=12)
        handoff = HybridHandoffConfig3D(
            consecutive_updates=3,
            lqr_control_period_s=0.02,
        )

        config = simulation_profile_3d(
            "ideal",
            nmpc_config=nmpc,
            hybrid_handoff_config=handoff,
        )

        self.assertEqual(config.nmpc_config.horizon_steps, 4)
        self.assertEqual(config.nmpc_config.solver_maxls, 12)
        self.assertEqual(config.nmpc_config.control_period_s, config.control_period_s)
        self.assertEqual(config.hybrid_handoff_config.consecutive_updates, 3)
        self.assertEqual(config.hybrid_handoff_config.lqr_control_period_s, 0.02)

    def test_mild_sensor_measurements_are_repeatable_and_noisy(self) -> None:
        config = simulation_profile_3d("mild").sensor_config
        state = np.zeros(13)
        state[6] = 1.0
        actuator = np.zeros(5)
        first = SensorSuite3D(config).measure(0.0, state, actuator, np.zeros(3))
        second = SensorSuite3D(config).measure(0.0, state, actuator, np.zeros(3))

        np.testing.assert_array_equal(first.physical_state, second.physical_state)
        self.assertFalse(np.array_equal(first.physical_state[:3], state[:3]))
        self.assertFalse(np.array_equal(first.physical_state[3:6], state[3:6]))
        self.assertFalse(np.array_equal(first.physical_state[10:13], state[10:13]))
        self.assertFalse(np.array_equal(first.actuator_state[3:5], actuator[3:5]))
        self.assertFalse(first.physical_state is state)


class Phase2Actuator3DTests(unittest.TestCase):
    def test_acceleration_and_velocity_limits_apply_per_gimbal_axis(self) -> None:
        config = ActuatorParameters3D(
            maximum_gimbal_angular_velocity_rad_s=(1.0, 2.0),
            maximum_gimbal_angular_acceleration_rad_s2=(3.0, 4.0),
        )
        from_rest = evaluate_actuator_dynamics_3d(
            [10.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 0.2, -0.2],
            config,
        )
        self.assertTrue(np.all(np.abs(from_rest.state_derivative[3:]) <= [3.0, 4.0]))
        self.assertGreater(np.linalg.norm(from_rest.state_derivative[3:]), 0.0)
        np.testing.assert_allclose(np.abs(from_rest.state_derivative[3:]), [3.0, 4.0])

        at_speed_limit = evaluate_actuator_dynamics_3d(
            [10.0, 0.0, 0.0, 1.0, -2.0],
            [10.0, 0.2, -0.2],
            config,
        )
        np.testing.assert_allclose(at_speed_limit.state_derivative[1:3], [1.0, -2.0])
        self.assertTrue(
            np.all(
                at_speed_limit.state_derivative[1:3]
                * at_speed_limit.state_derivative[3:]
                <= 1e-12
            )
        )
        self.assertTrue(
            np.all(np.abs(at_speed_limit.state_derivative[3:]) <= [3.0, 4.0])
        )

    def test_deadband_resolution_and_requested_delivered_split(self) -> None:
        config = ActuatorParameters3D(
            gimbal_deadband_rad=(0.1, 0.1),
            gimbal_position_resolution_rad=(0.1, 0.1),
        )
        evaluation = evaluate_actuator_dynamics_3d(
            [10.0, 0.0, 0.0], [12.0, 0.05, 0.16], config
        )

        np.testing.assert_allclose(evaluation.delivered_command, [12.0, 0.0, 0.2])
        np.testing.assert_allclose(evaluation.actual_control, [10.0, 0.0, 0.0])
        self.assertEqual(evaluation.actual_control.shape, (3,))
        self.assertEqual(evaluation.state_derivative.shape, (5,))

        boundary = evaluate_actuator_dynamics_3d(
            [10.0, 0.0, 0.0], [12.0, 0.1, 0.0], config
        )
        self.assertAlmostEqual(boundary.delivered_command[1], 0.1)

        lower_stop = evaluate_actuator_dynamics_3d(
            [10.0, config.minimum_gimbal_angle_rad[0], 0.0, -0.2, 0.0],
            [10.0, config.minimum_gimbal_angle_rad[0], 0.0],
            config,
        )
        self.assertEqual(lower_stop.state_derivative[1], 0.0)

    def test_legacy_and_full_sensor_configs_load(self) -> None:
        self.assertTrue(SensorConfig3D().is_ideal)
        self.assertTrue(SimulationConfig3D().profile_name == "ideal")
        with self.assertRaisesRegex(ValueError, "positive"):
            ActuatorParameters3D(maximum_gimbal_angular_velocity_rad_s=(0.0, 1.0))

    def test_lqr_commands_flow_through_acceleration_limited_actuators(self) -> None:
        vehicle = VehicleParameters3D()
        actuators = ActuatorParameters3D(
            maximum_gimbal_angular_velocity_rad_s=(0.5, 0.5),
            maximum_gimbal_angular_acceleration_rad_s2=(1.0, 1.0),
            gimbal_deadband_rad=(0.02, 0.02),
            gimbal_position_resolution_rad=(0.05, 0.05),
        )
        equilibrium = np.zeros(13)
        equilibrium[2] = 1.0
        equilibrium[6] = 1.0
        hover_command = np.array([vehicle.mass_kg * 9.81, 0.0, 0.0])
        weights = np.diag(
            [10, 10, 20, 8, 8, 12, 30, 30, 0, 5, 5, 0, 0.3, 1, 1, 1, 1]
        )
        controller = design_lqr_3d(
            vehicle,
            equilibrium,
            hover_command,
            hover_command,
            weights,
            np.diag([2.0, 0.5, 0.5]),
            actuators,
        )
        initial = equilibrium.copy()
        initial[:2] = [0.08, -0.06]
        initial[6:10] = quaternion_from_euler(0.02, -0.015, 0.0)
        result = run_simulation_3d(
            vehicle,
            actuators,
            initial,
            ReferenceState3D(position_world_m=(0.0, 0.0, 1.0)),
            controller,
            duration_s=0.2,
            control_period_s=0.01,
            initial_actuator_state=(9.81, 0.0, 0.0, 0.0, 0.0),
        )

        rates = result.actual_gimbal_rate_rad_s
        self.assertIsNotNone(rates)
        assert rates is not None
        self.assertLessEqual(np.max(np.abs(rates)), 0.5 + 1e-10)
        observed_acceleration = np.diff(rates, axis=0) / np.diff(result.time_s)[:, None]
        self.assertLessEqual(np.max(np.abs(observed_acceleration)), 1.0 + 1e-6)
        self.assertFalse(
            np.array_equal(result.control_command, result.delivered_command)
        )
        self.assertTrue(np.all(np.isfinite(result.state)))


if __name__ == "__main__":
    unittest.main()
