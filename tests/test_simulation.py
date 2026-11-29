"""Focused tests for the Version 0.1 planar physics model."""

import unittest
import warnings
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from parameters import SimulationConfig, VehicleParameters
from lqr import design_augmented_lqr
from physics import (
    ground_contact_geometry,
    state_derivative,
    thrust_force_body,
    thrust_torque_about_com_body,
)
from simulation import run_simulation


class _ConstantCommandController:
    equilibrium_state = np.zeros(6, dtype=float)
    equilibrium_input = np.zeros(2, dtype=float)

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        _ = state, reference_state
        return np.array([10.0, np.pi / 2.0], dtype=float)


class _StateCaptureController:
    equilibrium_state = np.zeros(6, dtype=float)
    equilibrium_input = np.array([9.81, 0.0], dtype=float)

    def __init__(self) -> None:
        self.received_states: list[NDArray[np.float64]] = []

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        _ = reference_state
        self.received_states.append(state.copy())
        return np.array([9.81, 0.0], dtype=float)


class PhysicsTests(unittest.TestCase):
    def test_vertical_thrust_cancels_gravity_at_hover_thrust(self) -> None:
        vehicle = VehicleParameters()
        config = SimulationConfig(thrust_magnitude_n=vehicle.mass_kg * 9.81)

        derivative = state_derivative(
            0.0, np.zeros(6), vehicle, config
        )

        np.testing.assert_allclose(derivative[2:4], [0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(derivative[5], 0.0)

    def test_gimbaled_thrust_generates_expected_moment(self) -> None:
        vehicle = VehicleParameters(
            center_of_mass_body_m=(0.1, 0.0),
            propulsion_point_body_m=(0.0, -0.2),
        )
        force = thrust_force_body(10.0, np.deg2rad(30.0))

        moment = thrust_torque_about_com_body(vehicle, force)

        self.assertAlmostEqual(moment, 1.0 - np.sqrt(3.0) / 2.0)

    def test_vertical_body_thrust_rotates_into_world_coordinates(self) -> None:
        vehicle = VehicleParameters()
        config = SimulationConfig(
            initial_angle_rad=np.pi / 2,
            thrust_magnitude_n=10.0,
            gravity_m_s2=0.0,
        )

        state = np.array([0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0])
        derivative = state_derivative(0.0, state, vehicle, config)

        np.testing.assert_allclose(derivative[2:4], [-10.0, 0.0], atol=1e-12)

    def test_zero_thrust_free_fall_matches_analytic_position(self) -> None:
        config = SimulationConfig(
            duration_s=2.0,
            output_step_s=0.1,
            initial_position_world_m=(1.0, 40.0),
            initial_velocity_world_m_s=(2.0, 3.0),
            thrust_magnitude_n=0.0,
        )
        result = run_simulation(VehicleParameters(), config)

        expected_position = np.array(
            [1.0 + 2.0 * 2.0, 40.0 + 3.0 * 2.0 - 0.5 * 9.81 * 2.0**2]
        )
        np.testing.assert_allclose(result.position_world_m[-1], expected_position)
        self.assertEqual(result.state.shape, (21, 6))
        self.assertAlmostEqual(result.time_s[-1], config.duration_s)
        assert result.net_force_world_n is not None
        self.assertAlmostEqual(result.net_force_world_n[-1, 1], -9.81)

    def test_initial_vehicle_rests_on_ground_with_normal_force(self) -> None:
        vehicle = VehicleParameters()
        config = SimulationConfig(
            duration_s=0.5,
            output_step_s=0.05,
            initial_position_world_m=(0.0, 0.0),
            thrust_magnitude_n=0.0,
        )

        result = run_simulation(vehicle, config)

        np.testing.assert_allclose(result.position_world_m[:, 1], 0.25, atol=1e-8)
        np.testing.assert_allclose(result.velocity_world_m_s[:, 1], 0.0, atol=1e-8)
        assert result.net_force_world_n is not None
        np.testing.assert_allclose(result.net_force_world_n[:, 1], 0.0, atol=1e-8)

    def test_insufficient_thrust_keeps_vehicle_grounded(self) -> None:
        vehicle = VehicleParameters()
        result = run_simulation(
            vehicle,
            SimulationConfig(
                duration_s=0.5,
                output_step_s=0.05,
                thrust_magnitude_n=8.0,
            ),
        )

        np.testing.assert_allclose(result.position_world_m[:, 1], 0.25, atol=1e-8)
        np.testing.assert_allclose(result.velocity_world_m_s[:, 1], 0.0, atol=1e-8)

    def test_sufficient_thrust_takes_off_from_ground(self) -> None:
        result = run_simulation(
            VehicleParameters(),
            SimulationConfig(
                duration_s=0.5,
                output_step_s=0.05,
                thrust_magnitude_n=12.0,
            ),
        )

        self.assertAlmostEqual(result.position_world_m[0, 1], 0.25)
        self.assertGreater(result.position_world_m[-1, 1], 0.25)
        self.assertGreater(result.velocity_world_m_s[-1, 1], 0.0)

    def test_descending_vehicle_lands_without_bouncing_or_penetrating(self) -> None:
        vehicle = VehicleParameters()
        result = run_simulation(
            vehicle,
            SimulationConfig(
                duration_s=1.0,
                output_step_s=0.02,
                initial_position_world_m=(0.0, 1.0),
                initial_velocity_world_m_s=(0.0, -2.0),
                thrust_magnitude_n=0.0,
            ),
        )

        self.assertGreaterEqual(np.min(result.position_world_m[:, 1]), 0.25 - 1e-8)
        self.assertAlmostEqual(result.position_world_m[-1, 1], 0.25, places=7)
        self.assertAlmostEqual(result.velocity_world_m_s[-1, 1], 0.0, places=7)

    def test_repeated_takeoff_and_landing_remains_stable(self) -> None:
        vehicle = VehicleParameters()
        position = (0.0, 0.0)
        velocity = (0.0, 0.0)
        angle = 0.0
        angular_velocity = 0.0

        for _ in range(2):
            takeoff = run_simulation(
                vehicle,
                SimulationConfig(
                    duration_s=0.4,
                    output_step_s=0.01,
                    initial_position_world_m=position,
                    initial_velocity_world_m_s=velocity,
                    initial_angle_rad=angle,
                    initial_angular_velocity_rad_s=angular_velocity,
                    thrust_magnitude_n=12.0,
                ),
            )
            self.assertGreater(takeoff.position_world_m[-1, 1], 0.25)
            position = tuple(takeoff.position_world_m[-1])
            velocity = tuple(takeoff.velocity_world_m_s[-1])
            angle = float(takeoff.angle_rad[-1])
            angular_velocity = float(takeoff.angular_velocity_rad_s[-1])

            landing = run_simulation(
                vehicle,
                SimulationConfig(
                    duration_s=1.0,
                    output_step_s=0.01,
                    initial_position_world_m=position,
                    initial_velocity_world_m_s=velocity,
                    initial_angle_rad=angle,
                    initial_angular_velocity_rad_s=angular_velocity,
                    thrust_magnitude_n=0.0,
                ),
            )
            self.assertGreaterEqual(
                np.min(landing.position_world_m[:, 1]), 0.25 - 1e-8
            )
            self.assertAlmostEqual(landing.position_world_m[-1, 1], 0.25, places=7)
            self.assertAlmostEqual(landing.velocity_world_m_s[-1, 1], 0.0, places=7)
            position = tuple(landing.position_world_m[-1])
            velocity = tuple(landing.velocity_world_m_s[-1])
            angle = float(landing.angle_rad[-1])
            angular_velocity = float(landing.angular_velocity_rad_s[-1])

    def test_ground_contact_uses_rotated_vehicle_geometry(self) -> None:
        vehicle = VehicleParameters()
        result = run_simulation(
            vehicle,
            SimulationConfig(
                duration_s=0.1,
                output_step_s=0.05,
                initial_angle_rad=np.pi / 4.0,
                thrust_magnitude_n=0.0,
            ),
        )

        clearances_m = [
            ground_contact_geometry(state, vehicle)[0]
            for state in result.state
        ]
        self.assertAlmostEqual(clearances_m[0], 0.0, places=12)
        self.assertGreaterEqual(min(clearances_m), -1e-8)

    def test_gimbaled_example_changes_horizontal_trajectory(self) -> None:
        vehicle = VehicleParameters()
        base = SimulationConfig(duration_s=1.0, output_step_s=0.02)
        straight = run_simulation(vehicle, base)
        tilted = run_simulation(
            vehicle, SimulationConfig(
                duration_s=1.0, output_step_s=0.02,
                gimbal_angle_rad=np.deg2rad(15.0),
            )
        )

        self.assertNotAlmostEqual(
            straight.position_world_m[-1, 0], tilted.position_world_m[-1, 0]
        )

    def test_fixed_input_simulation_records_constant_controls(self) -> None:
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.1,
            thrust_magnitude_n=8.0,
            gimbal_angle_rad=np.deg2rad(5.0),
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.control_input is not None
        self.assertEqual(result.control_input.shape, (3, 2))
        np.testing.assert_allclose(result.control_input[:, 0], 8.0)
        np.testing.assert_allclose(result.control_input[:, 1], np.deg2rad(5.0))
        assert result.actuator_state is not None
        self.assertEqual(result.actuator_state.shape, (3, 3))

    def test_controller_receives_measurements_not_ground_truth(self) -> None:
        controller = _StateCaptureController()
        config = SimulationConfig(
            duration_s=0.02,
            output_step_s=0.01,
            controller=controller,
            sensor_config=replace(
                SimulationConfig().sensor_config,
                position_noise_std_m=(0.5, 0.5),
                random_seed=7,
            ),
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.measured_state is not None
        np.testing.assert_array_equal(
            controller.received_states[0], result.measured_state[0]
        )
        self.assertFalse(
            np.array_equal(controller.received_states[0], result.state[0])
        )
        np.testing.assert_array_equal(result.state[0], [0.0, 0.25, 0.0, 0.0, 0.0, 0.0])

    def test_controller_can_use_ekf_state_estimates(self) -> None:
        controller = _StateCaptureController()
        config = SimulationConfig(
            duration_s=0.02,
            output_step_s=0.01,
            controller=controller,
            sensor_config=replace(
                SimulationConfig().sensor_config,
                position_noise_std_m=(0.2, 0.2),
                gyro_bias_rad_s=0.03,
                random_seed=11,
            ),
            estimator_config=replace(
                SimulationConfig().estimator_config,
                enabled=True,
            ),
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.estimated_state is not None
        self.assertEqual(result.estimated_state.shape, result.state.shape)
        self.assertTrue(np.all(np.isfinite(result.estimated_state)))
        np.testing.assert_array_equal(
            controller.received_states[1], result.estimated_state[1]
        )
        self.assertFalse(
            np.array_equal(controller.received_states[1], result.state[1])
        )

    def test_actuator_aware_controller_runs_through_public_simulation_api(self) -> None:
        vehicle = VehicleParameters()
        config = SimulationConfig(
            duration_s=0.05,
            output_step_s=0.01,
            thrust_magnitude_n=9.81,
            thrust_response_lag_s=0.2,
            gimbal_actuator_lag_s=0.5,
            maximum_gimbal_angular_velocity_rad_s=2.6,
            maximum_gimbal_angular_acceleration_rad_s2=12.5,
        )
        equilibrium_state = np.zeros(6)
        equilibrium_command = np.array([vehicle.mass_kg * 9.81, 0.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            controller = design_augmented_lqr(
                vehicle,
                equilibrium_state,
                [equilibrium_command[0], equilibrium_command[1], 0.0],
                equilibrium_command,
                np.eye(9),
                np.eye(2),
                config,
            )
        result = run_simulation(
            vehicle,
            SimulationConfig(
                duration_s=config.duration_s,
                output_step_s=config.output_step_s,
                thrust_magnitude_n=config.thrust_magnitude_n,
                thrust_response_lag_s=config.thrust_response_lag_s,
                gimbal_actuator_lag_s=config.gimbal_actuator_lag_s,
                maximum_gimbal_angular_velocity_rad_s=(
                    config.maximum_gimbal_angular_velocity_rad_s
                ),
                maximum_gimbal_angular_acceleration_rad_s2=(
                    config.maximum_gimbal_angular_acceleration_rad_s2
                ),
                controller=controller,
            ),
        )

        self.assertEqual(result.state.shape, (6, 6))
        assert result.actuator_state is not None
        self.assertEqual(result.actuator_state.shape, (6, 3))
        np.testing.assert_allclose(result.actuator_state[0], [9.81, 0.0, 0.0])

    def test_thrust_commands_are_clamped_to_actuator_limits(self) -> None:
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.1,
            thrust_magnitude_n=20.0,
            minimum_thrust_n=3.0,
            maximum_thrust_n=8.0,
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.control_input is not None
        np.testing.assert_allclose(result.control_input[:, 0], 8.0)

        minimum_config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.1,
            thrust_magnitude_n=1.0,
            minimum_thrust_n=3.0,
            maximum_thrust_n=8.0,
        )
        minimum_result = run_simulation(VehicleParameters(), minimum_config)

        assert minimum_result.control_input is not None
        np.testing.assert_allclose(minimum_result.control_input[:, 0], 3.0)

    def test_gimbal_actuator_obeys_maximum_angular_velocity(self) -> None:
        config = SimulationConfig(
            duration_s=1.0,
            output_step_s=0.1,
            gimbal_angle_rad=np.deg2rad(45.0),
            maximum_gimbal_angular_velocity_rad_s=np.deg2rad(10.0),
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.control_input is not None
        angle_changes = np.abs(np.diff(result.control_input[:, 1]))
        self.assertTrue(
            np.all(
                angle_changes
                <= config.maximum_gimbal_angular_velocity_rad_s
                * config.output_step_s
                + 1e-8
            )
        )
        self.assertAlmostEqual(result.control_input[-1, 1], np.deg2rad(10.0))

    def test_gimbal_position_resolution_deadband_and_hard_stops(self) -> None:
        resolved = run_simulation(
            VehicleParameters(),
            SimulationConfig(
                duration_s=0.1,
                output_step_s=0.1,
                gimbal_angle_rad=0.24,
                gimbal_position_resolution_rad=0.1,
                minimum_gimbal_angle_rad=-0.2,
                maximum_gimbal_angle_rad=0.2,
            ),
        )
        deadband = run_simulation(
            VehicleParameters(),
            SimulationConfig(
                duration_s=0.1,
                output_step_s=0.1,
                gimbal_angle_rad=0.04,
                gimbal_deadband_rad=0.05,
            ),
        )

        assert resolved.control_input is not None
        assert deadband.control_input is not None
        np.testing.assert_allclose(resolved.control_input[:, 1], 0.2)
        np.testing.assert_allclose(deadband.control_input[:, 1], 0.0)

    def test_dynamic_gimbal_respects_physical_angle_stops(self) -> None:
        result = run_simulation(
            VehicleParameters(),
            SimulationConfig(
                duration_s=0.5,
                output_step_s=0.05,
                gimbal_angle_rad=np.deg2rad(45.0),
                gimbal_actuator_lag_s=0.1,
                maximum_gimbal_angular_velocity_rad_s=1.0,
                minimum_gimbal_angle_rad=-0.2,
                maximum_gimbal_angle_rad=0.2,
            ),
        )

        assert result.control_input is not None
        self.assertLessEqual(np.max(result.control_input[:, 1]), 0.2 + 1e-10)
        self.assertGreaterEqual(np.min(result.control_input[:, 1]), -0.2 - 1e-10)
        self.assertLess(result.control_input[-1, 1], 0.2)

    def test_gimbal_actuator_obeys_maximum_angular_acceleration(self) -> None:
        config = SimulationConfig(
            duration_s=1.0,
            output_step_s=0.1,
            gimbal_angle_rad=np.deg2rad(45.0),
            maximum_gimbal_angular_velocity_rad_s=1.0,
            maximum_gimbal_angular_acceleration_rad_s2=0.5,
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.control_input is not None
        angle_changes = np.diff(result.control_input[:, 1])
        sampled_rates = angle_changes / config.output_step_s
        rate_changes = np.diff(sampled_rates)
        self.assertTrue(
            np.all(
                np.abs(rate_changes)
                <= config.maximum_gimbal_angular_acceleration_rad_s2
                * config.output_step_s
                + 1e-7
            )
        )
        self.assertLessEqual(np.max(np.abs(sampled_rates)), 1.0 + 1e-7)
        self.assertGreater(result.control_input[-1, 1], 0.0)

    def test_acceleration_limited_lqr_simulation_crosses_gimbal_rate_target(self) -> None:
        vehicle = VehicleParameters()
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.01,
            initial_velocity_world_m_s=(0.5, 0.0),
            initial_angle_rad=np.deg2rad(1.0),
            thrust_magnitude_n=10.0,
            maximum_thrust_n=20.0,
            maximum_gimbal_angular_velocity_rad_s=np.deg2rad(150.0),
            maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(720.0),
            gimbal_actuator_lag_s=0.05,
            thrust_response_lag_s=0.1,
        )
        equilibrium_state = np.zeros(6)
        equilibrium_input = np.array([vehicle.mass_kg * config.gravity_m_s2, 0.0])
        controller = design_augmented_lqr(
            vehicle,
            equilibrium_state,
            [equilibrium_input[0], equilibrium_input[1], 0.0],
            equilibrium_input,
            np.diag([5.0, 10.0, 5.0, 10.0, 100.0, 10.0, 2.0, 20.0, 1.0]),
            np.diag([2.0, 20.0]),
            actuator_config=config,
            input_limits=((0.0, 20.0), (-np.deg2rad(15.0), np.deg2rad(15.0))),
        )

        result = run_simulation(vehicle, replace(config, controller=controller))

        self.assertAlmostEqual(result.time_s[-1], config.duration_s)
        self.assertTrue(np.all(np.isfinite(result.state)))

    def test_gimbal_and_thrust_lags_delay_actuator_response(self) -> None:
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.1,
            thrust_magnitude_n=0.0,
            maximum_thrust_n=10.0,
            gimbal_actuator_lag_s=0.2,
            thrust_response_lag_s=0.2,
            controller=_ConstantCommandController(),
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.control_input is not None
        assert result.control_command is not None
        expected_fraction = 1.0 - np.exp(-1.0)
        self.assertAlmostEqual(
            result.control_input[-1, 0], 10.0 * expected_fraction, places=5
        )
        self.assertAlmostEqual(
            result.control_input[-1, 1],
            (np.pi / 2.0) * expected_fraction,
            places=5,
        )
        np.testing.assert_allclose(result.control_command[-1], [10.0, np.pi / 2.0])

    def test_actuator_configuration_rejects_invalid_limits_and_lags(self) -> None:
        with self.assertRaisesRegex(ValueError, "maximum_thrust_n"):
            SimulationConfig(minimum_thrust_n=5.0, maximum_thrust_n=4.0)
        with self.assertRaisesRegex(ValueError, "gimbal_actuator_lag_s"):
            SimulationConfig(gimbal_actuator_lag_s=-0.1)
        with self.assertRaisesRegex(
            ValueError, "maximum_gimbal_angular_acceleration_rad_s2"
        ):
            SimulationConfig(maximum_gimbal_angular_acceleration_rad_s2=-1.0)
        with self.assertRaisesRegex(ValueError, "gimbal_position_resolution_rad"):
            SimulationConfig(gimbal_position_resolution_rad=-0.01)
        with self.assertRaisesRegex(ValueError, "Gimbal angle limits"):
            SimulationConfig(
                minimum_gimbal_angle_rad=0.1,
                maximum_gimbal_angle_rad=-0.1,
            )


if __name__ == "__main__":
    unittest.main()
