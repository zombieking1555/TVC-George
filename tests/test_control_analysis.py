"""Deterministic tests for state-space analysis, references, and LQR."""

import unittest
import warnings

import numpy as np
from scipy.linalg import solve_continuous_are

from control_analysis import (
    analyze_operating_point,
    controllability_analysis,
    linearize_dynamics,
    linearize_system,
)
from actuators import actuator_state_names, build_augmented_state
from augmented_dynamics import (
    evaluate_augmented_dynamics,
    linearize_augmented_dynamics,
)
from lqr import design_augmented_lqr, design_lqr
from parameters import SimulationConfig, VehicleParameters
from physics import evaluate_dynamics
from references import (
    ReferenceState,
    constant_reference,
    evaluate_reference,
    linear_reference,
)
from simulation import run_simulation


class ReferenceTests(unittest.TestCase):
    def test_reference_state_uses_existing_six_state_order(self) -> None:
        reference = ReferenceState(1.0, 2.0, 3.0, 4.0, 0.5, 0.6)

        np.testing.assert_array_equal(
            reference.as_array(), [1.0, 2.0, 3.0, 4.0, 0.5, 0.6]
        )

    def test_stationary_and_linear_reference_trajectories(self) -> None:
        start = ReferenceState(z_m=1.0)
        end = ReferenceState(x_m=2.0, z_m=3.0, theta_rad=0.4)
        trajectory = linear_reference(start, end, duration_s=4.0)

        np.testing.assert_array_equal(
            evaluate_reference(constant_reference(start), 5.0, end),
            start.as_array(),
        )
        np.testing.assert_allclose(
            evaluate_reference(trajectory, 2.0, start),
            [1.0, 2.0, 0.0, 0.0, 0.2, 0.0],
        )

    def test_linear_reference_uses_shortest_attitude_path(self) -> None:
        start = ReferenceState(theta_rad=np.deg2rad(179.0))
        end = ReferenceState(theta_rad=np.deg2rad(-179.0))
        halfway = evaluate_reference(
            linear_reference(start, end, duration_s=1.0), 0.5, start
        )

        self.assertAlmostEqual(abs(halfway[4]), np.pi)


class LinearizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleParameters()
        self.state = np.zeros(6)
        self.control = np.array([self.vehicle.mass_kg * 9.81, 0.0])

    def test_hover_equilibrium_residual_and_state_space_dimensions(self) -> None:
        result = linearize_dynamics(
            self.vehicle, self.state, self.control, gravity_m_s2=9.81
        )

        self.assertTrue(result.is_equilibrium)
        self.assertEqual(result.equilibrium_residual_norm, 0.0)
        self.assertEqual(result.A.shape, (6, 6))
        self.assertEqual(result.B.shape, (6, 2))
        self.assertAlmostEqual(result.A[0, 2], 1.0)
        self.assertAlmostEqual(result.A[1, 3], 1.0)

    def test_non_equilibrium_operating_point_reports_residual(self) -> None:
        result = linearize_dynamics(
            self.vehicle, self.state, np.array([8.0, 0.0])
        )

        self.assertFalse(result.is_equilibrium)
        self.assertAlmostEqual(result.equilibrium_residual_norm, 1.81)

    def test_zero_thrust_linearization_uses_valid_forward_difference(self) -> None:
        result = linearize_dynamics(
            self.vehicle, self.state, np.array([0.0, 0.0])
        )

        self.assertTrue(np.all(np.isfinite(result.B)))
        self.assertAlmostEqual(result.B[2, 0], 0.0, places=8)
        self.assertAlmostEqual(result.B[3, 0], 1.0 / self.vehicle.mass_kg)

    def test_linearized_prediction_matches_small_nonlinear_perturbation(self) -> None:
        linearization = linearize_dynamics(
            self.vehicle, self.state, self.control
        )
        delta_state = np.array([1e-6, -2e-6, 3e-6, -1e-6, 2e-6, -1e-6])
        delta_control = np.array([2e-6, -1e-6])
        actual = evaluate_dynamics(
            self.state + delta_state,
            self.control + delta_control,
            self.vehicle,
        ).state_derivative
        prediction = (
            linearization.derivative
            + linearization.A @ delta_state
            + linearization.B @ delta_control
        )

        np.testing.assert_allclose(actual, prediction, rtol=2e-5, atol=2e-9)

    def test_controllability_matrix_and_rank(self) -> None:
        A = np.array([[0.0, 1.0], [0.0, 0.0]])
        B = np.array([[0.0], [1.0]])

        result = controllability_analysis(A, B)

        np.testing.assert_array_equal(result.matrix, [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(result.rank, 2)
        self.assertEqual(result.state_dimension, 2)
        self.assertTrue(result.fully_controllable)

    def test_rank_deficiency_is_reported(self) -> None:
        result = controllability_analysis(
            np.zeros((2, 2)), np.array([[1.0], [0.0]])
        )

        self.assertEqual(result.rank, 1)
        self.assertFalse(result.fully_controllable)
        self.assertIsNotNone(result.conditioning_warning)

    def test_generic_linearizer_supports_two_states_and_one_input(self) -> None:
        result = linearize_system(
            lambda state, control: np.array(
                [
                    state[0] + 2.0 * state[1] + 5.0 * control[0],
                    -3.0 * state[0] + 4.0 * state[1] + 6.0 * control[0],
                ]
            ),
            [0.2, -0.3],
            [0.4],
        )

        self.assertEqual(result.A.shape, (2, 2))
        self.assertEqual(result.B.shape, (2, 1))
        np.testing.assert_allclose(result.A, [[1.0, 2.0], [-3.0, 4.0]], atol=1e-9)
        np.testing.assert_allclose(result.B, [[5.0], [6.0]], atol=1e-9)

    def test_nominal_vehicle_hover_is_locally_controllable(self) -> None:
        report = analyze_operating_point(
            self.vehicle, self.state, self.control
        )

        self.assertEqual(report.controllability.rank, 6)
        self.assertTrue(report.controllability.fully_controllable)
        self.assertTrue(np.isfinite(report.controllability.condition_number))


class LQRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleParameters()
        self.equilibrium_state = np.zeros(6)
        self.equilibrium_input = np.array([9.81, 0.0])
        self.Q = np.diag([5.0, 10.0, 5.0, 10.0, 100.0, 10.0])
        self.R = np.diag([2.0, 20.0])

    def test_lqr_gain_satisfies_care_and_preserves_equilibrium_offset(self) -> None:
        controller = design_lqr(
            self.vehicle,
            self.equilibrium_state,
            self.equilibrium_input,
            self.Q,
            self.R,
        )
        linearization = controller.analysis.linearization
        riccati = solve_continuous_are(
            linearization.A, linearization.B, self.Q, self.R
        )
        care_residual = (
            linearization.A.T @ riccati
            + riccati @ linearization.A
            - riccati @ linearization.B
            @ np.linalg.solve(self.R, linearization.B.T @ riccati)
            + self.Q
        )

        self.assertEqual(controller.gain.shape, (2, 6))
        self.assertEqual(controller.command(self.equilibrium_state, self.equilibrium_state).shape, (2,))
        np.testing.assert_allclose(
            controller.command(self.equilibrium_state, self.equilibrium_state),
            self.equilibrium_input,
        )
        np.testing.assert_allclose(care_residual, np.zeros((6, 6)), atol=1e-8)

    def test_lqr_validates_operating_point_and_weight_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "not an equilibrium"):
            design_lqr(
                self.vehicle,
                self.equilibrium_state,
                [8.0, 0.0],
                self.Q,
                self.R,
            )
        with self.assertRaisesRegex(ValueError, "Q must be 6x6"):
            design_lqr(
                self.vehicle,
                self.equilibrium_state,
                self.equilibrium_input,
                np.eye(2),
                self.R,
            )

    def test_simulation_rejects_lqr_model_mismatch(self) -> None:
        controller = design_lqr(
            self.vehicle,
            self.equilibrium_state,
            self.equilibrium_input,
            self.Q,
            self.R,
        )
        config = SimulationConfig(controller=controller, gravity_m_s2=3.0)

        with self.assertRaisesRegex(ValueError, "gravity must match"):
            run_simulation(self.vehicle, config)

    def test_lqr_applies_configured_input_limits(self) -> None:
        controller = design_lqr(
            self.vehicle,
            self.equilibrium_state,
            self.equilibrium_input,
            self.Q,
            self.R,
            input_limits=((0.0, 20.0), (-0.2, 0.2)),
        )

        command = controller.command(
            np.array([0.0, -100.0, 0.0, 0.0, 0.0, 0.0]),
            self.equilibrium_state,
        )

        self.assertGreaterEqual(command[0], 0.0)
        self.assertLessEqual(command[0], 20.0)
        self.assertGreaterEqual(command[1], -0.2)
        self.assertLessEqual(command[1], 0.2)

    def test_lqr_wraps_body_angle_error(self) -> None:
        controller = design_lqr(
            self.vehicle,
            self.equilibrium_state,
            self.equilibrium_input,
            self.Q,
            self.R,
        )
        state = self.equilibrium_state.copy()
        state[4] = 2.0 * np.pi + 0.1
        wrapped_state = self.equilibrium_state.copy()
        wrapped_state[4] = 0.1
        np.testing.assert_allclose(
            controller.command(state, self.equilibrium_state),
            controller.command(wrapped_state, self.equilibrium_state),
        )

    def test_simulation_records_lqr_state_reference_controls_and_forces(self) -> None:
        controller = design_lqr(
            self.vehicle,
            self.equilibrium_state,
            self.equilibrium_input,
            self.Q,
            self.R,
            input_limits=((0.0, 20.0), (-0.5, 0.5)),
        )
        reference = ReferenceState(z_m=0.1)
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.01,
            initial_position_world_m=(0.0, 0.1),
            controller=controller,
            reference_trajectory=constant_reference(reference),
        )

        result = run_simulation(self.vehicle, config)

        assert result.reference_state is not None
        assert result.state_error is not None
        assert result.control_input is not None
        assert result.control_deviation is not None
        assert result.net_force_world_n is not None
        assert result.net_torque_nm is not None
        self.assertEqual(result.state.shape, (21, 6))
        self.assertEqual(result.reference_state.shape, (21, 6))
        self.assertEqual(result.state_error.shape, (21, 6))
        self.assertEqual(result.control_input.shape, (21, 2))
        self.assertEqual(result.control_deviation.shape, (21, 2))
        self.assertEqual(result.net_force_world_n.shape, (21, 2))
        self.assertEqual(result.net_torque_nm.shape, (21,))
        self.assertIsNotNone(result.diagnostics)
        np.testing.assert_allclose(result.control_input[0], self.equilibrium_input)
        np.testing.assert_allclose(result.control_deviation[0], [0.0, 0.0])


class ActuatorAwareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleParameters()
        self.config = SimulationConfig(
            thrust_response_lag_s=0.2,
            gimbal_actuator_lag_s=0.5,
        )
        self.physical_equilibrium = np.zeros(6)
        self.command = np.array([9.81, 0.0])
        self.actuator_equilibrium = np.array([9.81, 0.0, 0.0])
        self.augmented_equilibrium = build_augmented_state(
            self.physical_equilibrium,
            self.actuator_equilibrium,
            self.config,
        )

    def test_augmented_state_order_and_optional_gimbal_rate(self) -> None:
        self.assertEqual(
            actuator_state_names(self.config), ("thrust", "gimbal_angle")
        )
        np.testing.assert_array_equal(
            self.augmented_equilibrium,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0],
        )

        acceleration_limited = SimulationConfig(
            thrust_response_lag_s=0.2,
            gimbal_actuator_lag_s=0.5,
            maximum_gimbal_angular_velocity_rad_s=5.0,
            maximum_gimbal_angular_acceleration_rad_s2=10.0,
        )
        augmented = build_augmented_state(
            self.physical_equilibrium,
            self.actuator_equilibrium,
            acceleration_limited,
        )

        self.assertEqual(
            actuator_state_names(acceleration_limited),
            ("thrust", "gimbal_angle", "gimbal_rate"),
        )
        self.assertEqual(augmented.shape, (9,))
        self.assertEqual(augmented[-1], 0.0)

    def test_augmented_dynamics_share_first_order_actuator_equations(self) -> None:
        state = self.augmented_equilibrium.copy()
        state[6:] = [10.4, 0.1]
        derivative = evaluate_augmented_dynamics(
            state, [12.0, 0.2], self.vehicle, self.config
        )

        self.assertEqual(derivative.shape, (8,))
        self.assertAlmostEqual(derivative[6], 8.0)
        self.assertAlmostEqual(derivative[7], 0.2)
        self.assertAlmostEqual(
            derivative[3],
            (10.4 * np.cos(0.1) - self.vehicle.mass_kg * 9.81)
            / self.vehicle.mass_kg,
        )

    def test_augmented_linearization_has_expected_actuator_jacobians(self) -> None:
        result = linearize_augmented_dynamics(
            self.vehicle,
            self.augmented_equilibrium,
            self.command,
            self.config,
        )

        self.assertTrue(result.is_equilibrium)
        self.assertEqual(result.A.shape, (8, 8))
        self.assertEqual(result.B.shape, (8, 2))
        self.assertAlmostEqual(result.A[6, 6], -1.0 / 0.2, places=7)
        self.assertAlmostEqual(result.B[6, 0], 1.0 / 0.2, places=7)
        self.assertAlmostEqual(result.A[7, 7], -1.0 / 0.5, places=7)
        self.assertAlmostEqual(result.B[7, 1], 1.0 / 0.5, places=7)
        np.testing.assert_allclose(result.B[:6], np.zeros((6, 2)), atol=1e-10)

    def test_augmented_linearization_uses_valid_directions_at_thrust_floor(self) -> None:
        zero_gravity_config = SimulationConfig(
            gravity_m_s2=0.0,
            thrust_response_lag_s=0.2,
            gimbal_actuator_lag_s=0.5,
        )
        state = build_augmented_state(
            np.zeros(6), [0.0, 0.0, 0.0], zero_gravity_config
        )
        result = linearize_augmented_dynamics(
            self.vehicle, state, [0.0, 0.0], zero_gravity_config
        )

        self.assertTrue(result.is_equilibrium)
        self.assertAlmostEqual(result.A[6, 6], -5.0, places=7)
        self.assertAlmostEqual(result.B[6, 0], 5.0, places=7)

    def test_acceleration_limited_gimbal_derivative_includes_rate_state(self) -> None:
        config = SimulationConfig(
            thrust_response_lag_s=0.2,
            gimbal_actuator_lag_s=0.5,
            maximum_gimbal_angular_velocity_rad_s=5.0,
            maximum_gimbal_angular_acceleration_rad_s2=10.0,
        )
        state = build_augmented_state(
            np.zeros(6), [9.81, 0.05, 0.01], config
        )
        derivative = evaluate_augmented_dynamics(
            state, [9.81, 0.0], self.vehicle, config
        )

        self.assertAlmostEqual(derivative[7], 0.01)
        self.assertAlmostEqual(derivative[8], -0.22, places=7)

    def test_actuator_aware_lqr_preserves_offset_and_uses_actuator_dynamics(self) -> None:
        weights = np.diag([5.0, 10.0, 5.0, 10.0, 100.0, 10.0, 2.0, 20.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            controller = design_augmented_lqr(
                self.vehicle,
                self.physical_equilibrium,
                self.actuator_equilibrium,
                self.command,
                weights,
                np.diag([2.0, 20.0]),
                self.config,
            )
        self.assertEqual(controller.gain.shape, (2, 8))
        np.testing.assert_allclose(
            controller.command(
                self.augmented_equilibrium, self.physical_equilibrium
            ),
            self.command,
        )

        ideal = linearize_dynamics(
            self.vehicle, self.physical_equilibrium, self.command
        )
        actuator_aware = controller.analysis.linearization
        self.assertGreater(np.linalg.norm(ideal.B), 0.0)
        np.testing.assert_allclose(
            actuator_aware.B[:6], np.zeros((6, 2)), atol=1e-10
        )
        self.assertAlmostEqual(
            actuator_aware.A[3, 6], 1.0 / self.vehicle.mass_kg, places=7
        )

    def test_ideal_actuator_design_matches_six_state_design(self) -> None:
        ideal_config = SimulationConfig()
        weights = np.eye(6)
        augmented = design_augmented_lqr(
            self.vehicle,
            self.physical_equilibrium,
            self.actuator_equilibrium,
            self.command,
            weights,
            np.eye(2),
            ideal_config,
        )
        physical = design_lqr(
            self.vehicle,
            self.physical_equilibrium,
            self.command,
            weights,
            np.eye(2),
        )

        self.assertEqual(augmented.gain.shape, (2, 6))
        np.testing.assert_allclose(augmented.gain, physical.gain, atol=1e-9)

    def test_augmented_lqr_rejects_non_equilibrium_and_bad_weight_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "not an equilibrium"):
            design_augmented_lqr(
                self.vehicle,
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                self.actuator_equilibrium,
                self.command,
                np.eye(8),
                np.eye(2),
                self.config,
            )
        with self.assertRaisesRegex(ValueError, "Q must be 8x8"):
            design_augmented_lqr(
                self.vehicle,
                self.physical_equilibrium,
                self.actuator_equilibrium,
                self.command,
                np.eye(6),
                np.eye(2),
                self.config,
            )

    def test_augmented_lqr_rejects_rank_deficient_equilibrium(self) -> None:
        unactuated_rotation_vehicle = VehicleParameters(
            propulsion_point_body_m=(0.0, 0.0)
        )
        with self.assertRaisesRegex(ValueError, "uncontrollable"):
            design_augmented_lqr(
                unactuated_rotation_vehicle,
                self.physical_equilibrium,
                self.actuator_equilibrium,
                self.command,
                np.eye(8),
                np.eye(2),
                self.config,
            )
if __name__ == "__main__":
    unittest.main()
