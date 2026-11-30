"""Stage 3 tests for the 3D actuator-aware local LQR."""

import unittest

import numpy as np

from tvc_drone.physics.actuators import ActuatorParameters3D, evaluate_actuator_dynamics_3d
from tvc_drone.physics.attitude import normalize_quaternion, quaternion_from_euler, quaternion_to_euler
from tvc_drone.controllers.lqr_3d import design_lqr_3d
from tvc_drone.physics.physics_3d import VehicleParameters3D, evaluate_dynamics_3d
from tvc_drone.sim.references_3d import ReferenceState3D


def _hover_state(position=(0.0, 0.0, 0.0)) -> np.ndarray:
    state = np.zeros(13, dtype=float)
    state[:3] = position
    state[6] = 1.0
    return state


def _weights() -> tuple[np.ndarray, np.ndarray]:
    state_weights = np.diag(
        [
            10.0, 10.0, 20.0,
            8.0, 8.0, 12.0,
            30.0, 30.0, 0.0,
            5.0, 5.0, 0.0,
            0.3, 1.0, 1.0,
        ]
    )
    input_weights = np.diag([2.0, 0.5, 0.5])
    return state_weights, input_weights


def _design_controller():
    vehicle = VehicleParameters3D()
    actuator_parameters = ActuatorParameters3D()
    hover = _hover_state()
    equilibrium_input = np.array([vehicle.mass_kg * 9.81, 0.0, 0.0])
    Q, R = _weights()
    controller = design_lqr_3d(
        vehicle,
        hover,
        equilibrium_input,
        equilibrium_input,
        Q,
        R,
        actuator_parameters,
    )
    return vehicle, actuator_parameters, hover, equilibrium_input, controller


class Actuators3DTests(unittest.TestCase):
    def test_thrust_and_two_gimbal_actuators_respect_lag_and_limits(self) -> None:
        config = ActuatorParameters3D(
            maximum_thrust_n=15.0,
            maximum_gimbal_angular_velocity_rad_s=(1.0, 2.0),
        )
        evaluation = evaluate_actuator_dynamics_3d(
            [10.0, 0.0, 0.0], [20.0, 0.5, -0.5], config
        )

        np.testing.assert_array_equal(evaluation.actual_control, [10.0, 0.0, 0.0])
        np.testing.assert_allclose(
            evaluation.state_derivative,
            [50.0, 0.0, 0.0, np.deg2rad(720.0), -np.deg2rad(720.0)],
        )

    def test_actuator_parameters_validate_per_axis_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly ordered per axis"):
            ActuatorParameters3D(
                minimum_gimbal_angle_rad=(0.2, -0.2),
                maximum_gimbal_angle_rad=(0.1, 0.2),
            )


class LQR3DTests(unittest.TestCase):
    def test_hover_linearization_includes_actuator_dynamics_and_yaw_rank_loss(self) -> None:
        _, _, _, _, controller = _design_controller()
        linearization = controller.linearization

        self.assertTrue(linearization.is_equilibrium)
        self.assertEqual(linearization.A.shape, (17, 17))
        self.assertEqual(linearization.B.shape, (17, 3))
        self.assertEqual(controller.analysis.controllability.rank, 15)
        self.assertEqual(controller.analysis.controllability.state_dimension, 17)
        self.assertEqual(controller.uncontrollable_eigenvalues.size, 2)
        np.testing.assert_allclose(
            controller.uncontrollable_eigenvalues, [0.0, 0.0], atol=5e-8
        )

    def test_lqr_stabilizes_controllable_modes_and_keeps_hover_offset(self) -> None:
        _, _, hover, equilibrium_input, controller = _design_controller()

        self.assertEqual(controller.gain.shape, (3, 17))
        self.assertTrue(
            np.all(np.real(controller.controllable_closed_loop_eigenvalues) < 0.0)
        )
        np.testing.assert_allclose(
            controller.command(hover, equilibrium_input), equilibrium_input
        )

    def test_lqr_requires_weights_to_exclude_uncontrollable_yaw(self) -> None:
        vehicle = VehicleParameters3D()
        hover = _hover_state()
        equilibrium_input = np.array([vehicle.mass_kg * 9.81, 0.0, 0.0])
        Q, R = _weights()
        Q[8, 8] = 1.0

        with self.assertRaisesRegex(ValueError, "Q penalizes uncontrollable"):
            design_lqr_3d(
                vehicle,
                hover,
                equilibrium_input,
                equilibrium_input,
                Q,
                R,
            )

    def test_lqr_rejects_non_equilibrium_thrust(self) -> None:
        vehicle = VehicleParameters3D()
        hover = _hover_state()
        Q, R = _weights()
        with self.assertRaisesRegex(ValueError, "not an equilibrium"):
            design_lqr_3d(
                vehicle,
                hover,
                [8.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                Q,
                R,
            )

    def test_controller_applies_position_reference_and_actuator_limits(self) -> None:
        _, actuator_parameters, hover, equilibrium_input, controller = (
            _design_controller()
        )
        reference = np.array([0.1, -0.2, 0.3])
        state_at_reference = hover.copy()
        state_at_reference[:3] = reference
        np.testing.assert_allclose(
            controller.command(
                state_at_reference,
                equilibrium_input,
                reference_position_world_m=reference,
            ),
            equilibrium_input,
        )
        displaced = hover.copy()
        displaced[2] = 100.0
        command = controller.command(displaced, [20.0, 0.3, -0.3])

        self.assertGreaterEqual(command[0], actuator_parameters.minimum_thrust_n)
        self.assertLessEqual(command[0], actuator_parameters.maximum_thrust_n)
        self.assertTrue(
            np.all(command[1:] >= actuator_parameters.minimum_gimbal_angle_rad)
        )
        self.assertTrue(
            np.all(command[1:] <= actuator_parameters.maximum_gimbal_angle_rad)
        )

    def test_controller_accepts_full_13_state_reference(self) -> None:
        _, _, _, equilibrium_input, controller = _design_controller()
        reference = ReferenceState3D(
            position_world_m=(0.2, -0.1, 0.8),
            velocity_world_m_s=(0.1, -0.05, 0.02),
            attitude_quaternion_wxyz=tuple(
                quaternion_from_euler(0.03, -0.04, 0.02)
            ),
            angular_velocity_body_rad_s=(0.01, -0.02, 0.005),
        )

        command = controller.command(
            reference.as_array(),
            equilibrium_input,
            reference_state=reference,
        )

        np.testing.assert_allclose(command, equilibrium_input)

    def test_small_nonlinear_perturbations_decay_except_uncontrolled_yaw(self) -> None:
        vehicle, actuator_parameters, hover, equilibrium_input, controller = (
            _design_controller()
        )
        physical_state = hover.copy()
        physical_state[:3] = [0.10, -0.08, 0.12]
        physical_state[3:6] = [0.03, -0.02, 0.02]
        physical_state[6:10] = quaternion_from_euler(0.035, -0.03, 0.02)
        physical_state[10:13] = [0.025, -0.02, 0.0]
        actuator_state = equilibrium_input.copy()

        initial_position_error = np.linalg.norm(physical_state[:3])
        initial_tilt_error = np.linalg.norm(
            quaternion_to_euler(physical_state[6:10])[:2]
        )
        dt = 0.005

        def derivative(value: np.ndarray) -> np.ndarray:
            state = value[:13]
            actuators = value[13:18]
            command = controller.command(state, actuators)
            actuator = evaluate_actuator_dynamics_3d(
                actuators, command, actuator_parameters
            )
            physical = evaluate_dynamics_3d(
                state,
                actuator.actual_control,
                vehicle,
                gravity_m_s2=controller.gravity_m_s2,
            )
            return np.concatenate(
                (physical.state_derivative, actuator.state_derivative)
            )

        combined = np.concatenate((physical_state, actuator_state, np.zeros(2)))
        for _ in range(1000):
            k1 = derivative(combined)
            k2 = derivative(combined + 0.5 * dt * k1)
            k3 = derivative(combined + 0.5 * dt * k2)
            k4 = derivative(combined + dt * k3)
            combined += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            combined[6:10] = normalize_quaternion(combined[6:10])

        final_state = combined[:13]
        self.assertLess(np.linalg.norm(final_state[:3]), 0.2 * initial_position_error)
        final_euler = quaternion_to_euler(final_state[6:10])
        final_tilt = np.linalg.norm(final_euler[:2])
        self.assertLess(final_tilt, 0.2 * initial_tilt_error)
        self.assertAlmostEqual(final_euler[2], 0.02, delta=0.005)
        self.assertAlmostEqual(final_state[12], 0.0, delta=0.005)


if __name__ == "__main__":
    unittest.main()
