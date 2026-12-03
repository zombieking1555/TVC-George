"""Stage 4 tests for 3D nonlinear model-predictive control."""

import unittest

import numpy as np

from tvc_drone.physics.attitude import normalize_quaternion, quaternion_from_euler
from tvc_drone.controllers.nmpc_3d import (
    NMPCConfig3D,
    NMPCWeights3D,
    NonlinearMPCController3D,
)
from tvc_drone.physics.actuators import (
    ActuatorParameters3D,
    constrain_actuator_state_3d,
    evaluate_actuator_dynamics_3d,
)
from tvc_drone.physics.physics_3d import VehicleParameters3D, evaluate_dynamics_3d
from tvc_drone.sim.references_3d import ReferenceState3D


def _hover_state() -> np.ndarray:
    state = np.zeros(13, dtype=float)
    state[2] = 1.0
    state[6] = 1.0
    return state


def _augmented(state: np.ndarray, actuator: np.ndarray) -> np.ndarray:
    return np.concatenate((state, np.pad(actuator, (0, 5 - actuator.size))))


class NMPC3DTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleParameters3D()
        self.actuators = ActuatorParameters3D()
        self.equilibrium_state = _hover_state()
        self.equilibrium_input = np.array(
            [self.vehicle.mass_kg * 9.81, 0.0, 0.0]
        )
        self.reference = ReferenceState3D(position_world_m=(0.0, 0.0, 1.0))

    def make_controller(
        self, horizon_steps: int = 4, max_iterations: int = 12
    ) -> NonlinearMPCController3D:
        return NonlinearMPCController3D(
            self.vehicle,
            self.actuators,
            self.equilibrium_state,
            self.equilibrium_input,
            self.equilibrium_input,
            control_period_s=0.05,
            horizon_steps=horizon_steps,
            max_iterations=max_iterations,
        )

    def test_hover_command_and_optimization_diagnostics(self) -> None:
        controller = self.make_controller()
        self.assertEqual(controller.control_knots, 2)

        output = controller.command(
            self.equilibrium_state,
            self.equilibrium_input,
            self.reference,
        )

        self.assertEqual(output.shape, (3,))
        np.testing.assert_allclose(output, self.equilibrium_input, atol=1e-5)
        self.assertEqual(controller.optimization_calls, 1)
        self.assertTrue(controller.last_optimization_success)
        self.assertGreater(controller.last_optimization_function_evaluations, 0)
        self.assertAlmostEqual(controller.last_optimization_objective, 0.0, delta=1e-8)

    def test_controller_uses_nmpc_config_settings(self) -> None:
        config = NMPCConfig3D(
            control_period_s=0.05,
            horizon_steps=3,
            control_hold_steps=1,
            max_iterations=4,
            solver_ftol=1e-4,
            solver_maxls=5,
            weights=NMPCWeights3D(position=(1.0, 2.0, 3.0)),
        )
        controller = NonlinearMPCController3D(
            self.vehicle,
            self.actuators,
            self.equilibrium_state,
            self.equilibrium_input,
            self.equilibrium_input,
            config=config,
        )

        self.assertEqual(controller.control_period_s, config.control_period_s)
        self.assertEqual(controller.horizon_steps, config.horizon_steps)
        self.assertEqual(controller.control_hold_steps, config.control_hold_steps)
        self.assertEqual(controller.max_iterations, config.max_iterations)
        self.assertEqual(controller.weights, config.weights)
        self.assertEqual(controller._solver_ftol, config.solver_ftol)
        self.assertEqual(controller._solver_maxls, config.solver_maxls)

    def test_move_blocking_phase_advances_with_the_receding_horizon(self) -> None:
        controller = self.make_controller()

        controller.command(
            self.equilibrium_state, self.equilibrium_input, self.reference
        )
        self.assertEqual(controller._control_phase, 1)
        self.assertEqual(controller.control_knots, 3)
        np.testing.assert_array_equal(
            controller._control_knot_by_step, [0, 1, 1, 2]
        )

        controller.command(
            self.equilibrium_state, self.equilibrium_input, self.reference
        )
        self.assertEqual(controller._control_phase, 0)
        self.assertEqual(controller.control_knots, 2)
        np.testing.assert_array_equal(
            controller._control_knot_by_step, [0, 0, 1, 1]
        )

    def test_rk4_prediction_matches_shared_three_axis_plant_and_actuators(self) -> None:
        controller = self.make_controller()
        physical_state = self.equilibrium_state.copy()
        physical_state[:3] = [0.2, -0.1, 1.1]
        physical_state[3:6] = [0.1, -0.05, 0.0]
        physical_state[6:10] = quaternion_from_euler(0.03, -0.02, 0.01)
        physical_state[10:13] = [0.02, -0.01, 0.005]
        actuator_state = np.array([10.0, 0.04, -0.03, 0.1, -0.1])
        augmented = _augmented(physical_state, actuator_state)
        command = np.array([11.0, -0.04, 0.05])
        step = controller.control_period_s

        def dynamics(value: np.ndarray) -> np.ndarray:
            actuator = evaluate_actuator_dynamics_3d(
                value[13:18], command, self.actuators
            )
            physical = evaluate_dynamics_3d(
                value[:13],
                actuator.actual_control,
                self.vehicle,
            )
            return np.concatenate(
                (physical.state_derivative, actuator.state_derivative)
            )

        first = dynamics(augmented)
        second = dynamics(augmented + 0.5 * step * first)
        third = dynamics(augmented + 0.5 * step * second)
        fourth = dynamics(augmented + step * third)
        expected = augmented + step * (
            first + 2.0 * second + 2.0 * third + fourth
        ) / 6.0
        expected[6:10] = normalize_quaternion(expected[6:10])

        np.testing.assert_allclose(
            controller._rk4_step(augmented, command),
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_quaternion_cost_is_invariant_to_double_cover(self) -> None:
        controller = self.make_controller()
        reference = self.reference.as_array()
        antipodal_reference = reference.copy()
        antipodal_reference[6:10] *= -1.0
        initial = np.concatenate(
            (self.equilibrium_state, np.pad(self.equilibrium_input, (0, 2)))
        )
        sequence = np.tile(self.equilibrium_input, (4, 1))

        reference_sequence = controller._prepare_reference(reference)
        antipodal_sequence = controller._prepare_reference(antipodal_reference)
        self.assertAlmostEqual(
            controller._cost(sequence, initial, reference_sequence),
            controller._cost(sequence, initial, antipodal_sequence),
            delta=1e-12,
        )

    def test_vectorized_candidate_cost_matches_scalar_cost(self) -> None:
        controller = self.make_controller()
        state = self.equilibrium_state.copy()
        state[:6] = [0.1, -0.05, 1.08, 0.02, -0.01, 0.03]
        state[6:10] = quaternion_from_euler(0.03, -0.02, 0.01)
        state[10:13] = [0.02, -0.01, 0.005]
        augmented = _augmented(state, self.equilibrium_input)
        references = controller._prepare_reference(self.reference)
        sequences = np.tile(
            self.equilibrium_input, (3, controller.horizon_steps, 1)
        )
        sequences[1, :, 1] = np.linspace(-0.02, 0.03, controller.horizon_steps)
        sequences[1, :, 2] = np.linspace(0.01, -0.02, controller.horizon_steps)
        sequences[2, :, 0] += 0.15
        sequences[2, :, 1] = 0.04

        batched = controller._cost_batch(sequences, augmented, references)
        scalar = np.array(
            [
                controller._cost(sequence, augmented, references)
                for sequence in sequences
            ]
        )

        np.testing.assert_allclose(batched, scalar, rtol=1e-12, atol=1e-10)

    def test_batch_dynamics_matches_scalar_actuator_model_at_stops(self) -> None:
        controller = self.make_controller()
        physical = np.tile(self.equilibrium_state, (3, 1))
        physical[:, :3] = [[0.1, 0.0, 1.0], [0.0, -0.1, 1.1], [0.2, 0.1, 0.9]]
        actuator_states = np.array(
            [
                [9.5, 0.1, -0.1, 0.2, -0.2],
                [30.0, np.deg2rad(15.0), 0.0, 1.0, -0.3],
                [8.0, -np.deg2rad(15.0), 0.05, -1.0, 0.1],
            ]
        )
        commands = np.array(
            [
                [10.0, -0.05, 0.04],
                [25.0, 0.1, -0.1],
                [7.0, -0.1, 0.0],
            ]
        )
        augmented = np.column_stack((physical, actuator_states))

        batched = controller._dynamics_batch(augmented, commands)
        scalar = np.vstack(
            [
                controller._dynamics(
                    np.concatenate(
                        (
                            physical[index],
                            constrain_actuator_state_3d(
                                actuator_states[index], self.actuators
                            ),
                        )
                    ),
                    commands[index],
                )
                for index in range(len(commands))
            ]
        )

        np.testing.assert_allclose(batched, scalar, rtol=1e-12, atol=1e-12)

    def test_integral_trim_counters_position_error_and_is_bounded(self) -> None:
        config = NMPCConfig3D(
            horizon_steps=2,
            control_hold_steps=1,
            integral_position_gain=(0.5, 0.5, 0.5),
            integral_position_limit_m_s=(0.05, 0.05, 0.05),
        )
        controller = NonlinearMPCController3D(
            self.vehicle,
            self.actuators,
            self.equilibrium_state,
            self.equilibrium_input,
            self.equilibrium_input,
            config=config,
        )
        displaced = self.equilibrium_state.copy()
        displaced[0] = 0.2
        command = self.equilibrium_input.copy()

        for _ in range(100):
            command = controller.apply_integral_trim(
                self.equilibrium_input,
                displaced,
                self.reference,
                0.05,
            )

        self.assertAlmostEqual(controller._integral_position_error[0], 0.05)
        self.assertLess(command[1], 0.0)
        self.assertTrue(np.all(command >= controller.lower_input))
        self.assertTrue(np.all(command <= controller.upper_input))

    def test_optimizer_improves_displaced_state_and_respects_limits(self) -> None:
        controller = self.make_controller(horizon_steps=4, max_iterations=20)
        displaced = self.equilibrium_state.copy()
        displaced[0] = 0.12
        displaced[3] = -0.03
        displaced[6:10] = quaternion_from_euler(0.02, 0.0, 0.0)
        initial = _augmented(displaced, self.equilibrium_input)
        reference_sequence = controller._prepare_reference(self.reference)
        initial_cost = controller._cost(
            controller._expand_control_knots(controller._warm_start),
            initial,
            reference_sequence,
        )

        output = controller.command(
            displaced,
            self.equilibrium_input,
            self.reference,
        )

        self.assertTrue(np.all(np.isfinite(output)))
        self.assertTrue(np.all(output >= controller.lower_input))
        self.assertTrue(np.all(output <= controller.upper_input))
        self.assertTrue(controller.last_optimization_success)
        self.assertLessEqual(controller.last_optimization_objective, initial_cost)
        self.assertGreater(controller.last_optimization_iterations, 0)
        self.assertGreater(controller.last_optimization_function_evaluations, 0)

    def test_prediction_respects_thrust_and_gimbal_saturation(self) -> None:
        controller = self.make_controller()
        initial = np.concatenate(
            (self.equilibrium_state, np.pad(self.equilibrium_input, (0, 2)))
        )
        predicted = controller._rk4_step(initial, [100.0, 1.0, -1.0])

        self.assertLessEqual(predicted[13], self.actuators.maximum_thrust_n)
        self.assertTrue(
            np.all(
                predicted[14:16]
                <= np.asarray(self.actuators.maximum_gimbal_angle_rad) + 1e-12
            )
        )
        self.assertTrue(
            np.all(
                predicted[14:16]
                >= np.asarray(self.actuators.minimum_gimbal_angle_rad) - 1e-12
            )
        )
        self.assertAlmostEqual(np.linalg.norm(predicted[6:10]), 1.0, places=12)

    def test_operating_point_must_be_a_valid_hover_equilibrium(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be an equilibrium"):
            NonlinearMPCController3D(
                self.vehicle,
                self.actuators,
                self.equilibrium_state,
                [8.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
            )

    def test_weight_validation_rejects_negative_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            NMPCWeights3D(attitude=(1.0, -1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
