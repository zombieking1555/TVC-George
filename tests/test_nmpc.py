"""NMPC interface, actuator bounds, and required initial-state smoke tests."""

import unittest
import warnings
from dataclasses import replace

import numpy as np

from nmpc import NonlinearMPCController
from augmented_dynamics import evaluate_augmented_dynamics
from parameters import SimulationConfig, VehicleParameters
from references import ReferenceState, constant_reference
from simulation import run_simulation


class NonlinearMPCTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = VehicleParameters(
            mass_kg=1.0,
            moment_of_inertia_kg_m2=0.025,
            center_of_mass_body_m=(0.0, 0.0),
            propulsion_point_body_m=(0.0, -0.20),
        )
        self.reference = constant_reference(ReferenceState())
        self.config = SimulationConfig(
            duration_s=0.20,
            output_step_s=0.01,
            thrust_magnitude_n=10.0,
            minimum_thrust_n=0.0,
            maximum_thrust_n=20.0,
            maximum_gimbal_angular_velocity_rad_s=np.deg2rad(150.0),
            maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(720.0),
            gimbal_actuator_lag_s=0.05,
            thrust_response_lag_s=0.1,
            reference_trajectory=self.reference,
        )

    def make_controller(self) -> NonlinearMPCController:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return NonlinearMPCController(
                self.vehicle,
                self.config,
                np.zeros(6),
                [9.81, 0.0, 0.0],
                [9.81, 0.0],
                input_limits=((0.0, 20.0), (-np.deg2rad(15), np.deg2rad(15))),
                control_period_s=0.05,
                horizon_steps=4,
                max_iterations=2,
            )

    def test_hover_command_respects_interface_and_equilibrium(self) -> None:
        controller = self.make_controller()
        output = controller.command(
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0, 0.0]),
            np.zeros(6),
        )
        self.assertEqual(output.shape, (2,))
        self.assertTrue(np.all(np.isfinite(output)))
        np.testing.assert_allclose(output, [9.81, 0.0], atol=1e-5)

    def test_fast_prediction_matches_shared_augmented_rk4_model(self) -> None:
        controller = self.make_controller()
        state = np.array([0.31, -0.17, 0.12, -0.08, -0.06, 0.19,
                          10.4, 0.07, -0.11])
        command = np.array([11.2, -0.09])
        h = controller.control_period_s
        model = lambda value: evaluate_augmented_dynamics(
            value, command, self.vehicle, self.config
        )
        k1 = model(state)
        k2 = model(state + 0.5 * h * k1)
        k3 = model(state + 0.5 * h * k2)
        k4 = model(state + h * k3)
        expected = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        np.testing.assert_allclose(controller._rk4_step(state, command), expected,
                                   rtol=1e-12, atol=1e-12)

    def test_fast_prediction_matches_shared_gimbal_braking_dynamics(self) -> None:
        controller = self.make_controller()
        state = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0, 2.0]
        )
        command = np.array([9.81, 0.1])
        step = controller.control_period_s
        model = lambda value: evaluate_augmented_dynamics(
            value, command, self.vehicle, self.config
        )
        first = model(state)
        second = model(state + 0.5 * step * first)
        third = model(state + 0.5 * step * second)
        fourth = model(state + step * third)
        expected = state + step * (first + 2 * second + 2 * third + fourth) / 6

        np.testing.assert_allclose(
            controller._rk4_step(state, command), expected, rtol=1e-12, atol=1e-12
        )

    def test_fast_prediction_matches_shared_dynamics_with_gimbal_hard_stops(self) -> None:
        config = replace(
            self.config,
            minimum_gimbal_angle_rad=-0.2,
            maximum_gimbal_angle_rad=0.2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            controller = NonlinearMPCController(
                self.vehicle,
                config,
                np.zeros(6),
                [9.81, 0.0, 0.0],
                [9.81, 0.0],
                input_limits=(
                    (0.0, 20.0),
                    (-np.deg2rad(15.0), np.deg2rad(15.0)),
                ),
                control_period_s=0.05,
                horizon_steps=4,
                max_iterations=2,
            )
        self.assertTrue(controller._fast_prediction)
        state = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.19, 2.0]
        )
        command = np.array([9.81, 0.4])
        fast_step = controller._rk4_step(state, command)
        fast_batch_cost = controller._cost_batch(
            np.tile(controller._warm_start[None, :, :], (2, 1, 1)),
            state,
            np.zeros(6),
        )

        controller._fast_prediction = False
        shared_step = controller._rk4_step(state, command)
        shared_batch_cost = np.array(
            [
                controller._cost(sequence, state, np.zeros(6))
                for sequence in np.tile(
                    controller._warm_start[None, :, :], (2, 1, 1)
                )
            ]
        )
        np.testing.assert_allclose(fast_step, shared_step, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            fast_batch_cost, shared_batch_cost, rtol=1e-12, atol=1e-10
        )

    def test_vectorized_cost_matches_scalar_cost(self) -> None:
        controller = self.make_controller()
        state = np.array([0.31, -0.17, 0.12, -0.08, -0.06, 0.19,
                          10.4, 0.07, -0.11])
        reference = np.zeros(6)
        sequences = np.tile(controller._warm_start[None, :, :], (3, 1, 1))
        sequences[1, :, 0] += np.linspace(-0.3, 0.4, controller.horizon_steps)
        sequences[1, :, 1] += np.linspace(0.01, -0.02, controller.horizon_steps)
        sequences[2, :, 0] -= 0.2
        sequences[2, :, 1] -= 0.015
        batched = controller._cost_batch(sequences, state, reference)
        scalar = np.array([
            controller._cost(sequence, state, reference) for sequence in sequences
        ])
        np.testing.assert_allclose(batched, scalar, rtol=1e-12, atol=1e-10)

    def test_all_required_initial_states_run_with_enforced_command_bounds(self) -> None:
        initial_states = (
            (0.0, 0.0, 0.0, 0.0, 15.0, 0.0),
            (1.0, -1.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0, 10.0, 15.0),
            (0.0, -1.0, 0.5, -1.0, 10.0, 15.0),
        )
        for initial in initial_states:
            with self.subTest(initial=initial):
                controller = self.make_controller()
                config = replace(
                    self.config,
                    initial_position_world_m=initial[:2],
                    initial_velocity_world_m_s=initial[2:4],
                    initial_angle_rad=np.deg2rad(initial[4]),
                    initial_angular_velocity_rad_s=np.deg2rad(initial[5]),
                    controller=controller,
                )
                result = run_simulation(self.vehicle, config)
                self.assertTrue(np.all(np.isfinite(result.state)))
                self.assertEqual(result.control_command.shape, (result.time_s.size, 2))
                self.assertTrue(np.all(result.control_command[:, 0] >= -1e-10))
                self.assertTrue(np.all(result.control_command[:, 0] <= 20.0 + 1e-10))
                self.assertTrue(
                    np.all(np.abs(result.control_command[:, 1]) <= np.deg2rad(15.0) + 1e-10)
                )
                self.assertTrue(np.all(np.isfinite(result.actuator_state)))
                self.assertTrue(
                    np.all(
                        np.abs(result.actuator_state[:, 2])
                        <= np.deg2rad(150.0) + 1e-10
                    )
                )
                np.testing.assert_allclose(
                    result.control_command[:6],
                    np.repeat(result.control_command[0:1], 6, axis=0),
                )
                np.testing.assert_allclose(result.time_s[-1], config.duration_s)


if __name__ == "__main__":
    unittest.main()
