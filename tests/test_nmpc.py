"""NMPC interface, actuator bounds, and required initial-state smoke tests."""

import unittest
import warnings
from dataclasses import replace

import numpy as np

from nmpc import NonlinearMPCController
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
