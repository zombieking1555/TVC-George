"""Tests for sampled 3D plant, actuator, sensor, and controller integration."""

import unittest

import numpy as np

from hybrid_controller_3d import HybridNMPCController3D
from evaluation_3d import evaluate_simulation_3d
from lqr_3d import LQRController3D, design_lqr_3d
from nmpc_3d import NonlinearMPCController3D
from parameters import ActuatorParameters3D, VehicleParameters3D
from references_3d import ReferenceState3D
from simulation_3d import run_simulation_3d


def _hover_state() -> np.ndarray:
    state = np.zeros(13, dtype=float)
    state[2] = 1.0
    state[6] = 1.0
    return state


def _controllers() -> tuple[
    VehicleParameters3D,
    ActuatorParameters3D,
    np.ndarray,
    np.ndarray,
    NonlinearMPCController3D,
    LQRController3D,
]:
    vehicle = VehicleParameters3D()
    actuators = ActuatorParameters3D()
    hover = _hover_state()
    equilibrium_input = np.array([vehicle.mass_kg * 9.81, 0.0, 0.0])
    q = np.diag(
        [
            10.0, 10.0, 20.0,
            8.0, 8.0, 12.0,
            30.0, 30.0, 0.0,
            5.0, 5.0, 0.0,
            0.3, 1.0, 1.0,
        ]
    )
    r = np.diag([2.0, 0.5, 0.5])
    lqr = design_lqr_3d(
        vehicle, hover, equilibrium_input, equilibrium_input, q, r, actuators
    )
    nmpc = NonlinearMPCController3D(
        vehicle,
        actuators,
        hover,
        equilibrium_input,
        equilibrium_input,
        horizon_steps=2,
        max_iterations=2,
    )
    return vehicle, actuators, hover, equilibrium_input, nmpc, lqr


class ControlledSimulation3DTests(unittest.TestCase):
    def test_hybrid_simulation_uses_sensor_measurements_and_transitions(self) -> None:
        vehicle, actuators, hover, equilibrium_input, nmpc, lqr = _controllers()
        controller = HybridNMPCController3D(
            nmpc, lqr, consecutive_updates=1, bumpless_updates=2
        )
        result = run_simulation_3d(
            vehicle,
            actuators,
            hover,
            ReferenceState3D(position_world_m=(0.0, 0.0, 1.0)),
            controller,
            duration_s=0.1,
            control_period_s=0.05,
        )

        self.assertEqual(result.state.shape, (3, 13))
        self.assertEqual(result.reference_state.shape, (3, 13))
        self.assertEqual(result.actuator_state.shape, (3, 3))
        self.assertEqual(result.control_command.shape, (3, 3))
        self.assertEqual(result.measured_state.shape, (3, 13))
        self.assertEqual(result.measured_actuator_state.shape, (3, 5))
        self.assertEqual(result.controller_mode.tolist(), ["NMPC", "LQR", "LQR"])
        diagnostic = controller.handoff_diagnostic
        assert diagnostic is not None
        self.assertEqual(diagnostic["state_source"], "sensor_measurement")
        np.testing.assert_allclose(result.state, result.measured_state)
        np.testing.assert_allclose(
            result.control_command[0], equilibrium_input, atol=1e-8
        )
        self.assertEqual(result.euler_angles_rad.shape, (3, 3))

    def test_hybrid_runs_lqr_at_its_faster_sample_period_after_handoff(self) -> None:
        vehicle, actuators, hover, equilibrium_input, nmpc, lqr = _controllers()
        controller = HybridNMPCController3D(
            nmpc,
            lqr,
            consecutive_updates=2,
            bumpless_updates=1,
            lqr_control_period_s=0.01,
        )
        initial_state = hover.copy()
        initial_state[:6] = [0.04, -0.03, 0.98, 0.03, -0.02, 0.04]

        result = run_simulation_3d(
            vehicle,
            actuators,
            initial_state,
            ReferenceState3D(position_world_m=(0.0, 0.0, 1.0)),
            controller,
            duration_s=1.5,
            control_period_s=0.05,
            initial_actuator_state=equilibrium_input,
        )

        self.assertEqual(result.time_s.size, 151)
        self.assertAlmostEqual(result.time_s[1], 0.01)
        self.assertEqual(len(controller.nmpc_update_times_s), 2)
        self.assertEqual(controller.lqr_update_count, 145)
        metrics = evaluate_simulation_3d(result)
        self.assertEqual(metrics.nmpc_updates, 2)
        self.assertEqual(metrics.lqr_updates, 145)
        self.assertLess(np.linalg.norm(result.state[-1, :3] - hover[:3]), 0.03)
        self.assertLess(np.max(np.abs(result.state[:, 10:12])), 0.3)

    def test_control_period_must_match_nmpc_sampling_period(self) -> None:
        vehicle, actuators, hover, equilibrium_input, nmpc, _ = _controllers()
        with self.assertRaisesRegex(ValueError, "match the controller"):
            run_simulation_3d(
                vehicle,
                actuators,
                hover,
                hover,
                nmpc,
                duration_s=0.1,
                control_period_s=0.04,
                initial_actuator_state=equilibrium_input,
            )

    def test_mismatched_vehicle_and_actuator_settings_are_rejected(self) -> None:
        _, actuators, hover, equilibrium_input, nmpc, _ = _controllers()
        other_vehicle = VehicleParameters3D(mass_kg=1.1)
        with self.assertRaisesRegex(ValueError, "vehicle parameters"):
            run_simulation_3d(
                other_vehicle,
                actuators,
                hover,
                hover,
                nmpc,
                duration_s=0.1,
                control_period_s=nmpc.control_period_s,
                initial_actuator_state=equilibrium_input,
            )


if __name__ == "__main__":
    unittest.main()
