"""Tests for 3D trajectory evaluation metrics."""

import unittest

import numpy as np

from tvc_drone.physics.attitude import quaternion_from_euler
from tvc_drone.logging_viz.evaluation_3d import evaluate_simulation_3d
from tvc_drone.sim.simulation_3d import SimulationResult3D


def _result() -> SimulationResult3D:
    time_s = np.array([0.0, 1.0])
    state = np.zeros((2, 13), dtype=float)
    state[:, 6] = 1.0
    state[1, :6] = [1.0, 2.0, 2.0, 0.0, 1.0, 0.0]
    state[1, 6:10] = quaternion_from_euler(0.0, 0.0, 0.2)
    state[1, 10] = 1.0
    reference = np.zeros((2, 13), dtype=float)
    reference[:, 6] = 1.0
    return SimulationResult3D(
        time_s=time_s,
        state=state,
        reference_state=reference,
        actuator_state=np.zeros((2, 3)),
        control_input=np.zeros((2, 3)),
        control_command=np.zeros((2, 3)),
        controller_mode=np.array(["NMPC", "LQR"]),
        measured_state=state.copy(),
        measured_actuator_state=np.zeros((2, 5)),
        net_force_world_n=np.zeros((2, 3)),
        net_torque_body_nm=np.zeros((2, 3)),
    )


class Evaluation3DTests(unittest.TestCase):
    def test_metrics_cover_xyz_tracking_attitude_rates_and_handoff(self) -> None:
        metrics = evaluate_simulation_3d(_result())

        np.testing.assert_allclose(
            metrics.position_rmse_world_m,
            [np.sqrt(0.5), np.sqrt(2.0), np.sqrt(2.0)],
        )
        self.assertAlmostEqual(metrics.position_rmse_m, np.sqrt(4.5))
        np.testing.assert_allclose(
            metrics.velocity_rmse_world_m_s, [0.0, np.sqrt(0.5), 0.0]
        )
        self.assertAlmostEqual(metrics.velocity_rmse_m_s, np.sqrt(0.5))
        self.assertAlmostEqual(metrics.attitude_rmse_rad, np.sqrt(0.02))
        self.assertAlmostEqual(metrics.maximum_attitude_error_rad, 0.2)
        self.assertAlmostEqual(metrics.maximum_angular_speed_rad_s, 1.0)
        self.assertEqual(metrics.handoff_time_s, 1.0)
        self.assertEqual((metrics.nmpc_updates, metrics.lqr_updates), (1, 1))

    def test_handoff_time_is_absent_without_an_nmpc_to_lqr_transition(self) -> None:
        result = _result()
        result = SimulationResult3D(
            time_s=result.time_s,
            state=result.state,
            reference_state=result.reference_state,
            actuator_state=result.actuator_state,
            control_input=result.control_input,
            control_command=result.control_command,
            controller_mode=np.array(["LQR", "LQR"]),
            measured_state=result.measured_state,
            measured_actuator_state=result.measured_actuator_state,
            net_force_world_n=result.net_force_world_n,
            net_torque_body_nm=result.net_torque_body_nm,
        )
        self.assertIsNone(evaluate_simulation_3d(result).handoff_time_s)


if __name__ == "__main__":
    unittest.main()
