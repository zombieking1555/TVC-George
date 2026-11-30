"""Tests for 3D plots and replay geometry."""

import unittest

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from tvc_drone.physics.attitude import quaternion_from_euler, quaternion_to_rotation_matrix
from tvc_drone.logging_viz.analysis_3d import plot_results_3d, plot_trajectory_3d
from tvc_drone.logging_viz.playback_3d import animate_simulation_3d
from tvc_drone.physics.physics_3d import VehicleParameters3D, thrust_force_body_3d
from tvc_drone.sim.simulation_3d import SimulationResult3D


def _result() -> SimulationResult3D:
    time_s = np.array([0.0, 0.5, 1.0])
    state = np.zeros((3, 13), dtype=float)
    state[:, 6] = 1.0
    state[:, 2] = [0.5, 0.75, 1.0]
    state[1, 0] = 0.1
    state[2, :3] = [0.2, -0.1, 1.0]
    state[2, 6:10] = quaternion_from_euler(0.1, -0.1, 0.2)
    reference = np.zeros((3, 13), dtype=float)
    reference[:, 2] = 1.0
    reference[:, 6] = 1.0
    controls = np.tile([9.81, 0.0, 0.0], (3, 1))
    controls[2, 1:] = [0.03, -0.02]
    return SimulationResult3D(
        time_s=time_s,
        state=state,
        reference_state=reference,
        actuator_state=controls.copy(),
        control_input=controls,
        control_command=controls.copy(),
        controller_mode=np.array(["NMPC", "NMPC", "LQR"]),
        measured_state=state.copy(),
        measured_actuator_state=np.tile([9.81, 0.0, 0.0, 0.0, 0.0], (3, 1)),
        net_force_world_n=np.zeros((3, 3)),
        net_torque_body_nm=np.zeros((3, 3)),
    )


class Analysis3DTests(unittest.TestCase):
    def test_time_plots_cover_xyz_and_controller_mode_shading(self) -> None:
        result = _result()

        figure = plot_results_3d(result, show=False)

        self.assertEqual(len(figure.axes), 6)
        self.assertEqual(len(figure.axes[0].patches), 2)
        self.assertIn("x actual", [line.get_label() for line in figure.axes[0].lines])
        self.assertIn("yaw actual", [line.get_label() for line in figure.axes[2].lines])
        plt.close(figure)

    def test_world_trajectory_plot_contains_actual_and_reference_paths(self) -> None:
        figure = plot_trajectory_3d(_result(), show=False)

        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(
            [line.get_label() for line in figure.axes[0].lines],
            ["NMPC", "LQR", "Reference"],
        )
        self.assertEqual(figure.axes[0].get_xlabel(), "World x (m)")
        plt.close(figure)


class Playback3DTests(unittest.TestCase):
    def test_replay_updates_body_gimbal_thrust_and_state_readout(self) -> None:
        figure, animation = animate_simulation_3d(
            _result(), VehicleParameters3D(), show=False
        )
        figure.canvas.draw()
        artists = animation._func(30)

        self.assertIsInstance(artists[0], Poly3DCollection)
        self.assertGreater(len(artists[2].get_data_3d()[0]), 3)
        self.assertEqual(len(artists[3].get_data_3d()[0]), 2)
        actual_arrow = np.array(
            [
                artists[3].get_data_3d()[axis][1]
                - artists[3].get_data_3d()[axis][0]
                for axis in range(3)
            ]
        )
        final_state = _result().state[-1]
        final_control = _result().control_input[-1]
        thrust_world = quaternion_to_rotation_matrix(
            final_state[6:10]
        ) @ thrust_force_body_3d(final_control[0], final_control[1:3])
        self.assertLess(float(actual_arrow @ thrust_world), 0.0)
        np.testing.assert_allclose(
            [artists[6].get_data_3d()[axis][0] for axis in range(3)],
            final_state[:3],
        )
        self.assertGreaterEqual(len(figure.axes[0].collections), 2)
        self.assertIn("Controller: LQR", artists[-1].get_text())
        self.assertIn("Gimbal:", artists[-1].get_text())
        self.assertIn("Gimbal rate:", artists[-1].get_text())
        plt.close(figure)

    def test_replay_rejects_invalid_propeller_visual_geometry(self) -> None:
        with self.assertRaisesRegex(ValueError, "propeller_radius_m"):
            animate_simulation_3d(
                _result(),
                VehicleParameters3D(),
                show=False,
                propeller_radius_m=0.0,
            )


if __name__ == "__main__":
    unittest.main()
