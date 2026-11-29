"""Tests for visualization sampling and coordinate-aware playback."""

import unittest

import numpy as np
from matplotlib import pyplot as plt

from analysis import plot_control_inputs, plot_results, plot_trajectory
from lqr import design_lqr
from parameters import SimulationConfig, VehicleParameters
from playback import PLAYBACK_FPS, animate_simulation, frame_times
from simulation import SimulationResult


class PlaybackTests(unittest.TestCase):
    def test_frame_times_are_sampled_at_thirty_fps_and_reach_endpoint(self) -> None:
        times = frame_times(0.25)

        np.testing.assert_allclose(times[:4], [0.0, 1 / 30, 2 / 30, 3 / 30])
        self.assertAlmostEqual(times[-1], 0.25)
        self.assertEqual(PLAYBACK_FPS, 30)

    def test_animation_shows_live_position_and_angle_readout(self) -> None:
        result = SimulationResult(
            time_s=np.array([0.0, 0.2]),
            state=np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [2.0, 1.0, 1.0, 0.5, np.pi / 2, 0.2],
                ]
            ),
        )
        vehicle = VehicleParameters(
            center_of_mass_body_m=(0.0, 1.0),
            propulsion_point_body_m=(0.0, -0.2),
            body_dimensions_body_m=(0.4, 2.4),
        )
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.2,
            gimbal_angle_rad=np.pi / 6,
        )

        figure, animation = animate_simulation(
            result, vehicle, config, show=False
        )
        self.assertTrue(animation._blit)
        figure.canvas.draw()
        artists = animation._func(3)

        readout = artists[-1]
        self.assertIn("x:  1.000 m   z:  0.500 m", readout.get_text())
        self.assertIn("Body angle:  45.00 deg", readout.get_text())
        self.assertIn("World thrust:", readout.get_text())
        np.testing.assert_allclose(artists[1].get_xdata(), [1.0])
        np.testing.assert_allclose(artists[1].get_ydata(), [0.5])
        ground_line = next(
            line for line in figure.axes[0].lines
            if line.get_label() == "Ground plane"
        )
        np.testing.assert_allclose(ground_line.get_ydata(), [0.0, 0.0])
        self.assertLessEqual(figure.axes[0].get_ylim()[0], 0.0)
        self.assertGreaterEqual(figure.axes[0].get_ylim()[1], 0.0)
        np.testing.assert_allclose(
            artists[2].get_xdata(),
            [1.0 + 1.2 / np.sqrt(2.0)],
        )
        np.testing.assert_allclose(
            artists[2].get_ydata(),
            [0.5 - 1.2 / np.sqrt(2.0)],
        )
        np.testing.assert_allclose(
            artists[3].get_offsets(),
            [[1.0 + 1.2 / np.sqrt(2.0), 0.5 - 1.2 / np.sqrt(2.0)]],
        )
        x_limits = figure.axes[0].get_xlim()
        z_limits = figure.axes[0].get_ylim()
        self.assertAlmostEqual(sum(x_limits) / 2.0, 1.0)
        self.assertAlmostEqual(sum(z_limits) / 2.0, 0.5)
        self.assertLessEqual(x_limits[0], np.min(result.state[:, 0]))
        self.assertGreaterEqual(x_limits[1], np.max(result.state[:, 0]))
        self.assertLessEqual(z_limits[0], np.min(result.state[:, 1]))
        self.assertGreaterEqual(z_limits[1], np.max(result.state[:, 1]))
        self.assertIn("30° gimbal", figure.axes[0].get_title())
        plt.close(figure)

    def test_hybrid_replay_shows_active_controller_and_target_altitude(self) -> None:
        result = SimulationResult(
            time_s=np.array([0.0, 0.5, 1.0]),
            state=np.array(
                [
                    [0.0, 0.25, 0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.75, 0.0, 0.2, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            reference_state=np.tile([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], (3, 1)),
            controller_mode=np.array(["NMPC", "NMPC", "LQR"]),
        )

        figure, animation = animate_simulation(
            result, VehicleParameters(), SimulationConfig(duration_s=1.0), show=False
        )
        artists = animation._func(30)

        self.assertIn("Controller: LQR hover", artists[-1].get_text())
        self.assertIn("Target altitude: 1.000 m", artists[-1].get_text())
        plt.close(figure)

    def test_hybrid_graphs_distinguish_controller_periods(self) -> None:
        controls = np.array([[10.0, 0.0], [10.0, 0.0], [9.81, 0.0]])
        result = SimulationResult(
            time_s=np.array([0.0, 0.5, 1.0]),
            state=np.array(
                [
                    [0.0, 0.25, 0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.75, 0.0, 0.2, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            reference_state=np.tile([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], (3, 1)),
            control_input=controls,
            controller_mode=np.array(["NMPC", "NMPC", "LQR"]),
        )
        config = SimulationConfig(duration_s=1.0)

        response = plot_results(result, config, show=False)
        controls_figure = plot_control_inputs(result, show=False)
        trajectory = plot_trajectory(result, config, show=False)

        self.assertEqual(len(response.axes[0].patches), 2)
        self.assertEqual(len(controls_figure.axes[0].patches), 2)
        self.assertEqual(
            [line.get_label() for line in trajectory.axes[0].lines],
            ["NMPC", "LQR"],
        )
        plt.close(response)
        plt.close(controls_figure)
        plt.close(trajectory)

    def test_mass_and_propulsion_points_must_fit_inside_body(self) -> None:
        with self.assertRaisesRegex(ValueError, "center_of_mass_body_m"):
            VehicleParameters(center_of_mass_body_m=(0.0, 0.3))
        with self.assertRaisesRegex(ValueError, "propulsion_point_body_m"):
            VehicleParameters(propulsion_point_body_m=(0.0, -0.3))

    def test_analysis_titles_reflect_configured_gimbal_angle(self) -> None:
        result = SimulationResult(
            time_s=np.array([0.0, 0.1]),
            state=np.zeros((2, 6)),
        )
        config = SimulationConfig(gimbal_angle_rad=np.deg2rad(12.5))

        response_figure = plot_results(result, config, show=False)
        trajectory_figure = plot_trajectory(result, config, show=False)

        self.assertIn("12.5° gimbal response", response_figure._suptitle.get_text())
        self.assertIn("12.5° gimbal response", trajectory_figure.axes[0].get_title())
        plt.close(response_figure)
        plt.close(trajectory_figure)

    def test_lqr_playback_displays_controller_and_commanded_inputs(self) -> None:
        vehicle = VehicleParameters()
        equilibrium_state = np.zeros(6)
        equilibrium_input = np.array([vehicle.mass_kg * 9.81, 0.0])
        controller = design_lqr(
            vehicle,
            equilibrium_state,
            equilibrium_input,
            np.eye(6),
            np.eye(2),
        )
        controls = np.array([[9.0, -0.1], [11.0, 0.2]])
        result = SimulationResult(
            time_s=np.array([0.0, 0.2]),
            state=np.zeros((2, 6)),
            control_input=controls,
            thrust_magnitude_n=controls[:, 0],
            gimbal_command_rad=controls[:, 1],
        )
        config = SimulationConfig(
            duration_s=0.2,
            output_step_s=0.2,
            controller=controller,
        )

        figure, animation = animate_simulation(
            result, vehicle, config, show=False
        )
        figure.canvas.draw()
        readout = figure.axes[0].texts[0]

        self.assertIn("LQR response", figure.axes[0].get_title())
        self.assertIn("Controller: LQR", readout.get_text())
        self.assertIn("Thrust: 9.00 N", readout.get_text())
        self.assertIn("Gimbal: -5.73 deg", readout.get_text())
        self.assertIsNotNone(animation)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
