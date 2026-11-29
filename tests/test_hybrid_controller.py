"""Tests for the hybrid NMPC-to-LQR handoff."""

import unittest
import warnings
from dataclasses import replace
from time import monotonic, sleep
from typing import cast
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backend_bases import CloseEvent
from control_analysis import OperatingPointAnalysis
from main import _create_graphs, _handoff_succeeded
from hybrid_controller import HybridNMPCController
from lqr import LQRController, design_augmented_lqr
from nmpc import NonlinearMPCController
from parameters import SimulationConfig, VehicleParameters
from playback import animate_simulation
from references import ReferenceState, constant_reference
from simulation import LiveSimulation, SimulationResult, run_simulation


class _FakeNMPC:
    def __init__(self) -> None:
        self.vehicle_parameters = VehicleParameters()
        self.gravity_m_s2 = 9.81
        self.equilibrium_state = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.equilibrium_input = np.array([9.81, 0.0])
        self.control_period_s = 0.05
        self.actuator_config: SimulationConfig | None = None
        self.analysis: OperatingPointAnalysis | None = None
        self.calls = 0

    def command(
        self, state: np.ndarray, reference_state: np.ndarray
    ) -> np.ndarray:
        _ = state, reference_state
        self.calls += 1
        return np.array([12.0, 0.1])


class _FakeLQR:
    def __init__(self, nmpc: _FakeNMPC) -> None:
        self.vehicle_parameters = nmpc.vehicle_parameters
        self.gravity_m_s2 = nmpc.gravity_m_s2
        self.equilibrium_state = nmpc.equilibrium_state.copy()
        self.equilibrium_input = nmpc.equilibrium_input.copy()
        self.analysis: OperatingPointAnalysis | None = None
        self.calls = 0

    def command(
        self, state: np.ndarray, reference_state: np.ndarray
    ) -> np.ndarray:
        _ = state, reference_state
        self.calls += 1
        return np.array([9.81, 0.0])


class HybridControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nmpc = _FakeNMPC()
        self.lqr = _FakeLQR(self.nmpc)
        self.controller = HybridNMPCController(
            cast(NonlinearMPCController, self.nmpc),
            cast(LQRController, self.lqr),
            consecutive_updates=3,
            bumpless_updates=2,
        )
        self.hover = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0, 0.0])
        self.reference = self.hover[:6].copy()

    def _live_fixture(self) -> tuple[
        VehicleParameters,
        SimulationConfig,
        HybridNMPCController,
        SimulationResult,
    ]:
        vehicle = self.nmpc.vehicle_parameters
        controller = HybridNMPCController(
            cast(NonlinearMPCController, self.nmpc),
            cast(LQRController, self.lqr),
            consecutive_updates=1,
            bumpless_updates=1,
            lqr_control_period_s=0.01,
        )
        controller.update(0.0, self.hover, self.reference)
        config = SimulationConfig(
            duration_s=4.0,
            output_step_s=0.01,
            reference_trajectory=constant_reference(
                ReferenceState(z_m=1.0)
            ),
        )
        result = SimulationResult(
            time_s=np.array([3.99, 4.0]),
            state=np.tile(self.hover[:6], (2, 1)),
            reference_state=np.tile(self.reference, (2, 1)),
            control_input=np.tile([9.81, 0.0], (2, 1)),
            control_command=np.tile([9.81, 0.0], (2, 1)),
            actuator_state=np.tile([9.81, 0.0, 0.0], (2, 1)),
            controller_mode=np.array(["LQR", "LQR"]),
        )
        return vehicle, config, controller, result

    def _check_handoff_once(
        self,
        state: np.ndarray,
        *,
        clearance_m: float = 1.0,
        actuator_state: np.ndarray | None = None,
    ) -> HybridNMPCController:
        controller = HybridNMPCController(
            cast(NonlinearMPCController, self.nmpc),
            cast(LQRController, self.lqr),
            consecutive_updates=1,
            bumpless_updates=1,
        )
        controller.update(
            0.0,
            self.hover,
            self.reference,
            handoff_state=state,
            handoff_actuator_state=(
                self.hover[6:9] if actuator_state is None else actuator_state
            ),
            handoff_ground_clearance_m=clearance_m,
            handoff_state_source="ground_truth",
        )
        return controller

    def test_handoff_requires_both_position_axes_within_tolerance(self) -> None:
        only_x_inside = self.hover[:6].copy()
        only_x_inside[1] = 1.051
        x_controller = self._check_handoff_once(only_x_inside)
        self.assertFalse(x_controller.handoff_diagnostics[-1]["conditions"]["y_position"])
        self.assertIsNone(x_controller.handoff_time_s)

        only_y_inside = self.hover[:6].copy()
        only_y_inside[0] = 0.051
        y_controller = self._check_handoff_once(only_y_inside)
        self.assertFalse(y_controller.handoff_diagnostics[-1]["conditions"]["x_position"])
        self.assertIsNone(y_controller.handoff_time_s)

        both_inside = self.hover[:6].copy()
        both_inside[:2] = [0.05, 0.95]
        both_controller = self._check_handoff_once(both_inside)
        self.assertTrue(both_controller.handoff_diagnostics[-1]["conditions"]["x_position"])
        self.assertTrue(both_controller.handoff_diagnostics[-1]["conditions"]["y_position"])
        self.assertEqual(both_controller.active_controller, "LQR")
        self.assertEqual(both_controller.handoff_diagnostic["state_source"], "ground_truth")

    def test_handoff_rejects_excessive_velocity_and_attitude(self) -> None:
        fast = self.hover[:6].copy()
        fast[2] = 0.17
        fast_controller = self._check_handoff_once(fast)
        self.assertFalse(fast_controller.handoff_diagnostics[-1]["conditions"]["x_velocity"])
        self.assertIsNone(fast_controller.handoff_time_s)

        tilted = self.hover[:6].copy()
        tilted[4] = np.deg2rad(5.1)
        tilted_controller = self._check_handoff_once(tilted)
        self.assertFalse(tilted_controller.handoff_diagnostics[-1]["conditions"]["attitude"])
        self.assertIsNone(tilted_controller.handoff_time_s)

    def test_handoff_rejects_ground_contact_and_actuator_mismatch(self) -> None:
        grounded_controller = self._check_handoff_once(
            self.hover[:6], clearance_m=0.0
        )
        self.assertFalse(grounded_controller.handoff_diagnostics[-1]["conditions"]["airborne"])
        self.assertIsNone(grounded_controller.handoff_time_s)

        mismatched_actuators = self.hover[6:9].copy()
        mismatched_actuators[1] = np.deg2rad(1.1)
        actuator_controller = self._check_handoff_once(
            self.hover[:6], actuator_state=mismatched_actuators
        )
        self.assertFalse(
            actuator_controller.handoff_diagnostics[-1]["conditions"]["actuator_gimbal"]
        )
        self.assertIsNone(actuator_controller.handoff_time_s)

    def test_brief_hover_entry_does_not_handoff_and_never_entry_stays_nmpc(self) -> None:
        brief = HybridNMPCController(
            cast(NonlinearMPCController, self.nmpc),
            cast(LQRController, self.lqr),
            consecutive_updates=2,
            bumpless_updates=1,
        )
        for time_s, x in ((0.0, 0.0), (0.05, 0.06), (0.10, 0.0)):
            state = self.hover[:6].copy()
            state[0] = x
            brief.update(
                time_s,
                self.hover,
                self.reference,
                handoff_state=state,
                handoff_actuator_state=self.hover[6:9],
                handoff_ground_clearance_m=1.0,
                handoff_state_source="ground_truth",
            )
        self.assertIsNone(brief.handoff_time_s)
        self.assertEqual(brief.active_controller, "NMPC")

        never = HybridNMPCController(
            cast(NonlinearMPCController, self.nmpc),
            cast(LQRController, self.lqr),
            consecutive_updates=2,
            bumpless_updates=1,
        )
        outside = self.hover[:6].copy()
        outside[0] = 0.1
        for index in range(80):
            never.update(
                index * 0.05,
                self.hover,
                self.reference,
                handoff_state=outside,
                handoff_actuator_state=self.hover[6:9],
                handoff_ground_clearance_m=1.0,
                handoff_state_source="ground_truth",
            )
        self.assertIsNone(never.handoff_time_s)
        self.assertEqual(never.active_controller, "NMPC")
        self.assertFalse(never.handoff_diagnostics[-1]["conditions"]["x_position"])

    def test_handoff_requires_consecutive_hover_updates(self) -> None:
        outside_hover = self.hover.copy()
        outside_hover[1] -= 0.2
        self.controller.update(0.0, self.hover, self.reference)
        self.controller.update(0.05, outside_hover, self.reference)
        for index in range(2):
            _, mode = self.controller.update(
                0.1 + index * 0.05, self.hover, self.reference
            )
            self.assertEqual(mode, "NMPC")
        self.assertEqual(self.controller.active_controller, "NMPC")

        _, mode = self.controller.update(0.2, self.hover, self.reference)

        self.assertEqual(mode, "NMPC")
        self.assertEqual(self.controller.active_controller, "LQR")
        assert self.controller.handoff_time_s is not None
        self.assertAlmostEqual(self.controller.handoff_time_s, 0.2)

    def test_handoff_is_bumpless_and_stops_nmpc_updates(self) -> None:
        for index in range(3):
            self.controller.update(index * 0.05, self.hover, self.reference)
        nmpc_calls_at_handoff = self.nmpc.calls

        first_lqr_command, mode = self.controller.update(
            0.15, self.hover, self.reference
        )
        next_lqr_command, _ = self.controller.update(
            0.16, self.hover, self.reference
        )

        self.assertEqual(mode, "LQR")
        np.testing.assert_array_equal(first_lqr_command, [12.0, 0.1])
        np.testing.assert_allclose(next_lqr_command, [10.905, 0.05])
        self.assertEqual(self.nmpc.calls, nmpc_calls_at_handoff)
        self.assertEqual(self.lqr.calls, 2)

    def test_complete_maneuver_hands_off_and_remains_stable(self) -> None:
        vehicle = VehicleParameters()
        hover_state = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        hover_input = np.array([vehicle.mass_kg * 9.81, 0.0])
        config = SimulationConfig(
            duration_s=4.0,
            output_step_s=0.01,
            initial_position_world_m=(0.0, 0.0),
            initial_velocity_world_m_s=(0.0, 0.0),
            thrust_magnitude_n=10.0,
            maximum_thrust_n=20.0,
            maximum_gimbal_angular_velocity_rad_s=np.deg2rad(150.0),
            maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(720.0),
            gimbal_actuator_lag_s=0.05,
            thrust_response_lag_s=0.1,
            reference_trajectory=constant_reference(
                ReferenceState(z_m=1.0)
            ),
        )
        actuator_equilibrium = np.array([hover_input[0], 0.0, 0.0])
        nmpc = NonlinearMPCController(
            vehicle,
            config,
            hover_state,
            actuator_equilibrium,
            hover_input,
            input_limits=(
                (0.0, 20.0),
                (-np.deg2rad(15.0), np.deg2rad(15.0)),
            ),
            control_period_s=0.05,
            horizon_steps=16,
            max_iterations=6,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lqr = design_augmented_lqr(
                vehicle,
                hover_state,
                actuator_equilibrium,
                hover_input,
                np.diag([5.0, 10.0, 5.0, 10.0, 100.0, 10.0, 2.0, 20.0, 1.0]),
                np.diag([2.0, 20.0]),
                config,
                input_limits=(
                    (0.0, 20.0),
                    (-np.deg2rad(15.0), np.deg2rad(15.0)),
                ),
            )
        hybrid = HybridNMPCController(
            nmpc, lqr, lqr_control_period_s=config.output_step_s
        )
        result = run_simulation(vehicle, replace(config, controller=hybrid))

        self.assertIsNotNone(hybrid.handoff_time_s)
        assert hybrid.handoff_time_s is not None
        assert result.controller_mode is not None
        self.assertEqual(result.controller_mode[-1], "LQR")
        self.assertLess(nmpc.optimization_calls, result.time_s.size // 2)
        self.assertEqual(nmpc.optimization_calls, len(hybrid.nmpc_update_times_s))
        self.assertGreater(len(hybrid.lqr_update_times_s), 0)
        assert hybrid.handoff_command_after is not None
        assert hybrid.handoff_command_before is not None
        np.testing.assert_array_equal(hybrid.handoff_command_after, hybrid.handoff_command_before)
        handoff_index = int(np.searchsorted(result.time_s, hybrid.handoff_time_s))
        remaining = result.state[handoff_index:]
        self.assertLess(np.max(np.abs(remaining[:, 1] - hover_state[1])), 0.08)
        self.assertLess(
            np.max(np.linalg.norm(remaining[:, 2:4], axis=1)), 0.16
        )
        self.assertLess(np.max(np.abs(remaining[:, 4])), np.deg2rad(5.0))
        self.assertLess(np.max(np.abs(remaining[:, 5])), 0.15)

        live = LiveSimulation(
            vehicle,
            replace(config, controller=hybrid),
            hybrid,
            result,
            graph_end_time_s=10.0,
        )
        nmpc_calls_at_handoff = nmpc.optimization_calls
        for _ in range(600):
            live.step_once()

        graph_result = live.graph_result
        self.assertTrue(live.graph_collection_complete)
        assert graph_result is not None
        self.assertEqual(graph_result.time_s[0], 0.0)
        self.assertEqual(graph_result.time_s[-1], 10.0)
        self.assertEqual(graph_result.time_s.size, 1001)
        self.assertEqual(nmpc.optimization_calls, nmpc_calls_at_handoff)
        frozen_graph_state = graph_result.state.copy()
        frozen_graph_time = graph_result.time_s.copy()
        for _ in range(500):
            live.step_once()

        self.assertAlmostEqual(live.current_time_s, 15.0)
        self.assertIs(live.graph_result, graph_result)
        np.testing.assert_array_equal(graph_result.state, frozen_graph_state)
        np.testing.assert_array_equal(graph_result.time_s, frozen_graph_time)
        self.assertEqual(live.replay_buffer_size, live.REPLAY_BUFFER_SAMPLES)
        buffered_bytes = live.buffered_sample_bytes
        for _ in range(500):
            live.step_once()
        self.assertAlmostEqual(live.current_time_s, 20.0)
        self.assertAlmostEqual(live.latest_sample.time_s, 20.0)
        self.assertEqual(live.buffered_sample_bytes, buffered_bytes)
        self.assertEqual(nmpc.optimization_calls, nmpc_calls_at_handoff)
        self.assertLessEqual(len(hybrid.lqr_update_times_s), 1000)
        with (
            patch("playback.perf_counter", side_effect=[100.0, 104.1, 104.2]),
            patch("playback.FuncAnimation") as animation_factory,
            patch.object(live, "start") as start_live,
        ):
            figure, _ = animate_simulation(
                result,
                vehicle,
                replace(config, controller=hybrid),
                show=False,
                live_simulation=live,
            )
            update_frame = animation_factory.call_args.args[1]
            first_live_text = update_frame(0)[-1].get_text()
            live.step_once()
            next_live_text = update_frame(1)[-1].get_text()
        first_frame_time = float(
            next(
                line for line in first_live_text.splitlines() if line.startswith("Time:")
            ).split()[1]
        )
        next_frame_time = float(
            next(
                line for line in next_live_text.splitlines() if line.startswith("Time:")
            ).split()[1]
        )
        self.assertGreater(first_frame_time, 10.0)
        self.assertGreater(next_frame_time, first_frame_time)
        start_live.assert_called_once()
        plt.close(figure)

    def test_live_worker_tracks_time_and_stops_cleanly(self) -> None:
        vehicle, config, controller, result = self._live_fixture()
        live = LiveSimulation(
            vehicle, config, controller, result, graph_end_time_s=10.0
        )

        live.start()
        sleep(0.18)
        live.stop()

        self.assertFalse(live.is_running)
        self.assertGreater(live.current_time_s, result.time_s[-1] + 0.05)
        self.assertGreater(live.worker_update_count, 5)
        self.assertGreater(live.measured_update_frequency_hz, 20.0)
        self.assertTrue(np.isfinite(live.worker_cpu_percent))
        self.assertIsNone(live.error_message)

    def test_closing_live_replay_stops_worker(self) -> None:
        vehicle, config, controller, result = self._live_fixture()
        live = LiveSimulation(
            vehicle, config, controller, result, graph_end_time_s=10.0
        )
        with patch("playback.FuncAnimation"):
            figure, _ = animate_simulation(
                result,
                vehicle,
                replace(config, controller=controller),
                show=False,
                live_simulation=live,
            )

        live.start()
        sleep(0.05)
        figure.canvas.callbacks.process(
            "close_event", CloseEvent("close_event", figure.canvas)
        )

        self.assertFalse(live.is_running)
        self.assertGreater(live.worker_update_count, 0)
        plt.close(figure)

    def test_worker_recovers_from_transient_deadline_lateness(self) -> None:
        vehicle, config, controller, result = self._live_fixture()
        live = LiveSimulation(
            vehicle, config, controller, result, graph_end_time_s=10.0
        )

        class FakeClock:
            now_s = 0.0
            first_wait = True

            def monotonic(self) -> float:
                return self.now_s

            def wait(self, delay_s: float) -> bool:
                self.now_s += delay_s
                if self.first_wait:
                    self.now_s += 0.119
                    self.first_wait = False
                return False

        clock = FakeClock()
        step_count = 0

        def stop_after_catch_up() -> None:
            nonlocal step_count
            step_count += 1
            if step_count == 15:
                live._stop_event.set()

        with (
            patch("simulation.monotonic", clock.monotonic),
            patch.object(live._stop_event, "wait", side_effect=clock.wait),
            patch.object(live, "step_once", side_effect=stop_after_catch_up),
        ):
            live.start()
            deadline_s = monotonic() + 1.0
            while live.is_running and monotonic() < deadline_s:
                sleep(0.001)
            live.stop()

        self.assertFalse(live.is_running)
        self.assertGreaterEqual(live.deadline_overrun_count, 1)
        self.assertAlmostEqual(live.maximum_lateness_s, 0.119)
        self.assertEqual(live.worker_update_count, 15)
        self.assertIsNone(live.error_message)

    def test_worker_continues_after_large_deadline_lateness(self) -> None:
        vehicle, config, controller, result = self._live_fixture()
        live = LiveSimulation(
            vehicle, config, controller, result, graph_end_time_s=10.0
        )

        class FakeClock:
            now_s = 0.0

            def monotonic(self) -> float:
                return self.now_s

            def wait(self, delay_s: float) -> bool:
                self.now_s += delay_s + 1.1
                return False

        clock = FakeClock()
        def stop_after_late_step() -> None:
            live._stop_event.set()

        with (
            patch("simulation.monotonic", clock.monotonic),
            patch.object(live._stop_event, "wait", side_effect=clock.wait),
            patch.object(live, "step_once", side_effect=stop_after_late_step),
        ):
            live.start()
            deadline_s = monotonic() + 1.0
            while live.is_running and monotonic() < deadline_s:
                sleep(0.001)
            live.stop()

        self.assertFalse(live.is_running)
        self.assertIsNone(live.error_message)
        self.assertEqual(live.worker_update_count, 1)
        self.assertGreaterEqual(live.deadline_overrun_count, 1)
        self.assertAlmostEqual(live.maximum_lateness_s, 1.1)
        self.assertEqual(live.current_time_s, result.time_s[-1])

    def test_live_worker_surfaces_integration_errors(self) -> None:
        vehicle, config, controller, result = self._live_fixture()
        live = LiveSimulation(
            vehicle, config, controller, result, graph_end_time_s=10.0
        )
        with patch(
            "simulation._integrate_with_ground_contact",
            side_effect=RuntimeError("integration failed"),
        ):
            live.start()
            deadline_s = monotonic() + 1.0
            while live.is_running and monotonic() < deadline_s:
                sleep(0.005)
            live.stop()

        self.assertFalse(live.is_running)
        self.assertIn("integration failed", live.error_message or "")
        self.assertEqual(live.current_time_s, result.time_s[-1])

    def test_failed_handoff_uses_four_second_graphs_and_no_live_worker(self) -> None:
        vehicle = VehicleParameters()
        failure_nmpc = _FakeNMPC()
        failure_nmpc.equilibrium_state = np.array(
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]
        )
        failure_lqr = _FakeLQR(failure_nmpc)
        failure_config = SimulationConfig(
            duration_s=4.0,
            output_step_s=0.05,
            maximum_thrust_n=20.0,
            gimbal_actuator_lag_s=0.05,
            thrust_response_lag_s=0.1,
            maximum_gimbal_angular_velocity_rad_s=np.deg2rad(150.0),
            maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(720.0),
            reference_trajectory=constant_reference(
                ReferenceState(z_m=100.0)
            ),
        )
        failure_nmpc.actuator_config = failure_config
        failure_nmpc.analysis = None
        failure_lqr.analysis = None
        failure_controller = HybridNMPCController(
            cast(NonlinearMPCController, failure_nmpc),
            cast(LQRController, failure_lqr),
        )
        failure_result = run_simulation(
            vehicle, replace(failure_config, controller=failure_controller)
        )

        self.assertFalse(_handoff_succeeded(failure_controller))
        self.assertEqual(failure_result.time_s[-1], 4.0)
        self.assertTrue(np.all(failure_result.controller_mode == "NMPC"))
        with self.assertRaisesRegex(ValueError, "successful LQR handoff"):
            LiveSimulation(
                vehicle,
                failure_config,
                failure_controller,
                failure_result,
            )
        graphs = _create_graphs(
            failure_result, replace(failure_config, controller=failure_controller)
        )
        first_graph_times = np.asarray(
            graphs[0].axes[0].lines[0].get_xdata(), dtype=float
        )
        final_graph_times = np.asarray(
            graphs[2].axes[0].lines[0].get_xdata(), dtype=float
        )
        self.assertEqual(first_graph_times[-1], 4.0)
        self.assertEqual(final_graph_times[-1], 4.0)
        for graph in graphs:
            plt.close(graph)


if __name__ == "__main__":
    unittest.main()
