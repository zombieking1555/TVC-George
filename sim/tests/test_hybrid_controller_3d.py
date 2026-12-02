"""Stage 5 tests for the 3D NMPC-to-LQR handoff."""

import unittest
from typing import cast
from unittest.mock import patch

import numpy as np

from tvc_drone.physics.attitude import quaternion_from_euler
from tvc_drone.controllers.hybrid_controller_3d import HybridNMPCController3D
from tvc_drone.controllers.lqr_3d import LQRController3D, design_lqr_3d
from tvc_drone.controllers.nmpc_3d import NonlinearMPCController3D
from tvc_drone.physics.actuators import ActuatorParameters3D
from tvc_drone.physics.physics_3d import VehicleParameters3D


def _hover_state() -> np.ndarray:
    state = np.zeros(13, dtype=float)
    state[2] = 1.0
    state[6] = 1.0
    return state


def _lqr_weights() -> tuple[np.ndarray, np.ndarray]:
    state_weights = np.diag(
        [
            10.0, 10.0, 20.0,
            8.0, 8.0, 12.0,
            30.0, 30.0, 0.0,
            5.0, 5.0, 0.0,
            0.3, 1.0, 1.0,
        ]
    )
    return state_weights, np.diag([2.0, 0.5, 0.5])


def _controllers() -> tuple[
    NonlinearMPCController3D, LQRController3D, np.ndarray, np.ndarray
]:
    vehicle = VehicleParameters3D()
    actuators = ActuatorParameters3D()
    hover = _hover_state()
    equilibrium_command = np.array([vehicle.mass_kg * 9.81, 0.0, 0.0])
    q, r = _lqr_weights()
    lqr = design_lqr_3d(
        vehicle,
        hover,
        equilibrium_command,
        equilibrium_command,
        q,
        r,
        actuators,
    )
    nmpc = NonlinearMPCController3D(
        vehicle,
        actuators,
        hover,
        equilibrium_command,
        equilibrium_command,
        horizon_steps=2,
        max_iterations=2,
    )
    return nmpc, lqr, hover, equilibrium_command


def _conditions(controller: HybridNMPCController3D) -> dict[str, bool]:
    return cast(
        dict[str, bool], controller.handoff_diagnostics[-1]["conditions"]
    )


class HybridController3DTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nmpc, self.lqr, self.hover, self.equilibrium_command = _controllers()
        self.controller = HybridNMPCController3D(
            self.nmpc, self.lqr, consecutive_updates=1, bumpless_updates=2
        )

    def _update_with_gate_state(
        self,
        gate_state: np.ndarray | None = None,
        *,
        gate_actuator: np.ndarray | None = None,
        gimbal_rate: np.ndarray | None = None,
        clearance: float | None = None,
    ) -> HybridNMPCController3D:
        self.controller = HybridNMPCController3D(
            self.nmpc, self.lqr, consecutive_updates=1, bumpless_updates=2
        )
        self.controller.update(
            0.0,
            self.hover,
            self.equilibrium_command,
            self.hover,
            handoff_state=gate_state,
            handoff_actuator_state=gate_actuator,
            handoff_gimbal_rate_rad_s=gimbal_rate,
            handoff_ground_clearance_m=clearance,
        )
        return self.controller

    def test_controller_compatibility_checks_the_full_3d_operating_point(self) -> None:
        other_vehicle = VehicleParameters3D(mass_kg=1.1)
        other_command = np.array([other_vehicle.mass_kg * 9.81, 0.0, 0.0])
        other_lqr = design_lqr_3d(
            other_vehicle,
            self.hover,
            other_command,
            other_command,
            *_lqr_weights(),
        )
        with self.assertRaisesRegex(ValueError, "same vehicle parameters"):
            HybridNMPCController3D(self.nmpc, other_lqr)

    def test_handoff_gates_each_position_velocity_attitude_and_rate_axis(self) -> None:
        for index, key in enumerate(("position_x", "position_y", "position_z")):
            with self.subTest(gate=key):
                state = self.hover.copy()
                state[index] += 0.051
                controller = self._update_with_gate_state(state)
                self.assertFalse(_conditions(controller)[key])

        for index, key in enumerate(("velocity_x", "velocity_y", "velocity_z")):
            with self.subTest(gate=key):
                state = self.hover.copy()
                state[3 + index] = 0.161
                controller = self._update_with_gate_state(state)
                self.assertFalse(_conditions(controller)[key])

        tilted = self.hover.copy()
        tilted[6:10] = quaternion_from_euler(0.0, np.deg2rad(5.1), 0.0)
        controller = self._update_with_gate_state(tilted)
        self.assertFalse(_conditions(controller)["attitude"])

        yawed = self.hover.copy()
        yawed[6:10] = quaternion_from_euler(0.0, 0.0, 0.2)
        controller = self._update_with_gate_state(yawed)
        self.assertTrue(_conditions(controller)["attitude"])
        self.assertAlmostEqual(
            cast(float, controller.handoff_diagnostics[-1]["yaw_error_rad"]), 0.2
        )

        excessive_yaw = self.hover.copy()
        excessive_yaw[6:10] = quaternion_from_euler(0.0, 0.0, 0.3)
        controller = self._update_with_gate_state(excessive_yaw)
        self.assertFalse(_conditions(controller)["yaw_operating_envelope"])

        rotating = self.hover.copy()
        rotating[12] = 0.151
        controller = self._update_with_gate_state(rotating)
        self.assertFalse(_conditions(controller)["angular_velocity_z"])

    def test_handoff_requires_airborne_and_matched_thrust_gimbal_and_gimbal_rates(
        self,
    ) -> None:
        cases = (
            ("airborne", self.hover.copy(), self.equilibrium_command.copy(), [0.0, 0.0], 0.0),
            (
                "actuator_thrust",
                self.hover.copy(),
                self.equilibrium_command + [0.51, 0.0, 0.0],
                [0.0, 0.0],
                1.0,
            ),
            (
                "gimbal_1",
                self.hover.copy(),
                self.equilibrium_command + [0.0, np.deg2rad(1.1), 0.0],
                [0.0, 0.0],
                1.0,
            ),
            (
                "gimbal_rate_2",
                self.hover.copy(),
                self.equilibrium_command.copy(),
                [0.0, 0.101],
                1.0,
            ),
        )
        for key, state, actuator, rate, clearance in cases:
            with self.subTest(gate=key):
                controller = self._update_with_gate_state(
                    state,
                    gate_actuator=actuator,
                    gimbal_rate=np.asarray(rate),
                    clearance=clearance,
                )
                self.assertFalse(_conditions(controller)[key])
                self.assertEqual(controller.active_controller, "NMPC")

    def test_handoff_requires_consecutive_qualified_updates_and_resets_on_failure(
        self,
    ) -> None:
        controller = HybridNMPCController3D(
            self.nmpc, self.lqr, consecutive_updates=3, bumpless_updates=2
        )
        for index in range(2):
            _, mode = controller.update(
                index * 0.05, self.hover, self.equilibrium_command, self.hover
            )
            self.assertEqual(mode, "NMPC")
        outside = self.hover.copy()
        outside[0] = 0.1
        controller.update(
            0.1, self.hover, self.equilibrium_command, self.hover, handoff_state=outside
        )
        self.assertEqual(
            controller.handoff_diagnostics[-1]["qualified_updates"], 0
        )
        for index in range(3):
            _, mode = controller.update(
                0.15 + index * 0.05,
                self.hover,
                self.equilibrium_command,
                self.hover,
            )
            self.assertEqual(mode, "NMPC")
        self.assertEqual(controller.active_controller, "LQR")
        assert controller.handoff_time_s is not None
        self.assertAlmostEqual(controller.handoff_time_s, 0.25)

    def test_transition_is_bumpless_and_stops_calling_nmpc(self) -> None:
        controller = HybridNMPCController3D(
            self.nmpc, self.lqr, consecutive_updates=2, bumpless_updates=2
        )
        nmpc_output = np.array([11.0, 0.05, -0.04])
        with patch.object(
            self.nmpc, "command", return_value=nmpc_output.copy()
        ) as nmpc_command:
            command = np.zeros(3)
            for index in range(2):
                command, mode = controller.update(
                    index * 0.05,
                    self.hover,
                    self.equilibrium_command,
                    self.hover,
                    handoff_gimbal_rate_rad_s=[0.0, 0.0],
                )
                self.assertEqual(mode, "NMPC")
            np.testing.assert_array_equal(command, nmpc_output)

            first_lqr, mode = controller.update(
                0.1, self.hover, self.equilibrium_command, self.hover
            )
            self.assertEqual(mode, "LQR")
            np.testing.assert_array_equal(first_lqr, nmpc_output)
            half_blend, _ = controller.update(
                0.15, self.hover, self.equilibrium_command, self.hover
            )
            np.testing.assert_allclose(
                half_blend, 0.5 * (nmpc_output + self.equilibrium_command)
            )
            final, _ = controller.update(
                0.2, self.hover, self.equilibrium_command, self.hover
            )
            np.testing.assert_allclose(final, self.equilibrium_command)
            self.assertEqual(nmpc_command.call_count, 2)
        diagnostic = cast(dict[str, object], controller.handoff_diagnostic)
        self.assertEqual(diagnostic["state_source"], "estimated_state")
        np.testing.assert_array_equal(controller.handoff_command_before, nmpc_output)
        np.testing.assert_array_equal(controller.handoff_command_after, nmpc_output)

    def test_handoff_rejects_references_the_lqr_cannot_track(self) -> None:
        moving_reference = self.hover.copy()
        moving_reference[3] = 0.1
        with self.assertRaisesRegex(ValueError, "static reference"):
            self.controller.update(
                0.0,
                self.hover,
                self.equilibrium_command,
                moving_reference,
            )

    def test_invalid_handoff_measurement_does_not_advance_nmpc(self) -> None:
        with patch.object(self.nmpc, "command") as nmpc_command:
            with self.assertRaisesRegex(ValueError, "two finite values"):
                self.controller.update(
                    0.0,
                    self.hover,
                    self.equilibrium_command,
                    self.hover,
                    handoff_gimbal_rate_rad_s=[0.0],
                )
        nmpc_command.assert_not_called()

    def test_default_ground_clearance_uses_vehicle_geometry(self) -> None:
        self._update_with_gate_state()
        diagnostic = self.controller.handoff_diagnostics[-1]
        self.assertGreater(cast(float, diagnostic["ground_clearance_m"]), 0.01)
        self.assertEqual(diagnostic["state_source"], "estimated_state")


if __name__ == "__main__":
    unittest.main()
