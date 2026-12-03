"""Qualified, bumpless NMPC-to-LQR handoff for the 3D vehicle."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tvc_drone.physics.actuators import normalize_actuator_state_3d
from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_error_rotation_vector,
)
from tvc_drone.controllers.lqr_3d import LQRController3D
from tvc_drone.controllers.nmpc_3d import NonlinearMPCController3D
from tvc_drone.physics.physics_3d import ground_contact_geometry_3d
from tvc_drone.sim.references_3d import ReferenceState3D


@dataclass(frozen=True)
class HybridHandoffConfig3D:
    """Qualification tolerances and bumpless-blending settings for NMPC→LQR handoff."""

    position_tolerance_m: float = 0.05
    velocity_tolerance_m_s: float = 0.16
    attitude_tolerance_rad: float = np.deg2rad(5.0)
    yaw_envelope_tolerance_rad: float = np.deg2rad(15.0)
    angular_velocity_tolerance_rad_s: float = 0.15
    airborne_clearance_m: float = 0.01
    actuator_thrust_tolerance_n: float = 0.5
    actuator_gimbal_tolerance_rad: float = np.deg2rad(1.0)
    actuator_rate_tolerance_rad_s: float = 0.1
    consecutive_updates: int = 5
    bumpless_updates: int = 5
    lqr_control_period_s: float | None = None


class HybridNMPCController3D:
    """Run 3D NMPC until a stable hover region is qualified, then use 3D LQR."""

    display_name = "3D Hybrid NMPC + LQR"

    def __init__(
        self,
        nmpc: NonlinearMPCController3D,
        lqr: LQRController3D,
        *,
        config: HybridHandoffConfig3D | None = None,
        position_tolerance_m: float | None = None,
        velocity_tolerance_m_s: float | None = None,
        attitude_tolerance_rad: float | None = None,
        yaw_envelope_tolerance_rad: float | None = None,
        angular_velocity_tolerance_rad_s: float | None = None,
        airborne_clearance_m: float | None = None,
        actuator_thrust_tolerance_n: float | None = None,
        actuator_gimbal_tolerance_rad: float | None = None,
        actuator_rate_tolerance_rad_s: float | None = None,
        consecutive_updates: int | None = None,
        bumpless_updates: int | None = None,
        lqr_control_period_s: float | None = None,
    ) -> None:
        config = HybridHandoffConfig3D() if config is None else config
        if not isinstance(config, HybridHandoffConfig3D):
            raise ValueError("config must be a HybridHandoffConfig3D.")
        position_tolerance_m = (
            config.position_tolerance_m
            if position_tolerance_m is None
            else position_tolerance_m
        )
        velocity_tolerance_m_s = (
            config.velocity_tolerance_m_s
            if velocity_tolerance_m_s is None
            else velocity_tolerance_m_s
        )
        attitude_tolerance_rad = (
            config.attitude_tolerance_rad
            if attitude_tolerance_rad is None
            else attitude_tolerance_rad
        )
        yaw_envelope_tolerance_rad = (
            config.yaw_envelope_tolerance_rad
            if yaw_envelope_tolerance_rad is None
            else yaw_envelope_tolerance_rad
        )
        angular_velocity_tolerance_rad_s = (
            config.angular_velocity_tolerance_rad_s
            if angular_velocity_tolerance_rad_s is None
            else angular_velocity_tolerance_rad_s
        )
        airborne_clearance_m = (
            config.airborne_clearance_m
            if airborne_clearance_m is None
            else airborne_clearance_m
        )
        actuator_thrust_tolerance_n = (
            config.actuator_thrust_tolerance_n
            if actuator_thrust_tolerance_n is None
            else actuator_thrust_tolerance_n
        )
        actuator_gimbal_tolerance_rad = (
            config.actuator_gimbal_tolerance_rad
            if actuator_gimbal_tolerance_rad is None
            else actuator_gimbal_tolerance_rad
        )
        actuator_rate_tolerance_rad_s = (
            config.actuator_rate_tolerance_rad_s
            if actuator_rate_tolerance_rad_s is None
            else actuator_rate_tolerance_rad_s
        )
        consecutive_updates = (
            config.consecutive_updates
            if consecutive_updates is None
            else consecutive_updates
        )
        bumpless_updates = (
            config.bumpless_updates if bumpless_updates is None else bumpless_updates
        )
        lqr_control_period_s = (
            config.lqr_control_period_s
            if lqr_control_period_s is None
            else lqr_control_period_s
        )
        tolerances = (
            position_tolerance_m,
            velocity_tolerance_m_s,
            attitude_tolerance_rad,
            yaw_envelope_tolerance_rad,
            angular_velocity_tolerance_rad_s,
            actuator_thrust_tolerance_n,
            actuator_gimbal_tolerance_rad,
            actuator_rate_tolerance_rad_s,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in tolerances):
            raise ValueError("3D handoff tolerances must be finite and positive.")
        if consecutive_updates < 1:
            raise ValueError("consecutive_updates must be positive.")
        if bumpless_updates < 1:
            raise ValueError("bumpless_updates must be positive.")
        if not np.isfinite(airborne_clearance_m) or airborne_clearance_m < 0.0:
            raise ValueError("airborne_clearance_m must be finite and non-negative.")
        if lqr_control_period_s is not None and (
            not np.isfinite(lqr_control_period_s) or lqr_control_period_s <= 0.0
        ):
            raise ValueError("lqr_control_period_s must be finite and positive.")
        if nmpc.vehicle_parameters != lqr.vehicle_parameters:
            raise ValueError("3D NMPC and LQR must use the same vehicle parameters.")
        if not np.isclose(nmpc.gravity_m_s2, lqr.gravity_m_s2):
            raise ValueError("3D NMPC and LQR must use the same gravity.")
        if nmpc.actuator_parameters != lqr.actuator_parameters:
            raise ValueError("3D NMPC and LQR must use the same actuator parameters.")
        if not np.allclose(
            nmpc.equilibrium_state[:6], lqr.equilibrium_state[:6]
        ) or not np.allclose(
            nmpc.equilibrium_state[10:13], lqr.equilibrium_state[10:13]
        ):
            raise ValueError("3D NMPC and LQR must use the same hover state.")
        if np.linalg.norm(
            quaternion_error_rotation_vector(
                nmpc.equilibrium_state[6:10], lqr.equilibrium_state[6:10]
            )
        ) > 1e-8:
            raise ValueError("3D NMPC and LQR must use the same hover attitude.")
        if not np.allclose(
            nmpc.actuator_equilibrium_state, lqr.equilibrium_actuator_state
        ):
            raise ValueError("3D NMPC and LQR must use the same actuator equilibrium.")
        if not np.allclose(nmpc.equilibrium_command, lqr.equilibrium_command):
            raise ValueError("3D NMPC and LQR must use the same hover command.")

        self.nmpc = nmpc
        self.lqr = lqr
        self.hover_state = lqr.equilibrium_state.copy()
        self.control_period_s = nmpc.control_period_s
        self.lqr_control_period_s = (
            nmpc.control_period_s
            if lqr_control_period_s is None
            else float(lqr_control_period_s)
        )
        self.position_tolerance_m = float(position_tolerance_m)
        self.velocity_tolerance_m_s = float(velocity_tolerance_m_s)
        self.attitude_tolerance_rad = float(attitude_tolerance_rad)
        self.yaw_envelope_tolerance_rad = float(yaw_envelope_tolerance_rad)
        self.angular_velocity_tolerance_rad_s = float(
            angular_velocity_tolerance_rad_s
        )
        self.airborne_clearance_m = float(airborne_clearance_m)
        self.actuator_thrust_tolerance_n = float(actuator_thrust_tolerance_n)
        self.actuator_gimbal_tolerance_rad = float(actuator_gimbal_tolerance_rad)
        self.actuator_rate_tolerance_rad_s = float(actuator_rate_tolerance_rad_s)
        self.consecutive_updates_required = int(consecutive_updates)
        self.bumpless_updates = int(bumpless_updates)

        self._active_controller = "NMPC"
        self._integral_trim_time_s: float | None = None
        self._qualified_updates = 0
        self._bumpless_update_index = 0
        self._handoff_command: NDArray[np.float64] | None = None
        self.handoff_time_s: float | None = None
        self.hover_region_entry_time_s: float | None = None
        self.handoff_state: NDArray[np.float64] | None = None
        self.handoff_actuator_state: NDArray[np.float64] | None = None
        self.handoff_command_before: NDArray[np.float64] | None = None
        self.handoff_command_after: NDArray[np.float64] | None = None
        self.nmpc_update_times_s: list[float] = []
        self.lqr_update_times_s: deque[float] = deque(maxlen=1000)
        self.lqr_update_count = 0
        self._lqr_computation_time_s = 0.0
        self._maximum_lqr_update_time_s = 0.0
        self.handoff_diagnostics: list[dict[str, object]] = []
        self.handoff_diagnostic: dict[str, object] | None = None

    @property
    def equilibrium_state(self) -> NDArray[np.float64]:
        return self.hover_state.copy()

    @property
    def equilibrium_input(self) -> NDArray[np.float64]:
        return self.lqr.equilibrium_command.copy()

    @property
    def analysis(self):
        return self.lqr.analysis

    @property
    def active_controller(self) -> str:
        return self._active_controller

    @property
    def nmpc_computation_time_s(self) -> float:
        return float(sum(self.nmpc_update_times_s))

    @property
    def lqr_computation_time_s(self) -> float:
        return self._lqr_computation_time_s

    @property
    def mean_lqr_update_time_s(self) -> float:
        return (
            self.lqr_computation_time_s / self.lqr_update_count
            if self.lqr_update_count
            else 0.0
        )

    @property
    def maximum_lqr_update_time_s(self) -> float:
        return self._maximum_lqr_update_time_s

    def update(
        self,
        time_s: float,
        physical_state: ArrayLike,
        actuator_state: ArrayLike,
        reference_state: ArrayLike | ReferenceState3D,
        *,
        handoff_state: ArrayLike | None = None,
        handoff_actuator_state: ArrayLike | None = None,
        handoff_gimbal_rate_rad_s: ArrayLike | None = None,
        handoff_ground_clearance_m: float | None = None,
        handoff_state_source: str | None = None,
    ) -> tuple[NDArray[np.float64], str]:
        """Return one command and its source; gate using supplied measurements."""
        if not np.isfinite(time_s):
            raise ValueError("time_s must be finite.")
        state = np.asarray(physical_state, dtype=float)
        actuator = normalize_actuator_state_3d(actuator_state)
        if state.shape != (13,) or not np.all(np.isfinite(state)):
            raise ValueError("physical_state must contain thirteen finite values.")
        state = state.copy()
        state[6:10] = normalize_quaternion(state[6:10])
        reference = (
            reference_state.as_array()
            if isinstance(reference_state, ReferenceState3D)
            else np.asarray(reference_state, dtype=float)
        )
        if reference.shape != (13,) or not np.all(np.isfinite(reference)):
            raise ValueError("reference_state must contain thirteen finite values.")
        reference = reference.copy()
        reference[6:10] = normalize_quaternion(reference[6:10])
        self._validate_hover_reference(reference)

        if self._active_controller == "NMPC":
            prior_command = self.nmpc.previous_command
            gate_state = (
                state
                if handoff_state is None
                else np.asarray(handoff_state, dtype=float)
            )
            gate_actuator = (
                actuator.copy()
                if handoff_actuator_state is None
                else normalize_actuator_state_3d(handoff_actuator_state)
            )
            if gate_state.shape != (13,) or not np.all(np.isfinite(gate_state)):
                raise ValueError("handoff_state must contain thirteen finite values.")
            gate_state = gate_state.copy()
            gate_state[6:10] = normalize_quaternion(gate_state[6:10])
            source = handoff_state_source
            if source is None:
                source = (
                    "ground_truth"
                    if handoff_state is not None
                    else "estimated_state"
                )
            if source not in (
                "ground_truth",
                "estimated_state",
                "sensor_measurement",
            ):
                raise ValueError(
                    "handoff_state_source must be 'ground_truth', "
                    "'estimated_state', or 'sensor_measurement'."
                )
            gate_gimbal_rate = None
            if handoff_gimbal_rate_rad_s is not None:
                gate_gimbal_rate = np.asarray(
                    handoff_gimbal_rate_rad_s, dtype=float
                )
                if gate_gimbal_rate.shape != (2,) or not np.all(
                    np.isfinite(gate_gimbal_rate)
                ):
                    raise ValueError(
                        "handoff_gimbal_rate_rad_s must contain two finite values."
                    )
            clearance = (
                self._ground_clearance(gate_state, gate_actuator)
                if handoff_ground_clearance_m is None
                else float(handoff_ground_clearance_m)
            )
            if not np.isfinite(clearance):
                raise ValueError("handoff_ground_clearance_m must be finite.")

            started = perf_counter()
            command = self.nmpc.command(state, actuator, reference)
            self.nmpc_update_times_s.append(perf_counter() - started)
            self._integral_trim_time_s = float(time_s)
            if gate_gimbal_rate is None:
                gate_gimbal_rate = gate_actuator[3:5].copy()
            diagnostic = self._handoff_check(
                float(time_s),
                gate_state,
                gate_actuator,
                gate_gimbal_rate,
                reference,
                clearance,
                source,
            )
            if bool(diagnostic["conditions_satisfied"]):
                if self._qualified_updates == 0:
                    self.hover_region_entry_time_s = float(time_s)
                self._qualified_updates += 1
            else:
                self._qualified_updates = 0
                self.hover_region_entry_time_s = None
            diagnostic["qualified_updates"] = self._qualified_updates
            diagnostic["transitioned"] = (
                self._qualified_updates >= self.consecutive_updates_required
            )
            self.handoff_diagnostics.append(diagnostic)
            if self._qualified_updates >= self.consecutive_updates_required:
                self._active_controller = "LQR"
                self.handoff_time_s = float(time_s)
                self.handoff_state = gate_state.copy()
                self.handoff_actuator_state = gate_actuator.copy()
                self.handoff_command_before = command.copy()
                self._handoff_command = command.copy()
                self.handoff_diagnostic = diagnostic.copy()
            return command, "NMPC"

        started = perf_counter()
        lqr_command = self.lqr.command(
            state,
            actuator,
            reference_state=reference,
        )
        elapsed_s = (
            0.0
            if self._integral_trim_time_s is None
            else max(0.0, float(time_s) - self._integral_trim_time_s)
        )
        lqr_command = self.nmpc.apply_integral_trim(
            lqr_command, state, reference, elapsed_s
        )
        self._integral_trim_time_s = float(time_s)
        update_time_s = perf_counter() - started
        self.lqr_update_times_s.append(update_time_s)
        self.lqr_update_count += 1
        self._lqr_computation_time_s += update_time_s
        self._maximum_lqr_update_time_s = max(
            self._maximum_lqr_update_time_s, update_time_s
        )
        if self._handoff_command is not None:
            blend = min(self._bumpless_update_index / self.bumpless_updates, 1.0)
            command = (1.0 - blend) * self._handoff_command + blend * lqr_command
            self._bumpless_update_index += 1
            if blend >= 1.0:
                self._handoff_command = None
        else:
            command = lqr_command
        if self.handoff_command_after is None:
            self.handoff_command_after = command.copy()
        return command, "LQR"

    def _validate_hover_reference(self, reference: NDArray[np.float64]) -> None:
        if (
            np.linalg.norm(reference[3:6]) > 1e-8
            or np.linalg.norm(reference[10:13]) > 1e-8
            or np.linalg.norm(
                quaternion_error_rotation_vector(
                    reference[6:10], self.lqr.equilibrium_quaternion
                )
            )
            > 1e-8
        ):
            raise ValueError(
                "3D hybrid LQR handoff requires a static reference attitude "
                "and zero reference velocity/rate."
            )

    def _ground_clearance(
        self,
        state: NDArray[np.float64],
        actuator_state: NDArray[np.float64],
    ) -> float:
        return ground_contact_geometry_3d(
            state,
            self.nmpc.vehicle_parameters,
            actuator_state[1:3],
        )[0]

    def _handoff_check(
        self,
        time_s: float,
        state: NDArray[np.float64],
        actuator_state: NDArray[np.float64],
        gimbal_rate: NDArray[np.float64],
        reference: NDArray[np.float64],
        ground_clearance_m: float,
        state_source: str,
    ) -> dict[str, object]:
        position_error = state[:3] - reference[:3]
        velocity_error = state[3:6] - reference[3:6]
        attitude_error = quaternion_error_rotation_vector(
            state[6:10], reference[6:10]
        )
        attitude_tilt_error = float(np.linalg.norm(attitude_error[:2]))
        yaw_error = float(attitude_error[2])
        angular_velocity_error = state[10:13] - reference[10:13]
        actuator_target = self.lqr.equilibrium_actuator_state
        actuator_error = actuator_state - actuator_target
        gimbal_rate = np.asarray(gimbal_rate, dtype=float)
        epsilon = 1e-12
        conditions = {
            "position_x": abs(float(position_error[0]))
            <= self.position_tolerance_m + epsilon,
            "position_y": abs(float(position_error[1]))
            <= self.position_tolerance_m + epsilon,
            "position_z": abs(float(position_error[2]))
            <= self.position_tolerance_m + epsilon,
            "velocity_x": abs(float(velocity_error[0]))
            <= self.velocity_tolerance_m_s + epsilon,
            "velocity_y": abs(float(velocity_error[1]))
            <= self.velocity_tolerance_m_s + epsilon,
            "velocity_z": abs(float(velocity_error[2]))
            <= self.velocity_tolerance_m_s + epsilon,
            "attitude": attitude_tilt_error
            <= self.attitude_tolerance_rad + epsilon,
            "yaw_operating_envelope": abs(yaw_error)
            <= self.yaw_envelope_tolerance_rad + epsilon,
            "angular_velocity_x": abs(float(angular_velocity_error[0]))
            <= self.angular_velocity_tolerance_rad_s + epsilon,
            "angular_velocity_y": abs(float(angular_velocity_error[1]))
            <= self.angular_velocity_tolerance_rad_s + epsilon,
            "angular_velocity_z": abs(float(angular_velocity_error[2]))
            <= self.angular_velocity_tolerance_rad_s + epsilon,
            "airborne": ground_clearance_m > self.airborne_clearance_m,
            "actuator_thrust": abs(float(actuator_error[0]))
            <= self.actuator_thrust_tolerance_n + epsilon,
            "gimbal_1": abs(float(actuator_error[1]))
            <= self.actuator_gimbal_tolerance_rad + epsilon,
            "gimbal_2": abs(float(actuator_error[2]))
            <= self.actuator_gimbal_tolerance_rad + epsilon,
            "gimbal_rate_1": abs(float(gimbal_rate[0]))
            <= self.actuator_rate_tolerance_rad_s + epsilon,
            "gimbal_rate_2": abs(float(gimbal_rate[1]))
            <= self.actuator_rate_tolerance_rad_s + epsilon,
        }
        return {
            "time_s": time_s,
            "state_source": state_source,
            "position_world_m": state[:3].copy(),
            "target_position_world_m": reference[:3].copy(),
            "position_error_world_m": position_error.copy(),
            "velocity_world_m_s": state[3:6].copy(),
            "velocity_error_world_m_s": velocity_error.copy(),
            "attitude_error_rotation_vector_rad": attitude_error.copy(),
            "attitude_error_rad": float(np.linalg.norm(attitude_error)),
            "attitude_tilt_error_rad": attitude_tilt_error,
            "yaw_error_rad": yaw_error,
            "yaw_envelope_tolerance_rad": self.yaw_envelope_tolerance_rad,
            "angular_velocity_body_rad_s": state[10:13].copy(),
            "angular_velocity_error_body_rad_s": angular_velocity_error.copy(),
            "ground_clearance_m": float(ground_clearance_m),
            "actuator_state": actuator_state.copy(),
            "actuator_target": actuator_target.copy(),
            "actuator_error": actuator_error.copy(),
            "gimbal_rate_rad_s": gimbal_rate.copy(),
            "conditions": conditions,
            "conditions_satisfied": all(conditions.values()),
            "transitioned": False,
            "qualified_updates": self._qualified_updates,
            "required_updates": self.consecutive_updates_required,
        }
