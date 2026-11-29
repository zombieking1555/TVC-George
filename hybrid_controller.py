"""State-based, bumpless transition from NMPC ascent to LQR hover control."""

from collections import deque
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from controller import wrapped_angle_error
from lqr import AugmentedLQRController, LQRController
from nmpc import NonlinearMPCController
from physics import ground_contact_geometry


class HybridNMPCController:
    """Run NMPC until a qualified hover region is reached, then use LQR.

    Position tolerances apply independently to world x and z (reported as
    horizontal x and vertical y in handoff diagnostics). Velocity tolerances
    apply independently to vx and vz. Handoff also requires the configured
    attitude/rate limits, positive airborne clearance, and actuator errors
    within their configured equilibrium tolerances for consecutive updates.
    """

    display_name = "Hybrid NMPC + LQR"

    def __init__(
        self,
        nmpc: NonlinearMPCController,
        lqr: LQRController | AugmentedLQRController,
        *,
        position_tolerance_m: float = 0.05,
        velocity_tolerance_m_s: float = 0.16,
        attitude_tolerance_rad: float = np.deg2rad(5.0),
        angular_velocity_tolerance_rad_s: float = 0.15,
        airborne_clearance_m: float = 0.01,
        actuator_thrust_tolerance_n: float = 0.5,
        actuator_gimbal_tolerance_rad: float = np.deg2rad(1.0),
        actuator_rate_tolerance_rad_s: float = 0.1,
        consecutive_updates: int = 5,
        bumpless_updates: int = 5,
        lqr_control_period_s: float | None = None,
    ) -> None:
        tolerances = (
            position_tolerance_m,
            velocity_tolerance_m_s,
            attitude_tolerance_rad,
            angular_velocity_tolerance_rad_s,
            actuator_thrust_tolerance_n,
            actuator_gimbal_tolerance_rad,
            actuator_rate_tolerance_rad_s,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in tolerances):
            raise ValueError("Hover handoff tolerances must be finite and positive.")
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
            raise ValueError("NMPC and LQR must use the same vehicle parameters.")
        if not np.isclose(nmpc.gravity_m_s2, lqr.gravity_m_s2):
            raise ValueError("NMPC and LQR must use the same gravity.")
        if not np.allclose(nmpc.equilibrium_state, lqr.equilibrium_state):
            raise ValueError("NMPC and LQR must use the same hover state.")
        if not np.allclose(nmpc.equilibrium_input, lqr.equilibrium_input):
            raise ValueError("NMPC and LQR must use the same hover input.")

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
        self._qualified_updates = 0
        self._bumpless_update_index = 0
        self._handoff_command: NDArray[np.float64] | None = None
        self.handoff_time_s: float | None = None
        self.hover_region_entry_time_s: float | None = None
        self.handoff_state: NDArray[np.float64] | None = None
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
        return self.lqr.equilibrium_input.copy()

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
        augmented_state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
        *,
        handoff_state: NDArray[np.float64] | None = None,
        handoff_actuator_state: NDArray[np.float64] | None = None,
        handoff_ground_clearance_m: float | None = None,
        handoff_state_source: str = "estimated_state",
    ) -> tuple[NDArray[np.float64], str]:
        """Return one held control update and the controller that produced it."""
        augmented_state = np.asarray(augmented_state, dtype=float)
        reference_state = np.asarray(reference_state, dtype=float)
        if augmented_state.shape != (9,) or not np.all(np.isfinite(augmented_state)):
            raise ValueError("Hybrid controller state must contain nine finite values.")
        if reference_state.shape != (6,) or not np.all(np.isfinite(reference_state)):
            raise ValueError("Hybrid controller reference must contain six finite values.")

        if self._active_controller == "NMPC":
            started = perf_counter()
            command = self.nmpc.command(augmented_state, reference_state)
            self.nmpc_update_times_s.append(perf_counter() - started)
            gate_state = (
                augmented_state[:6]
                if handoff_state is None
                else np.asarray(handoff_state, dtype=float)
            )
            gate_actuator_state = (
                augmented_state[6:9]
                if handoff_actuator_state is None
                else np.asarray(handoff_actuator_state, dtype=float)
            )
            if gate_state.shape != (6,) or not np.all(np.isfinite(gate_state)):
                raise ValueError("handoff_state must contain six finite values.")
            if gate_actuator_state.shape != (3,) or not np.all(
                np.isfinite(gate_actuator_state)
            ):
                raise ValueError(
                    "handoff_actuator_state must contain three finite values."
                )
            if handoff_state_source not in ("ground_truth", "estimated_state"):
                raise ValueError(
                    "handoff_state_source must be 'ground_truth' or 'estimated_state'."
                )
            clearance_m = (
                float(handoff_ground_clearance_m)
                if handoff_ground_clearance_m is not None
                else float(
                    ground_contact_geometry(
                        gate_state, self.nmpc.vehicle_parameters
                    )[0]
                )
            )
            if not np.isfinite(clearance_m):
                raise ValueError("handoff_ground_clearance_m must be finite.")
            diagnostic = self._handoff_check(
                float(time_s),
                gate_state,
                gate_actuator_state,
                reference_state,
                clearance_m,
                "ground_truth" if handoff_state is not None else handoff_state_source,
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
                self.handoff_command_before = command.copy()
                self._handoff_command = command.copy()
                self.handoff_diagnostic = diagnostic.copy()
            return command, "NMPC"

        started = perf_counter()
        lqr_command = self.lqr.command(
            augmented_state
            if isinstance(self.lqr, AugmentedLQRController)
            else augmented_state[:6],
            reference_state,
        )
        update_time_s = perf_counter() - started
        self.lqr_update_times_s.append(update_time_s)
        self.lqr_update_count += 1
        self._lqr_computation_time_s += update_time_s
        self._maximum_lqr_update_time_s = max(
            self._maximum_lqr_update_time_s, update_time_s
        )
        if self._handoff_command is not None:
            blend = min(
                self._bumpless_update_index / self.bumpless_updates,
                1.0,
            )
            command = (
                (1.0 - blend) * self._handoff_command
                + blend * lqr_command
            )
            self._bumpless_update_index += 1
            if blend >= 1.0:
                self._handoff_command = None
        else:
            command = lqr_command
        if self.handoff_command_after is None:
            self.handoff_command_after = command.copy()
        return command, "LQR"

    def _handoff_check(
        self,
        time_s: float,
        state: NDArray[np.float64],
        actuator_state: NDArray[np.float64],
        reference: NDArray[np.float64],
        ground_clearance_m: float,
        state_source: str,
    ) -> dict[str, object]:
        """Evaluate and record every handoff gate against one consistent state."""
        position_error = state[:2] - reference[:2]
        velocity_error = state[2:4] - reference[2:4]
        attitude_error = float(
            wrapped_angle_error(float(reference[4]), float(state[4]))
        )
        angular_velocity_error = float(state[5] - reference[5])
        if isinstance(self.lqr, AugmentedLQRController):
            actuator_target = self.lqr.actuator_equilibrium_state
        else:
            actuator_target = np.array(
                [self.lqr.equilibrium_input[0], self.lqr.equilibrium_input[1], 0.0],
                dtype=float,
            )
        actuator_error = actuator_state - actuator_target
        comparison_epsilon = 1e-12
        conditions = {
            "x_position": abs(float(position_error[0]))
            <= self.position_tolerance_m + comparison_epsilon,
            "y_position": abs(float(position_error[1]))
            <= self.position_tolerance_m + comparison_epsilon,
            "x_velocity": abs(float(velocity_error[0]))
            <= self.velocity_tolerance_m_s,
            "y_velocity": abs(float(velocity_error[1]))
            <= self.velocity_tolerance_m_s,
            "attitude": abs(attitude_error) <= self.attitude_tolerance_rad,
            "angular_velocity": abs(angular_velocity_error)
            <= self.angular_velocity_tolerance_rad_s,
            "airborne": ground_clearance_m > self.airborne_clearance_m,
            "actuator_thrust": abs(float(actuator_error[0]))
            <= self.actuator_thrust_tolerance_n,
            "actuator_gimbal": abs(float(actuator_error[1]))
            <= self.actuator_gimbal_tolerance_rad,
            "actuator_rate": abs(float(actuator_error[2]))
            <= self.actuator_rate_tolerance_rad_s,
        }
        return {
            "time_s": time_s,
            "state_source": state_source,
            "actual_x_m": float(state[0]),
            "actual_y_m": float(state[1]),
            "target_x_m": float(reference[0]),
            "target_y_m": float(reference[1]),
            "x_error_m": float(position_error[0]),
            "y_error_m": float(position_error[1]),
            "position_tolerance_m": self.position_tolerance_m,
            "velocity_x_m_s": float(state[2]),
            "velocity_y_m_s": float(state[3]),
            "velocity_error_x_m_s": float(velocity_error[0]),
            "velocity_error_y_m_s": float(velocity_error[1]),
            "attitude_rad": float(state[4]),
            "attitude_error_rad": attitude_error,
            "angular_velocity_rad_s": float(state[5]),
            "angular_velocity_error_rad_s": angular_velocity_error,
            "ground_clearance_m": float(ground_clearance_m),
            "actuator_state": actuator_state.copy(),
            "actuator_target": actuator_target.copy(),
            "actuator_error": actuator_error.copy(),
            "conditions": conditions,
            "conditions_satisfied": all(conditions.values()),
            "transitioned": False,
            "qualified_updates": self._qualified_updates,
            "required_updates": self.consecutive_updates_required,
        }
