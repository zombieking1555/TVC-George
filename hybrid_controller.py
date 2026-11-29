"""State-based, bumpless transition from NMPC ascent to LQR hover control."""

from collections import deque
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from controller import wrapped_angle_error
from lqr import AugmentedLQRController, LQRController
from nmpc import NonlinearMPCController


class HybridNMPCController:
    """Run NMPC until a stable hover region is reached, then remain on LQR."""

    display_name = "Hybrid NMPC + LQR"

    def __init__(
        self,
        nmpc: NonlinearMPCController,
        lqr: LQRController | AugmentedLQRController,
        *,
        altitude_tolerance_m: float = 0.08,
        velocity_tolerance_m_s: float = 0.16,
        attitude_tolerance_rad: float = np.deg2rad(5.0),
        angular_velocity_tolerance_rad_s: float = 0.15,
        consecutive_updates: int = 5,
        bumpless_updates: int = 5,
        lqr_control_period_s: float | None = None,
    ) -> None:
        tolerances = (
            altitude_tolerance_m,
            velocity_tolerance_m_s,
            attitude_tolerance_rad,
            angular_velocity_tolerance_rad_s,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in tolerances):
            raise ValueError("Hover handoff tolerances must be finite and positive.")
        if consecutive_updates < 1:
            raise ValueError("consecutive_updates must be positive.")
        if bumpless_updates < 1:
            raise ValueError("bumpless_updates must be positive.")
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
        self.altitude_tolerance_m = float(altitude_tolerance_m)
        self.velocity_tolerance_m_s = float(velocity_tolerance_m_s)
        self.attitude_tolerance_rad = float(attitude_tolerance_rad)
        self.angular_velocity_tolerance_rad_s = float(
            angular_velocity_tolerance_rad_s
        )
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
            if self._inside_hover_region(augmented_state[:6]):
                if self._qualified_updates == 0:
                    self.hover_region_entry_time_s = float(time_s)
                self._qualified_updates += 1
            else:
                self._qualified_updates = 0
                self.hover_region_entry_time_s = None
            if self._qualified_updates >= self.consecutive_updates_required:
                self._active_controller = "LQR"
                self.handoff_time_s = float(time_s)
                self.handoff_state = augmented_state[:6].copy()
                self.handoff_command_before = command.copy()
                self._handoff_command = command.copy()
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

    def _inside_hover_region(self, state: NDArray[np.float64]) -> bool:
        velocity_error = np.linalg.norm(state[2:4] - self.hover_state[2:4])
        angle_error = abs(
            wrapped_angle_error(self.hover_state[4], float(state[4]))
        )
        return bool(
            abs(state[1] - self.hover_state[1]) <= self.altitude_tolerance_m
            and velocity_error <= self.velocity_tolerance_m_s
            and angle_error <= self.attitude_tolerance_rad
            and abs(state[5] - self.hover_state[5])
            <= self.angular_velocity_tolerance_rad_s
        )
