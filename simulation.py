"""Numerical integration, controller selection, and sampled simulation data."""

from collections.abc import Callable
from collections import deque
from dataclasses import dataclass
from threading import Event, Lock, Thread, current_thread
from time import monotonic, thread_time

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from actuators import (
    actuator_configuration_signature,
    build_augmented_state,
    evaluate_actuator_dynamics,
)
from controller import wrapped_angle_error
from control_analysis import OperatingPointAnalysis
from hybrid_controller import HybridNMPCController
from lqr import AugmentedLQRController, LQRController
from nmpc import NonlinearMPCController
from parameters import SimulationConfig, VehicleParameters
from physics import (
    apply_ground_reaction,
    evaluate_dynamics,
    ground_contact_geometry,
    ground_force_contact_offset,
    ground_reaction_force_n,
)
from references import ReferenceState, evaluate_reference


@dataclass(frozen=True)
class SimulationResult:
    """Physical/reference histories, actual controls, and actuator states."""

    time_s: NDArray[np.float64]
    state: NDArray[np.float64]
    reference_state: NDArray[np.float64] | None = None
    state_error: NDArray[np.float64] | None = None
    control_input: NDArray[np.float64] | None = None
    control_deviation: NDArray[np.float64] | None = None
    thrust_magnitude_n: NDArray[np.float64] | None = None
    gimbal_command_rad: NDArray[np.float64] | None = None
    net_force_world_n: NDArray[np.float64] | None = None
    net_torque_nm: NDArray[np.float64] | None = None
    diagnostics: OperatingPointAnalysis | None = None
    control_command: NDArray[np.float64] | None = None
    actuator_state: NDArray[np.float64] | None = None
    controller_mode: NDArray[np.str_] | None = None

    @property
    def position_world_m(self) -> NDArray[np.float64]:
        return self.state[:, 0:2]

    @property
    def velocity_world_m_s(self) -> NDArray[np.float64]:
        return self.state[:, 2:4]

    @property
    def angle_rad(self) -> NDArray[np.float64]:
        return self.state[:, 4]

    @property
    def angular_velocity_rad_s(self) -> NDArray[np.float64]:
        return self.state[:, 5]

    @property
    def control_inputs(self) -> NDArray[np.float64] | None:
        """Alias for the actual [thrust, gimbal] input history."""
        return self.control_input


@dataclass(frozen=True)
class ReplaySample:
    time_s: float
    state: NDArray[np.float64]
    reference_state: NDArray[np.float64]
    control_input: NDArray[np.float64]
    control_command: NDArray[np.float64]
    controller_mode: str


class LiveSimulation:
    """Run post-handoff LQR at the configured control rate on a worker thread."""

    REPLAY_BUFFER_SAMPLES = 300

    def __init__(
        self,
        vehicle: VehicleParameters,
        config: SimulationConfig,
        controller: HybridNMPCController,
        initial_result: SimulationResult,
        *,
        graph_end_time_s: float = 10.0,
    ) -> None:
        if controller.active_controller != "LQR" or controller.handoff_time_s is None:
            raise ValueError("Live simulation requires a successful LQR handoff.")
        if not np.isfinite(graph_end_time_s) or graph_end_time_s <= 0.0:
            raise ValueError("graph_end_time_s must be finite and positive.")
        if (
            initial_result.time_s.ndim != 1
            or initial_result.time_s.size < 2
            or initial_result.state.shape != (initial_result.time_s.size, 6)
            or initial_result.actuator_state is None
            or initial_result.actuator_state.shape != (initial_result.time_s.size, 3)
            or initial_result.reference_state is None
            or initial_result.control_input is None
            or initial_result.control_command is None
        ):
            raise ValueError(
                "initial_result must contain state, reference, control, and actuator histories."
            )
        if not np.all(np.isfinite(initial_result.time_s)) or np.any(
            np.diff(initial_result.time_s) <= 0.0
        ):
            raise ValueError("initial_result.time_s must be strictly increasing.")
        if graph_end_time_s <= float(initial_result.time_s[-1]):
            raise ValueError("The graph window must extend beyond the initial simulation.")
        updates_to_graph_end = (
            graph_end_time_s - float(initial_result.time_s[-1])
        ) / controller.lqr_control_period_s
        if not np.isclose(updates_to_graph_end, round(updates_to_graph_end), atol=1e-8):
            raise ValueError(
                "The graph end time must align with the LQR control update period."
            )

        self.vehicle = vehicle
        self.config = config
        self.controller = controller
        self.step_s = controller.lqr_control_period_s
        self.graph_end_time_s = float(graph_end_time_s)
        self._reference_default = _default_reference(config)
        self._state_lock = Lock()
        self._step_lock = Lock()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._error: Exception | None = None
        self._graph_result: SimulationResult | None = None
        self._graph_records: list[ReplaySample] | None = []
        self._replay_buffer: deque[ReplaySample] = deque(
            maxlen=self.REPLAY_BUFFER_SAMPLES
        )
        self._current_time_s = float(initial_result.time_s[-1])
        self._current_state = initial_result.state[-1].copy()
        self._current_actuator_state = initial_result.actuator_state[-1].copy()
        self._current_command = initial_result.control_command[-1].copy()
        self._current_control = initial_result.control_input[-1].copy()
        self._current_reference = initial_result.reference_state[-1].copy()
        self._current_mode = (
            str(initial_result.controller_mode[-1])
            if initial_result.controller_mode is not None
            else "LQR"
        )
        self._worker_start_wall_s: float | None = None
        self._worker_end_wall_s: float | None = None
        self._worker_cpu_s = 0.0
        self._worker_update_count = 0
        self._deadline_overrun_count = 0
        self._maximum_lateness_s = 0.0
        self._maximum_step_duration_s = 0.0

        graph_indices = np.flatnonzero(
            initial_result.time_s <= self.graph_end_time_s + 1e-10
        )
        for index in graph_indices:
            sample = ReplaySample(
                time_s=float(initial_result.time_s[index]),
                state=initial_result.state[index].copy(),
                reference_state=initial_result.reference_state[index].copy(),
                control_input=initial_result.control_input[index].copy(),
                control_command=initial_result.control_command[index].copy(),
                controller_mode=(
                    str(initial_result.controller_mode[index])
                    if initial_result.controller_mode is not None
                    else "LQR"
                ),
            )
            self._graph_records.append(sample)
        replay_start = max(
            0, initial_result.time_s.size - self.REPLAY_BUFFER_SAMPLES
        )
        for index in range(replay_start, initial_result.time_s.size):
            self._replay_buffer.append(
                ReplaySample(
                    time_s=float(initial_result.time_s[index]),
                    state=initial_result.state[index].copy(),
                    reference_state=initial_result.reference_state[index].copy(),
                    control_input=initial_result.control_input[index].copy(),
                    control_command=initial_result.control_command[index].copy(),
                    controller_mode=(
                        str(initial_result.controller_mode[index])
                        if initial_result.controller_mode is not None
                        else "LQR"
                    ),
                )
            )

    @property
    def current_time_s(self) -> float:
        with self._state_lock:
            return self._current_time_s

    @property
    def latest_sample(self) -> ReplaySample:
        with self._state_lock:
            return ReplaySample(
                time_s=self._current_time_s,
                state=self._current_state.copy(),
                reference_state=self._current_reference.copy(),
                control_input=self._current_control.copy(),
                control_command=self._current_command.copy(),
                controller_mode=self._current_mode,
            )

    @property
    def graph_collection_complete(self) -> bool:
        with self._state_lock:
            return self._graph_result is not None

    @property
    def graph_result(self) -> SimulationResult | None:
        with self._state_lock:
            if self._graph_result is not None:
                return self._graph_result
            if self._graph_records is None:
                return None
            return self._make_graph_result(self._graph_records)

    @property
    def replay_buffer_size(self) -> int:
        with self._state_lock:
            return len(self._replay_buffer)

    @property
    def buffered_sample_bytes(self) -> int:
        with self._state_lock:
            replay_bytes = sum(
                sample.state.nbytes
                + sample.reference_state.nbytes
                + sample.control_input.nbytes
                + sample.control_command.nbytes
                for sample in self._replay_buffer
            )
            graph_bytes = 0
            if self._graph_result is not None:
                for values in (
                    self._graph_result.time_s,
                    self._graph_result.state,
                    self._graph_result.reference_state,
                    self._graph_result.control_input,
                    self._graph_result.control_command,
                ):
                    if values is not None:
                        graph_bytes += values.nbytes
            elif self._graph_records is not None:
                graph_bytes = sum(
                    sample.state.nbytes
                    + sample.reference_state.nbytes
                    + sample.control_input.nbytes
                    + sample.control_command.nbytes
                    + 8
                    for sample in self._graph_records
                )
            return replay_bytes + graph_bytes

    @property
    def error_message(self) -> str | None:
        with self._state_lock:
            return None if self._error is None else str(self._error)

    @property
    def worker_update_count(self) -> int:
        return self._worker_update_count

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def measured_update_frequency_hz(self) -> float:
        elapsed = self.worker_wall_time_s
        return self._worker_update_count / elapsed if elapsed > 0.0 else 0.0

    @property
    def worker_wall_time_s(self) -> float:
        if self._worker_start_wall_s is None:
            return 0.0
        end_time = (
            self._worker_end_wall_s
            if self._worker_end_wall_s is not None
            else monotonic()
        )
        return max(0.0, end_time - self._worker_start_wall_s)

    @property
    def worker_cpu_percent(self) -> float:
        elapsed = self.worker_wall_time_s
        return 100.0 * self._worker_cpu_s / elapsed if elapsed > 0.0 else 0.0

    @property
    def maximum_lateness_s(self) -> float:
        return self._maximum_lateness_s

    @property
    def deadline_overrun_count(self) -> int:
        return self._deadline_overrun_count

    @property
    def maximum_step_duration_s(self) -> float:
        return self._maximum_step_duration_s

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None:
                raise RuntimeError("The live simulation has already been started.")
            if self.controller.active_controller != "LQR":
                raise RuntimeError("LQR is not active; continuous simulation is unsafe.")
            self._stop_event.clear()
            self._worker_start_wall_s = monotonic()
            self._thread = Thread(
                target=self._run_worker,
                name="live-lqr-simulation",
                daemon=False,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join()
        with self._state_lock:
            if self._worker_end_wall_s is None and self._worker_start_wall_s is not None:
                self._worker_end_wall_s = monotonic()

    def step_once(self) -> None:
        """Perform one exact LQR control/integration update."""
        with self._step_lock:
            with self._state_lock:
                start_time_s = self._current_time_s
                initial_augmented_state = np.concatenate(
                    (self._current_state, self._current_actuator_state)
                )
            end_time_s = start_time_s + self.step_s
            if abs(end_time_s - self.graph_end_time_s) <= self.step_s * 1e-8:
                end_time_s = self.graph_end_time_s
            reference = evaluate_reference(
                self.config.reference_trajectory,
                start_time_s,
                self._reference_default,
            )
            command, mode = self.controller.update(
                start_time_s, initial_augmented_state, reference
            )
            if mode != "LQR":
                raise RuntimeError("Live simulation unexpectedly left LQR control.")

            def held_derivative(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> NDArray[np.float64]:
                _ = time_s
                actuator = evaluate_actuator_dynamics(
                    augmented_state[6:9], command, self.config
                )
                dynamics = evaluate_dynamics(
                    augmented_state[:6],
                    actuator.actual_control,
                    self.vehicle,
                    self.config.gravity_m_s2,
                )
                return np.concatenate(
                    (dynamics.state_derivative, actuator.state_derivative)
                )

            integrated_times, integrated_states = _integrate_with_ground_contact(
                start_time_s,
                end_time_s,
                initial_augmented_state,
                np.array([end_time_s], dtype=float),
                held_derivative,
                self.vehicle,
                self.config,
            )
            next_augmented_state = integrated_states[
                int(np.searchsorted(integrated_times, end_time_s))
            ]
            next_state = next_augmented_state[:6].copy()
            next_actuator_state = next_augmented_state[6:9].copy()
            next_reference = evaluate_reference(
                self.config.reference_trajectory,
                end_time_s,
                self._reference_default,
            )
            next_control = evaluate_actuator_dynamics(
                next_actuator_state, command, self.config
            ).actual_control.copy()
            sample = ReplaySample(
                time_s=end_time_s,
                state=next_state,
                reference_state=next_reference.copy(),
                control_input=next_control,
                control_command=command.copy(),
                controller_mode=mode,
            )
            with self._state_lock:
                self._current_time_s = end_time_s
                self._current_state = next_state
                self._current_actuator_state = next_actuator_state
                self._current_command = command.copy()
                self._current_control = next_control
                self._current_reference = next_reference.copy()
                self._current_mode = mode
                self._replay_buffer.append(sample)
                self._record_graph_sample(sample)

    def _record_graph_sample(self, sample: ReplaySample) -> None:
        if self._graph_records is None:
            return
        if sample.time_s > self.graph_end_time_s + 1e-10:
            raise RuntimeError(
                "The graph collection crossed its 10-second boundary."
            )
        if abs(sample.time_s - self.graph_end_time_s) <= self.step_s * 1e-8:
            sample = ReplaySample(
                time_s=self.graph_end_time_s,
                state=sample.state,
                reference_state=sample.reference_state,
                control_input=sample.control_input,
                control_command=sample.control_command,
                controller_mode=sample.controller_mode,
            )
        self._graph_records.append(sample)
        if sample.time_s == self.graph_end_time_s:
            self._graph_result = self._make_graph_result(self._graph_records)
            self._graph_records = None

    @staticmethod
    def _make_graph_result(records: list[ReplaySample]) -> SimulationResult:
        return SimulationResult(
            time_s=np.asarray([sample.time_s for sample in records], dtype=float),
            state=np.vstack([sample.state for sample in records]),
            reference_state=np.vstack(
                [sample.reference_state for sample in records]
            ),
            control_input=np.vstack(
                [sample.control_input for sample in records]
            ),
            control_command=np.vstack(
                [sample.control_command for sample in records]
            ),
            controller_mode=np.asarray(
                [sample.controller_mode for sample in records], dtype="U4"
            ),
        )

    def _run_worker(self) -> None:
        deadline = monotonic() + self.step_s
        cpu_started = thread_time()
        try:
            while not self._stop_event.is_set():
                delay_s = deadline - monotonic()
                if delay_s > 0.0 and self._stop_event.wait(delay_s):
                    break
                lateness_s = max(0.0, monotonic() - deadline)
                self._maximum_lateness_s = max(
                    self._maximum_lateness_s, lateness_s
                )
                if lateness_s > self.step_s:
                    self._deadline_overrun_count += 1
                step_started = monotonic()
                self.step_once()
                step_duration_s = monotonic() - step_started
                self._maximum_step_duration_s = max(
                    self._maximum_step_duration_s, step_duration_s
                )
                self._worker_update_count += 1
                deadline += self.step_s
        except Exception as error:
            with self._state_lock:
                self._error = error
        finally:
            self._worker_cpu_s = thread_time() - cpu_started
            self._worker_end_wall_s = monotonic()
            self._stop_event.set()


@dataclass(frozen=True)
class _IntegrationEvent:
    callback: Callable[[float, NDArray[np.float64]], float]
    terminal: bool = True
    direction: float = -1.0

    def __call__(
        self, time_s: float, augmented_state: NDArray[np.float64]
    ) -> float:
        return self.callback(time_s, augmented_state)


def _default_reference(
    config: SimulationConfig,
) -> ReferenceState:
    if config.reference_trajectory is not None:
        return ReferenceState()
    if config.controller is not None:
        return ReferenceState(*np.asarray(config.controller.equilibrium_state))
    return ReferenceState(
        x_m=config.initial_position_world_m[0],
        z_m=config.initial_position_world_m[1],
        theta_rad=config.initial_angle_rad,
    )


def _state_error(
    state: NDArray[np.float64], reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    error = np.asarray(state - reference, dtype=float)
    error[4] = -wrapped_angle_error(reference[4], state[4])
    return error


def _control_at(
    augmented_state: NDArray[np.float64],
    reference_state: NDArray[np.float64],
    config: SimulationConfig,
) -> NDArray[np.float64]:
    state = augmented_state[:6]
    if config.controller is not None:
        controller_state = state
        if isinstance(config.controller, AugmentedLQRController):
            controller_state = build_augmented_state(
                state, augmented_state[6:9], config
            )
        command = np.asarray(
            config.controller.command(controller_state, reference_state), dtype=float
        )
    else:
        command = np.array(
            [config.thrust_magnitude_n, config.gimbal_angle_rad], dtype=float
        )
    command[0] = np.clip(
        command[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    return command


def _integrate_with_ground_contact(
    start_time_s: float,
    end_time_s: float,
    initial_augmented_state: NDArray[np.float64],
    output_times: NDArray[np.float64],
    free_derivative: Callable[
        [float, NDArray[np.float64]], NDArray[np.float64]
    ],
    vehicle: VehicleParameters,
    config: SimulationConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate airborne and constrained motion, applying inelastic contact."""
    output_times = np.unique(np.append(output_times, end_time_s))
    state = initial_augmented_state.copy()
    clearance_m, contact_offset = ground_contact_geometry(state[:6], vehicle)
    if clearance_m < 0.0:
        state[1] -= clearance_m
    clearance_m, contact_offset = ground_contact_geometry(state[:6], vehicle)
    normal_velocity_m_s = state[3] + contact_offset[0] * state[5]
    if clearance_m <= 1e-9 and normal_velocity_m_s < 0.0:
        impulse_ns = -normal_velocity_m_s / (
            1.0 / vehicle.mass_kg
            + contact_offset[0] ** 2 / vehicle.moment_of_inertia_kg_m2
        )
        state[3] += impulse_ns / vehicle.mass_kg
        state[5] += (
            contact_offset[0]
            * impulse_ns
            / vehicle.moment_of_inertia_kg_m2
        )

    free_initial_derivative = free_derivative(start_time_s, state)
    initial_reaction_n = ground_reaction_force_n(
        state[:6], free_initial_derivative[:6], vehicle
    )
    grounded = (
        clearance_m <= 1e-9
        and abs(state[3] + contact_offset[0] * state[5]) <= 1e-8
        and initial_reaction_n >= -1e-8
    )
    output = np.empty((output_times.size, state.size), dtype=float)
    output_cursor = 0
    current_time_s = start_time_s
    transitions = 0

    while current_time_s < end_time_s - 1e-12:
        if grounded:
            def interval_derivative(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> NDArray[np.float64]:
                free = free_derivative(time_s, augmented_state)
                reaction_n = ground_reaction_force_n(
                    augmented_state[:6], free[:6], vehicle
                )
                constrained = apply_ground_reaction(
                    free[:6], reaction_n, augmented_state[:6], vehicle
                )
                return np.concatenate((constrained, free[6:]))

            def reaction_event(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> float:
                free = free_derivative(time_s, augmented_state)
                return (
                    ground_reaction_force_n(
                        augmented_state[:6], free[:6], vehicle
                    )
                    + 1e-8
                )

            contact_event = _IntegrationEvent(reaction_event)
        else:
            def interval_derivative(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> NDArray[np.float64]:
                return free_derivative(time_s, augmented_state)

            def clearance_event(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> float:
                _ = time_s
                clearance_m, contact_offset = ground_contact_geometry(
                    augmented_state[:6], vehicle
                )
                normal_velocity_m_s = (
                    augmented_state[3]
                    + contact_offset[0] * augmented_state[5]
                )
                if (
                    clearance_m <= 1e-10
                    and normal_velocity_m_s >= -1e-10
                ):
                    return 1e-10
                return clearance_m

            contact_event = _IntegrationEvent(clearance_event)

        pending_times = output_times[
            (output_times > current_time_s + 1e-12)
            & (output_times <= end_time_s + 1e-12)
        ]
        evaluation_times = np.unique(
            np.append(pending_times, end_time_s)
        )
        solution = solve_ivp(
            interval_derivative,
            (current_time_s, end_time_s),
            state,
            t_eval=evaluation_times,
            events=contact_event,
            rtol=config.relative_tolerance,
            atol=config.absolute_tolerance,
        )
        if not solution.success:
            raise RuntimeError(f"Numerical integration failed: {solution.message}")
        event_time_s = (
            float(solution.t_events[0][0])
            if solution.t_events[0].size
            else None
        )
        if len(solution.t):
            solution_states = np.asarray(solution.y, dtype=float)
            for sample_time_s, sample_state in zip(
                solution.t, solution_states.T
            ):
                if (
                    event_time_s is not None
                    and abs(sample_time_s - event_time_s) <= 1e-10
                ):
                    continue
                if (
                    output_cursor < output_times.size
                    and abs(output_times[output_cursor] - sample_time_s) <= 1e-10
                ):
                    output[output_cursor] = sample_state
                    output_cursor += 1

        if solution.t_events[0].size == 0:
            state = solution.y[:, -1].copy()
            current_time_s = end_time_s
            break

        current_time_s = float(solution.t_events[0][0])
        state = solution.y_events[0][0].copy()
        if grounded:
            grounded = False
        else:
            clearance_m, contact_offset = ground_contact_geometry(
                state[:6], vehicle
            )
            state[1] -= clearance_m
            normal_velocity_m_s = (
                state[3] + contact_offset[0] * state[5]
            )
            if normal_velocity_m_s < 0.0:
                impulse_ns = -normal_velocity_m_s / (
                    1.0 / vehicle.mass_kg
                    + contact_offset[0] ** 2
                    / vehicle.moment_of_inertia_kg_m2
                )
                state[3] += impulse_ns / vehicle.mass_kg
                state[5] += (
                    contact_offset[0]
                    * impulse_ns
                    / vehicle.moment_of_inertia_kg_m2
                )
            free = free_derivative(current_time_s, state)
            reaction_n = ground_reaction_force_n(
                state[:6], free[:6], vehicle
            )
            grounded = reaction_n >= -1e-8

        while (
            output_cursor < output_times.size
            and abs(output_times[output_cursor] - current_time_s) <= 1e-10
        ):
            output[output_cursor] = state
            output_cursor += 1
        transitions += 1
        if transitions > 100:
            raise RuntimeError("Too many ground-contact transitions in one interval.")

    if output_cursor != output_times.size:
        raise RuntimeError("Ground-contact integration returned incomplete samples.")
    return output_times, output


def run_simulation(
    vehicle: VehicleParameters, config: SimulationConfig
) -> SimulationResult:
    """Integrate physical and actuator states with fixed or feedback commands."""
    if isinstance(config.controller, LQRController):
        if config.controller.vehicle_parameters != vehicle:
            raise ValueError("LQR controller was designed for different vehicle parameters.")
        if not np.isclose(config.controller.gravity_m_s2, config.gravity_m_s2):
            raise ValueError("LQR controller and simulation gravity must match.")
    if isinstance(config.controller, AugmentedLQRController):
        if config.controller.vehicle_parameters != vehicle:
            raise ValueError(
                "Actuator-aware LQR controller was designed for different vehicle parameters."
            )
        if not np.isclose(config.controller.gravity_m_s2, config.gravity_m_s2):
            raise ValueError("LQR controller and simulation gravity must match.")
        if actuator_configuration_signature(
            config.controller.actuator_config
        ) != actuator_configuration_signature(config):
            raise ValueError(
                "Actuator-aware LQR controller and simulation actuator settings must match."
            )
    if isinstance(config.controller, NonlinearMPCController):
        if config.controller.vehicle_parameters != vehicle:
            raise ValueError("NMPC controller was designed for different vehicle parameters.")
        if not np.isclose(config.controller.gravity_m_s2, config.gravity_m_s2):
            raise ValueError("NMPC controller and simulation gravity must match.")
        if actuator_configuration_signature(config.controller.actuator_config) != actuator_configuration_signature(config):
            raise ValueError("NMPC controller and simulation actuator settings must match.")
    if isinstance(config.controller, HybridNMPCController):
        nmpc = config.controller.nmpc
        if nmpc.vehicle_parameters != vehicle:
            raise ValueError("Hybrid NMPC controller was designed for different vehicle parameters.")
        if not np.isclose(nmpc.gravity_m_s2, config.gravity_m_s2):
            raise ValueError("Hybrid NMPC controller and simulation gravity must match.")
        if actuator_configuration_signature(nmpc.actuator_config) != actuator_configuration_signature(config):
            raise ValueError("Hybrid NMPC controller and simulation actuator settings must match.")
        if config.controller.lqr.vehicle_parameters != vehicle:
            raise ValueError("Hybrid LQR controller was designed for different vehicle parameters.")
        if not np.isclose(config.controller.lqr.gravity_m_s2, config.gravity_m_s2):
            raise ValueError("Hybrid LQR controller and simulation gravity must match.")

    sample_count = int(np.floor(config.duration_s / config.output_step_s))
    sample_times = config.output_step_s * np.arange(sample_count + 1, dtype=float)
    if sample_times[-1] < config.duration_s:
        sample_times = np.append(sample_times, config.duration_s)
    else:
        sample_times[-1] = config.duration_s

    reference_default = _default_reference(config)
    initial_state = np.array(
        [
            *config.initial_position_world_m,
            *config.initial_velocity_world_m_s,
            config.initial_angle_rad,
            config.initial_angular_velocity_rad_s,
        ],
        dtype=float,
    )
    initial_clearance_m, _ = ground_contact_geometry(initial_state, vehicle)
    if initial_clearance_m < 0.0:
        initial_state[1] -= initial_clearance_m
    initial_actuators = np.array(
        [
            np.clip(
                config.thrust_magnitude_n,
                config.minimum_thrust_n,
                config.maximum_thrust_n,
            ),
            0.0,
            0.0,
        ],
        dtype=float,
    )
    initial_augmented_state = np.concatenate((initial_state, initial_actuators))

    def derivative(
        time_s: float, augmented_state: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        reference = evaluate_reference(
            config.reference_trajectory, time_s, reference_default
        )
        command = _control_at(augmented_state, reference, config)
        actuator_evaluation = evaluate_actuator_dynamics(
            augmented_state[6:9], command, config
        )
        dynamics = evaluate_dynamics(
            augmented_state[:6],
            actuator_evaluation.actual_control,
            vehicle,
            config.gravity_m_s2,
        )
        return np.concatenate(
            (dynamics.state_derivative, actuator_evaluation.state_derivative)
        )

    sampled_commands: NDArray[np.float64] | None = None
    sampled_modes: NDArray[np.str_] | None = None
    if isinstance(
        config.controller, (NonlinearMPCController, HybridNMPCController)
    ):
        # NMPC is evaluated at a fixed control period and held between updates.
        # This preserves its sampled-data design and avoids optimizing at every
        # internal adaptive ODE solver stage.
        augmented_history = np.empty((sample_times.size, 9), dtype=float)
        sampled_commands = np.empty((sample_times.size, 2), dtype=float)
        augmented_history[0] = initial_augmented_state
        current_state = initial_augmented_state.copy()
        sample_cursor = 1
        current_time = 0.0
        sampled_modes = np.empty(sample_times.size, dtype="U4")
        first_reference = evaluate_reference(
            config.reference_trajectory, 0.0, reference_default
        )
        first_augmented_state = build_augmented_state(
            current_state[:6], current_state[6:9], config
        )
        if isinstance(config.controller, HybridNMPCController):
            sampled_commands[0], sampled_modes[0] = config.controller.update(
                0.0, first_augmented_state, first_reference
            )
        else:
            sampled_commands[0] = config.controller.command(
                first_augmented_state, first_reference
            )
            sampled_modes[0] = "NMPC"
        while current_time < config.duration_s - 1e-12:
            control_period_s = config.controller.control_period_s
            if (
                isinstance(config.controller, HybridNMPCController)
                and config.controller.active_controller == "LQR"
            ):
                control_period_s = config.controller.lqr_control_period_s
            end_time = min(
                current_time + control_period_s,
                config.duration_s,
            )
            if current_time == 0.0:
                held_command = sampled_commands[0].copy()
                held_mode = sampled_modes[0]
            else:
                reference = evaluate_reference(
                    config.reference_trajectory, current_time, reference_default
                )
                augmented_state = build_augmented_state(
                    current_state[:6], current_state[6:9], config
                )
                if isinstance(config.controller, HybridNMPCController):
                    held_command, held_mode = config.controller.update(
                        current_time, augmented_state, reference
                    )
                else:
                    held_command = config.controller.command(
                        augmented_state, reference
                    )
                    held_mode = "NMPC"

            def held_derivative(
                time_s: float, augmented_state: NDArray[np.float64]
            ) -> NDArray[np.float64]:
                _ = time_s
                actuator_evaluation = evaluate_actuator_dynamics(
                    augmented_state[6:9], held_command, config
                )
                dynamics = evaluate_dynamics(
                    augmented_state[:6],
                    actuator_evaluation.actual_control,
                    vehicle,
                    config.gravity_m_s2,
                )
                return np.concatenate(
                    (dynamics.state_derivative, actuator_evaluation.state_derivative)
                )

            first_sample = np.searchsorted(
                sample_times, current_time + 1e-12, side="right"
            )
            end_sample = np.searchsorted(
                sample_times, end_time + 1e-12, side="right"
            )
            interval_samples = sample_times[first_sample:end_sample]
            if interval_samples.size and interval_samples[-1] > end_time:
                # Align floating-point-near control and output boundaries so
                # solve_ivp never receives a t_eval value just past t_span.
                end_time = float(interval_samples[-1])
            integrated_times, integrated_states = _integrate_with_ground_contact(
                current_time,
                end_time,
                current_state,
                interval_samples,
                held_derivative,
                vehicle,
                config,
            )
            current_state = integrated_states[-1].copy()
            for sample_time in interval_samples:
                state_index = int(np.searchsorted(integrated_times, sample_time))
                augmented_history[sample_cursor] = integrated_states[state_index]
                sampled_commands[sample_cursor] = held_command
                sampled_modes[sample_cursor] = held_mode
                sample_cursor += 1
            current_time = end_time
        if sample_cursor != sample_times.size:
            raise RuntimeError("NMPC integration returned an incomplete sampled history.")
        solution_t = sample_times
        solution_y = augmented_history.T
    else:
        integrated_times, integrated_states = _integrate_with_ground_contact(
            0.0,
            config.duration_s,
            initial_augmented_state,
            sample_times[1:],
            derivative,
            vehicle,
            config,
        )
        solution_t = np.concatenate(([0.0], integrated_times))
        solution_y = np.column_stack(
            (initial_augmented_state, integrated_states.T)
        )

    states = solution_y[:6].T
    reference_states = np.vstack(
        [
            evaluate_reference(
                config.reference_trajectory, float(time_s), reference_default
            )
            for time_s in solution_t
        ]
    )
    errors = np.vstack(
        [_state_error(state, reference) for state, reference in zip(states, reference_states)]
    )
    commands = sampled_commands
    if commands is None:
        commands = np.vstack(
            [
                _control_at(
                    solution_y[:, index],
                    reference_states[index],
                    config,
                )
                for index in range(solution_t.size)
            ]
        )
    actuator_evaluations = [
        evaluate_actuator_dynamics(
            solution_y[6:9, index], commands[index], config
        )
        for index in range(solution_t.size)
    ]
    controls = np.vstack(
        [
            evaluation.actual_control for evaluation in actuator_evaluations
        ]
    )

    if isinstance(
        config.controller,
        (
            LQRController,
            AugmentedLQRController,
            NonlinearMPCController,
            HybridNMPCController,
        ),
    ):
        nominal_control = config.controller.equilibrium_input
        diagnostics = config.controller.analysis
    else:
        nominal_control = np.array([vehicle.mass_kg * config.gravity_m_s2, 0.0])
        diagnostics = None
    deviations = controls - nominal_control
    dynamics = [
        evaluate_dynamics(state, control, vehicle, config.gravity_m_s2)
        for state, control in zip(states, controls)
    ]
    net_forces = np.vstack(
        [evaluation.net_force_world_n for evaluation in dynamics]
    )
    net_torques = np.array(
        [evaluation.net_torque_nm for evaluation in dynamics], dtype=float
    )
    for index, (state, evaluation) in enumerate(zip(states, dynamics)):
        clearance_m, contact_offset = ground_contact_geometry(state, vehicle)
        normal_velocity_m_s = state[3] + contact_offset[0] * state[5]
        if abs(clearance_m) <= 1e-7 and abs(normal_velocity_m_s) <= 1e-6:
            reaction_n = ground_reaction_force_n(
                state, evaluation.state_derivative, vehicle
            )
            if reaction_n > 0.0:
                net_forces[index, 1] += reaction_n
                force_offset = ground_force_contact_offset(
                    state, evaluation.state_derivative, vehicle
                )
                net_torques[index] += force_offset[0] * reaction_n

    return SimulationResult(
        time_s=solution_t,
        state=states,
        reference_state=reference_states,
        state_error=errors,
        control_input=controls,
        control_command=commands,
        control_deviation=deviations,
        thrust_magnitude_n=controls[:, 0].copy(),
        gimbal_command_rad=commands[:, 1].copy(),
        net_force_world_n=net_forces,
        net_torque_nm=net_torques,
        diagnostics=diagnostics,
        actuator_state=solution_y[6:9].T.copy(),
        controller_mode=sampled_modes,
    )
