"""Numerical integration, controller selection, and sampled simulation data."""

from collections.abc import Callable
from dataclasses import dataclass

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
    if isinstance(config.controller, NonlinearMPCController):
        # NMPC is evaluated at a fixed control period and held between updates.
        # This preserves its sampled-data design and avoids optimizing at every
        # internal adaptive ODE solver stage.
        augmented_history = np.empty((sample_times.size, 9), dtype=float)
        sampled_commands = np.empty((sample_times.size, 2), dtype=float)
        augmented_history[0] = initial_augmented_state
        current_state = initial_augmented_state.copy()
        sample_cursor = 1
        current_time = 0.0
        sampled_commands[0] = config.controller.command(
            build_augmented_state(current_state[:6], current_state[6:9], config),
            evaluate_reference(config.reference_trajectory, 0.0, reference_default),
        )
        while current_time < config.duration_s - 1e-12:
            end_time = min(
                current_time + config.controller.control_period_s,
                config.duration_s,
            )
            if current_time == 0.0:
                held_command = sampled_commands[0].copy()
            else:
                reference = evaluate_reference(
                    config.reference_trajectory, current_time, reference_default
                )
                held_command = config.controller.command(
                    build_augmented_state(
                        current_state[:6], current_state[6:9], config
                    ),
                    reference,
                )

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
        (LQRController, AugmentedLQRController, NonlinearMPCController),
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
    )
