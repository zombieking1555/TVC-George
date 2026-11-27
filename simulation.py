"""Numerical integration, controller selection, and sampled simulation data."""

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
from parameters import SimulationConfig, VehicleParameters
from physics import evaluate_dynamics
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

    solution = solve_ivp(
        derivative,
        (0.0, config.duration_s),
        initial_augmented_state,
        t_eval=sample_times,
        rtol=config.relative_tolerance,
        atol=config.absolute_tolerance,
    )
    if not solution.success:
        raise RuntimeError(f"Numerical integration failed: {solution.message}")
    if solution.y.shape != (9, sample_times.size):
        raise RuntimeError("Numerical integration returned an incomplete state history.")

    states = solution.y[:6].T
    reference_states = np.vstack(
        [
            evaluate_reference(
                config.reference_trajectory, float(time_s), reference_default
            )
            for time_s in solution.t
        ]
    )
    errors = np.vstack(
        [_state_error(state, reference) for state, reference in zip(states, reference_states)]
    )
    commands = np.vstack(
        [
            _control_at(
                solution.y[:, index],
                reference_states[index],
                config,
            )
            for index in range(solution.t.size)
        ]
    )
    actuator_evaluations = [
        evaluate_actuator_dynamics(
            solution.y[6:9, index], commands[index], config
        )
        for index in range(solution.t.size)
    ]
    controls = np.vstack(
        [
            evaluation.actual_control for evaluation in actuator_evaluations
        ]
    )

    if isinstance(config.controller, (LQRController, AugmentedLQRController)):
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

    return SimulationResult(
        time_s=solution.t,
        state=states,
        reference_state=reference_states,
        state_error=errors,
        control_input=controls,
        control_command=commands,
        control_deviation=deviations,
        thrust_magnitude_n=controls[:, 0].copy(),
        gimbal_command_rad=commands[:, 1].copy(),
        net_force_world_n=np.vstack(
            [evaluation.net_force_world_n for evaluation in dynamics]
        ),
        net_torque_nm=np.array(
            [evaluation.net_torque_nm for evaluation in dynamics], dtype=float
        ),
        diagnostics=diagnostics,
        actuator_state=solution.y[6:9].T.copy(),
    )
