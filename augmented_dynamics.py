"""Controller-independent physical and actuator state-space dynamics."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from actuators import (
    actuator_state_names,
    evaluate_actuator_dynamics,
    unpack_augmented_state,
)
from control_analysis import LinearizationResult, linearize_system
from parameters import SimulationConfig, VehicleParameters
from physics import evaluate_dynamics


def evaluate_augmented_dynamics(
    augmented_state: ArrayLike,
    command: ArrayLike,
    vehicle: VehicleParameters,
    config: SimulationConfig,
) -> NDArray[np.float64]:
    """Return xdot for [physical state, dynamic actuators] and [T, alpha] command."""
    state = np.asarray(augmented_state, dtype=float)
    desired = np.asarray(command, dtype=float)
    names = actuator_state_names(config)
    if state.shape != (6 + len(names),) or not np.all(np.isfinite(state)):
        raise ValueError(
            f"augmented_state must contain {6 + len(names)} finite values."
        )
    if desired.shape != (2,) or not np.all(np.isfinite(desired)):
        raise ValueError("command must contain finite [thrust, gimbal] values.")

    physical_state, actuator_state = unpack_augmented_state(state, config)
    actuator_evaluation = evaluate_actuator_dynamics(
        actuator_state, desired, config
    )
    physical_derivative = evaluate_dynamics(
        physical_state,
        actuator_evaluation.actual_control,
        vehicle,
        config.gravity_m_s2,
    ).state_derivative
    rates = {
        "thrust": actuator_evaluation.state_derivative[0],
        "gimbal_angle": actuator_evaluation.state_derivative[1],
        "gimbal_rate": actuator_evaluation.state_derivative[2],
    }
    return np.concatenate(
        (physical_derivative, np.array([rates[name] for name in names]))
    )


def linearize_augmented_dynamics(
    vehicle: VehicleParameters,
    operating_state: ArrayLike,
    operating_command: ArrayLike,
    config: SimulationConfig,
    equilibrium_tolerance: float = 1e-8,
    input_bounds: tuple[ArrayLike, ArrayLike] | None = None,
) -> LinearizationResult:
    """Linearize the actual actuator-aware dynamics around an operating point."""
    state = np.asarray(operating_state, dtype=float)
    command = np.asarray(operating_command, dtype=float)
    names = actuator_state_names(config)
    expected_dimension = 6 + len(names)
    if state.shape != (expected_dimension,):
        raise ValueError(
            f"operating_state must contain {expected_dimension} values."
        )
    if command.shape != (2,):
        raise ValueError("operating_command must contain [thrust, gimbal].")

    lower_state = np.full(expected_dimension, -np.inf)
    upper_state = np.full(expected_dimension, np.inf)
    lower_command = np.array([config.minimum_thrust_n, -np.inf])
    upper_command = np.array([config.maximum_thrust_n, np.inf])
    if input_bounds is not None:
        command_lower = np.asarray(input_bounds[0], dtype=float)
        command_upper = np.asarray(input_bounds[1], dtype=float)
        if (
            command_lower.shape != (2,)
            or command_upper.shape != (2,)
            or np.any(np.isnan(command_lower))
            or np.any(np.isnan(command_upper))
            or np.any(command_lower > command_upper)
        ):
            raise ValueError("input_bounds must be ordered bounds for both commands.")
        lower_command = np.maximum(lower_command, command_lower)
        upper_command = np.minimum(upper_command, command_upper)
        if np.any(lower_command > upper_command):
            raise ValueError("input_bounds do not overlap actuator command limits.")
    for index, name in enumerate(names, start=6):
        if name == "thrust":
            lower_state[index] = config.minimum_thrust_n
            upper_state[index] = config.maximum_thrust_n

    return linearize_system(
        lambda state_value, input_value: evaluate_augmented_dynamics(
            state_value, input_value, vehicle, config
        ),
        state,
        command,
        state_bounds=(lower_state, upper_state),
        input_bounds=(lower_command, upper_command),
        equilibrium_tolerance=equilibrium_tolerance,
    )
