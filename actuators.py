"""Shared actuator dynamics used by simulation and control analysis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from parameters import SimulationConfig


@dataclass(frozen=True)
class ActuatorEvaluation:
    actual_control: NDArray[np.float64]
    state_derivative: NDArray[np.float64]


def actuator_state_names(config: SimulationConfig) -> tuple[str, ...]:
    """Return dynamic actuator state names after the six physical states."""
    names = []
    if config.thrust_response_lag_s > 0.0:
        names.append("thrust")
    gimbal_is_dynamic = (
        config.gimbal_actuator_lag_s > 0.0
        or np.isfinite(config.maximum_gimbal_angular_velocity_rad_s)
        or np.isfinite(config.maximum_gimbal_angular_acceleration_rad_s2)
    )
    if gimbal_is_dynamic:
        names.append("gimbal_angle")
    if np.isfinite(config.maximum_gimbal_angular_acceleration_rad_s2):
        names.append("gimbal_rate")
    return tuple(names)


def actuator_configuration_signature(config: SimulationConfig) -> tuple[float, ...]:
    """Settings that determine the actuator model and its state ordering."""
    return (
        config.minimum_thrust_n,
        config.maximum_thrust_n,
        config.thrust_response_lag_s,
        config.gimbal_actuator_lag_s,
        config.maximum_gimbal_angular_velocity_rad_s,
        config.maximum_gimbal_angular_acceleration_rad_s2,
    )


def build_augmented_state(
    physical_state: ArrayLike,
    actuator_state: ArrayLike,
    config: SimulationConfig,
) -> NDArray[np.float64]:
    """Build [physical state, dynamic actuators] from [T, alpha, alpha_dot]."""
    physical = np.asarray(physical_state, dtype=float)
    actuators = np.asarray(actuator_state, dtype=float)
    if physical.shape != (6,) or not np.all(np.isfinite(physical)):
        raise ValueError("physical_state must contain six finite values.")
    if actuators.shape != (3,) or not np.all(np.isfinite(actuators)):
        raise ValueError(
            "actuator_state must contain finite [thrust, gimbal, gimbal_rate] values."
        )
    values = {
        "thrust": actuators[0],
        "gimbal_angle": actuators[1],
        "gimbal_rate": actuators[2],
    }
    return np.concatenate(
        (physical, np.array([values[name] for name in actuator_state_names(config)]))
    )


def unpack_augmented_state(
    augmented_state: NDArray[np.float64],
    config: SimulationConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return physical state and simulation-compatible [T, alpha, alpha_dot]."""
    state = np.asarray(augmented_state, dtype=float)
    names = actuator_state_names(config)
    if state.shape != (6 + len(names),) or not np.all(np.isfinite(state)):
        raise ValueError(
            f"augmented_state must contain {6 + len(names)} finite values."
        )
    actuator_state = np.zeros(3, dtype=float)
    for index, name in enumerate(names, start=6):
        actuator_state[{"thrust": 0, "gimbal_angle": 1, "gimbal_rate": 2}[name]] = (
            state[index]
        )
    return state[:6].copy(), actuator_state


def evaluate_actuator_dynamics(
    actuator_state: NDArray[np.float64],
    command: NDArray[np.float64],
    config: SimulationConfig,
) -> ActuatorEvaluation:
    """Evaluate actual [thrust, gimbal] and rates from actuator states/commands."""
    state = np.asarray(actuator_state, dtype=float)
    desired = np.asarray(command, dtype=float)
    if state.shape != (3,) or not np.all(np.isfinite(state)):
        raise ValueError(
            "actuator_state must contain finite [thrust, gimbal, gimbal_rate] values."
        )
    if desired.shape != (2,) or not np.all(np.isfinite(desired)):
        raise ValueError("command must contain finite [thrust, gimbal] values.")

    desired = desired.copy()
    desired[0] = np.clip(
        desired[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    thrust_state, gimbal_state, gimbal_velocity_state = state
    thrust = (
        desired[0]
        if config.thrust_response_lag_s == 0.0
        else float(
            np.clip(
                thrust_state,
                config.minimum_thrust_n,
                config.maximum_thrust_n,
            )
        )
    )
    thrust_rate = (
        0.0
        if config.thrust_response_lag_s == 0.0
        else (desired[0] - thrust) / config.thrust_response_lag_s
    )

    if (
        config.gimbal_actuator_lag_s == 0.0
        and np.isinf(config.maximum_gimbal_angular_velocity_rad_s)
        and np.isinf(config.maximum_gimbal_angular_acceleration_rad_s2)
    ):
        gimbal = desired[1]
        gimbal_rate = 0.0
        gimbal_acceleration = 0.0
    else:
        gimbal = gimbal_state
        gimbal_error = desired[1] - gimbal
        if config.gimbal_actuator_lag_s == 0.0:
            if np.isfinite(config.maximum_gimbal_angular_velocity_rad_s):
                requested_rate = (
                    np.sign(gimbal_error)
                    * config.maximum_gimbal_angular_velocity_rad_s
                )
            else:
                requested_rate = np.sign(gimbal_error) * np.sqrt(
                    2.0
                    * config.maximum_gimbal_angular_acceleration_rad_s2
                    * abs(gimbal_error)
                )
        else:
            requested_rate = gimbal_error / config.gimbal_actuator_lag_s

        requested_rate = float(
            np.clip(
                requested_rate,
                -config.maximum_gimbal_angular_velocity_rad_s,
                config.maximum_gimbal_angular_velocity_rad_s,
            )
        )
        if np.isinf(config.maximum_gimbal_angular_acceleration_rad_s2):
            gimbal_rate = requested_rate
            gimbal_acceleration = 0.0
        else:
            gimbal_rate = float(
                np.clip(
                    gimbal_velocity_state,
                    -config.maximum_gimbal_angular_velocity_rad_s,
                    config.maximum_gimbal_angular_velocity_rad_s,
                )
            )
            direction_to_target = np.sign(gimbal_error)
            velocity_toward_target = gimbal_rate * direction_to_target
            stopping_speed = np.sqrt(
                2.0
                * config.maximum_gimbal_angular_acceleration_rad_s2
                * abs(gimbal_error)
            )
            if config.maximum_gimbal_angular_acceleration_rad_s2 == 0.0:
                gimbal_acceleration = 0.0
            elif config.gimbal_actuator_lag_s == 0.0:
                if velocity_toward_target > stopping_speed:
                    gimbal_acceleration = (
                        -direction_to_target
                        * config.maximum_gimbal_angular_acceleration_rad_s2
                    )
                else:
                    gimbal_acceleration = (
                        np.sign(requested_rate - gimbal_rate)
                        * config.maximum_gimbal_angular_acceleration_rad_s2
                    )
            else:
                gimbal_acceleration = (
                    requested_rate - gimbal_rate
                ) / config.gimbal_actuator_lag_s
            gimbal_acceleration = float(
                np.clip(
                    gimbal_acceleration,
                    -config.maximum_gimbal_angular_acceleration_rad_s2,
                    config.maximum_gimbal_angular_acceleration_rad_s2,
                )
            )

    return ActuatorEvaluation(
        actual_control=np.array([thrust, gimbal], dtype=float),
        state_derivative=np.array(
            [thrust_rate, gimbal_rate, gimbal_acceleration], dtype=float
        ),
    )
