"""Shared actuator dynamics used by simulation and control analysis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from parameters import ActuatorParameters3D, SimulationConfig


@dataclass(frozen=True)
class ActuatorEvaluation:
    actual_control: NDArray[np.float64]
    state_derivative: NDArray[np.float64]


@dataclass(frozen=True)
class ActuatorEvaluation3D:
    actual_control: NDArray[np.float64]
    state_derivative: NDArray[np.float64]


def evaluate_actuator_dynamics_3d(
    actuator_state: ArrayLike,
    command: ArrayLike,
    config: ActuatorParameters3D,
) -> ActuatorEvaluation3D:
    """Evaluate one thrust and two first-order gimbal actuators.

    The actuator state and command orders are [thrust, gimbal_1, gimbal_2].
    Gimbal travel and slew rate are bounded; lag dynamics are smooth near hover.
    """
    state = np.asarray(actuator_state, dtype=float)
    desired = np.asarray(command, dtype=float)
    if state.shape != (3,) or not np.all(np.isfinite(state)):
        raise ValueError("actuator_state must contain three finite values.")
    if desired.shape != (3,) or not np.all(np.isfinite(desired)):
        raise ValueError("command must contain finite thrust and two gimbal targets.")

    lower_gimbal = np.asarray(config.minimum_gimbal_angle_rad, dtype=float)
    upper_gimbal = np.asarray(config.maximum_gimbal_angle_rad, dtype=float)
    target = desired.copy()
    target[0] = np.clip(
        target[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    target[1:3] = np.clip(target[1:3], lower_gimbal, upper_gimbal)

    actual = state.copy()
    actual[0] = np.clip(
        actual[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    actual[1:3] = np.clip(actual[1:3], lower_gimbal, upper_gimbal)

    thrust_rate = (
        target[0] - actual[0]
    ) / config.thrust_response_lag_s
    gimbal_rates = (
        target[1:3] - actual[1:3]
    ) / np.asarray(config.gimbal_response_lag_s, dtype=float)
    maximum_rates = np.asarray(
        config.maximum_gimbal_angular_velocity_rad_s, dtype=float
    )
    gimbal_rates = np.clip(gimbal_rates, -maximum_rates, maximum_rates)
    at_lower_stop = (actual[1:3] <= lower_gimbal) & (gimbal_rates < 0.0)
    at_upper_stop = (actual[1:3] >= upper_gimbal) & (gimbal_rates > 0.0)
    gimbal_rates[at_lower_stop | at_upper_stop] = 0.0

    return ActuatorEvaluation3D(
        actual_control=actual,
        state_derivative=np.array([thrust_rate, *gimbal_rates], dtype=float),
    )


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
        config.gimbal_position_resolution_rad,
        config.gimbal_deadband_rad,
        config.minimum_gimbal_angle_rad,
        config.maximum_gimbal_angle_rad,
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
    desired[1] = np.clip(
        desired[1],
        config.minimum_gimbal_angle_rad,
        config.maximum_gimbal_angle_rad,
    )
    if config.gimbal_deadband_rad > 0.0 and abs(desired[1]) < config.gimbal_deadband_rad:
        desired[1] = 0.0
    if config.gimbal_position_resolution_rad > 0.0:
        desired[1] = (
            np.round(desired[1] / config.gimbal_position_resolution_rad)
            * config.gimbal_position_resolution_rad
        )
        desired[1] = np.clip(
            desired[1],
            config.minimum_gimbal_angle_rad,
            config.maximum_gimbal_angle_rad,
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
        gimbal = float(
            np.clip(
                gimbal_state,
                config.minimum_gimbal_angle_rad,
                config.maximum_gimbal_angle_rad,
            )
        )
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
            if (
                gimbal <= config.minimum_gimbal_angle_rad
                and gimbal_rate < 0.0
            ) or (
                gimbal >= config.maximum_gimbal_angle_rad
                and gimbal_rate > 0.0
            ):
                gimbal_rate = 0.0
            direction_to_target = np.sign(gimbal_error)
            velocity_toward_target = gimbal_rate * direction_to_target
            braking_acceleration = (
                config.maximum_gimbal_angular_acceleration_rad_s2
            )
            stopping_speed = np.sqrt(
                2.0 * braking_acceleration * abs(gimbal_error)
            )
            lag_compensated_stopping_speed = (
                np.sqrt(
                    (braking_acceleration * config.gimbal_actuator_lag_s) ** 2
                    + 2.0 * braking_acceleration * abs(gimbal_error)
                )
                - braking_acceleration * config.gimbal_actuator_lag_s
            )
            # Cap the requested rate by the speed from which the actuator can
            # stop inside the remaining angle. This gives the integrator a
            # continuous target through the braking transition instead of a
            # bang-bang acceleration switch at the stopping boundary.
            if abs(requested_rate) > stopping_speed:
                requested_rate = direction_to_target * stopping_speed
            tracking_acceleration = (
                0.0
                if config.gimbal_actuator_lag_s == 0.0
                else (requested_rate - gimbal_rate)
                / config.gimbal_actuator_lag_s
            )
            if config.maximum_gimbal_angular_acceleration_rad_s2 == 0.0:
                gimbal_acceleration = 0.0
            elif config.gimbal_actuator_lag_s == 0.0:
                gimbal_acceleration = np.sign(
                    requested_rate - gimbal_rate
                ) * config.maximum_gimbal_angular_acceleration_rad_s2
            else:
                brake_blend = float(
                    np.clip(
                        (
                            velocity_toward_target
                            - lag_compensated_stopping_speed
                        )
                        / max(
                            0.25
                            * config.maximum_gimbal_angular_acceleration_rad_s2
                            * config.gimbal_actuator_lag_s,
                            1e-12,
                        ),
                        0.0,
                        1.0,
                    )
                )
                braking_acceleration_command = (
                    -direction_to_target
                    * config.maximum_gimbal_angular_acceleration_rad_s2
                )
                gimbal_acceleration = (
                    (1.0 - brake_blend) * tracking_acceleration
                    + brake_blend * braking_acceleration_command
                )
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
