"""3D actuator dynamics used by simulation and control analysis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from parameters import ActuatorParameters3D


@dataclass(frozen=True)
class ActuatorEvaluation3D:
    actual_control: NDArray[np.float64]
    delivered_command: NDArray[np.float64]
    state_derivative: NDArray[np.float64]


def normalize_actuator_state_3d(actuator_state: ArrayLike) -> NDArray[np.float64]:
    """Return [thrust, two angles, two rates], accepting legacy three-state input."""
    state = np.asarray(actuator_state, dtype=float)
    if state.shape not in ((3,), (5,)) or not np.all(np.isfinite(state)):
        raise ValueError(
            "actuator_state must contain three or five finite actuator values."
        )
    if state.shape == (3,):
        state = np.concatenate((state, np.zeros(2, dtype=float)))
    return state.copy()


def constrain_actuator_state_3d(
    actuator_state: ArrayLike, config: ActuatorParameters3D
) -> NDArray[np.float64]:
    """Project integrated actuator states onto travel, rate, and thrust bounds."""
    state = normalize_actuator_state_3d(actuator_state)
    state[0] = np.clip(state[0], config.minimum_thrust_n, config.maximum_thrust_n)
    lower = np.asarray(config.minimum_gimbal_angle_rad, dtype=float)
    upper = np.asarray(config.maximum_gimbal_angle_rad, dtype=float)
    maximum_rates = np.asarray(
        config.maximum_gimbal_angular_velocity_rad_s, dtype=float
    )
    state[1:3] = np.clip(state[1:3], lower, upper)
    state[3:5] = np.clip(state[3:5], -maximum_rates, maximum_rates)
    at_lower_stop = (state[1:3] <= lower) & (state[3:5] < 0.0)
    at_upper_stop = (state[1:3] >= upper) & (state[3:5] > 0.0)
    state[3:5][at_lower_stop | at_upper_stop] = 0.0
    return state


def evaluate_actuator_dynamics_3d(
    actuator_state: ArrayLike,
    command: ArrayLike,
    config: ActuatorParameters3D,
    *,
    apply_command_imperfections: bool = True,
) -> ActuatorEvaluation3D:
    """Evaluate one thrust and two acceleration- and rate-limited gimbals.

    State order is [thrust, gimbal_1, gimbal_2, rate_1, rate_2]; command order
    is [thrust, gimbal_1, gimbal_2]. The controller model can disable command
    quantization/deadband while retaining the same continuous actuator physics.
    """
    state = normalize_actuator_state_3d(actuator_state)
    desired = np.asarray(command, dtype=float)
    if desired.shape != (3,) or not np.all(np.isfinite(desired)):
        raise ValueError("command must contain finite thrust and two gimbal targets.")

    lower_gimbal = np.asarray(config.minimum_gimbal_angle_rad, dtype=float)
    upper_gimbal = np.asarray(config.maximum_gimbal_angle_rad, dtype=float)
    target = desired.copy()
    target[0] = np.clip(
        target[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    target[1:3] = np.clip(target[1:3], lower_gimbal, upper_gimbal)
    if apply_command_imperfections:
        deadband = np.asarray(config.gimbal_deadband_rad, dtype=float)
        resolution = np.asarray(
            config.gimbal_position_resolution_rad, dtype=float
        )
        target[1:3][np.abs(target[1:3]) < deadband] = 0.0
        quantized = resolution > 0.0
        target[1:3][quantized] = (
            np.round(target[1:3][quantized] / resolution[quantized])
            * resolution[quantized]
        )
        target[1:3] = np.clip(
            target[1:3], lower_gimbal, upper_gimbal
        )

    actual = state.copy()
    actual[0] = np.clip(
        actual[0], config.minimum_thrust_n, config.maximum_thrust_n
    )
    actual[1:3] = np.clip(actual[1:3], lower_gimbal, upper_gimbal)

    thrust_rate = (
        target[0] - actual[0]
    ) / config.thrust_response_lag_s
    gimbal_rates = np.clip(
        actual[3:5],
        -np.asarray(config.maximum_gimbal_angular_velocity_rad_s, dtype=float),
        np.asarray(config.maximum_gimbal_angular_velocity_rad_s, dtype=float),
    )
    maximum_rates = np.asarray(
        config.maximum_gimbal_angular_velocity_rad_s, dtype=float
    )
    at_lower_stop = (actual[1:3] <= lower_gimbal) & (gimbal_rates < 0.0)
    at_upper_stop = (actual[1:3] >= upper_gimbal) & (gimbal_rates > 0.0)
    gimbal_rates[at_lower_stop | at_upper_stop] = 0.0
    errors = target[1:3] - actual[1:3]
    lags = np.asarray(config.gimbal_response_lag_s, dtype=float)
    maximum_accelerations = np.asarray(
        config.maximum_gimbal_angular_acceleration_rad_s2, dtype=float
    )
    gimbal_accelerations = np.zeros(2, dtype=float)
    for axis in range(2):
        error = float(errors[axis])
        rate = float(gimbal_rates[axis])
        lag = float(lags[axis])
        acceleration_limit = float(maximum_accelerations[axis])
        direction = float(np.sign(error))
        requested_rate = float(
            np.clip(error / lag, -maximum_rates[axis], maximum_rates[axis])
        )
        if np.isfinite(acceleration_limit):
            stopping_speed = np.sqrt(
                2.0 * acceleration_limit * abs(error)
            )
            requested_rate = float(
                np.clip(
                    requested_rate,
                    -stopping_speed,
                    stopping_speed,
                )
            )
            if acceleration_limit == 0.0:
                acceleration = 0.0
            else:
                lag_compensated_stopping_speed = (
                    np.sqrt(
                        (acceleration_limit * lag) ** 2
                        + 2.0 * acceleration_limit * abs(error)
                    )
                    - acceleration_limit * lag
                )
                velocity_toward_target = rate * direction
                tracking_acceleration = (requested_rate - rate) / lag
                brake_blend = float(
                    np.clip(
                        (
                            velocity_toward_target
                            - lag_compensated_stopping_speed
                        )
                        / max(0.25 * acceleration_limit * lag, 1e-12),
                        0.0,
                        1.0,
                    )
                )
                acceleration = (
                    (1.0 - brake_blend) * tracking_acceleration
                    - brake_blend * direction * acceleration_limit
                )
        else:
            acceleration = (requested_rate - rate) / lag

        acceleration = float(
            np.clip(acceleration, -acceleration_limit, acceleration_limit)
        )
        if (
            actual[axis + 1] <= lower_gimbal[axis]
            and acceleration < 0.0
        ) or (
            actual[axis + 1] >= upper_gimbal[axis]
            and acceleration > 0.0
        ):
            acceleration = 0.0
        if abs(rate) >= maximum_rates[axis] and rate * acceleration > 0.0:
            acceleration = 0.0
        gimbal_accelerations[axis] = acceleration

    return ActuatorEvaluation3D(
        actual_control=actual[:3].copy(),
        delivered_command=target,
        state_derivative=np.array(
            [thrust_rate, *gimbal_rates, *gimbal_accelerations], dtype=float
        ),
    )
