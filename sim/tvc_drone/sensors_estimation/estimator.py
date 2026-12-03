"""3D error-state Extended Kalman Filter for vehicle, actuator, and gyro-bias states."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tvc_drone.physics.actuators import (
    ActuatorParameters3D,
    constrain_actuator_state_3d,
    evaluate_actuator_dynamics_3d,
)
from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_error_rotation_vector,
    quaternion_multiply,
)
from tvc_drone.physics.physics_3d import VehicleParameters3D, evaluate_dynamics_3d
from tvc_drone.sensors_estimation.sensors import SensorConfig3D, SensorMeasurement3D

_ERROR_DIMENSION_3D = 23


def _rotation_vector_to_quaternion(
    rotation_vector: NDArray[np.float64],
) -> NDArray[np.float64]:
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        return normalize_quaternion(np.concatenate(([1.0], 0.5 * rotation_vector)))
    return np.array(
        [
            np.cos(0.5 * angle),
            *(rotation_vector * (np.sin(0.5 * angle) / angle)),
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class EstimatorConfig:
    """Discrete 3D EKF tuning for [vehicle(13), actuators(5), gyro/accel bias(6)]."""

    enabled: bool = False
    process_noise_std: tuple[float, ...] = (
        0.02, 0.02, 0.02,       # position (m)
        0.10, 0.10, 0.10,       # velocity (m/s)
        0.01, 0.01, 0.01,       # attitude rotation vector (rad)
        0.05, 0.05, 0.05,       # angular velocity (rad/s)
        0.05,                   # thrust (N)
        0.01, 0.01,             # gimbal angles (rad)
        0.05, 0.05,             # gimbal rates (rad/s)
        0.002, 0.002, 0.002,    # gyro bias (rad/s)
        0.05, 0.05, 0.05,       # accelerometer bias (m/s^2)
    )
    initial_state_std: tuple[float, ...] = (
        0.5, 0.5, 0.5,          # position (m)
        0.5, 0.5, 0.5,          # velocity (m/s)
        0.2, 0.2, 0.2,          # attitude rotation vector (rad)
        0.3, 0.3, 0.3,          # angular velocity (rad/s)
        1.0,                    # thrust (N)
        0.1, 0.1,               # gimbal angles (rad)
        0.3, 0.3,               # gimbal rates (rad/s)
        0.05, 0.05, 0.05,       # gyro bias (rad/s)
        0.2, 0.2, 0.2,          # accelerometer bias (m/s^2)
    )

    def __post_init__(self) -> None:
        process = np.asarray(self.process_noise_std, dtype=float)
        initial = np.asarray(self.initial_state_std, dtype=float)
        if (
            process.shape != (_ERROR_DIMENSION_3D,)
            or not np.all(np.isfinite(process))
            or np.any(process < 0.0)
        ):
            raise ValueError(
                f"process_noise_std must contain {_ERROR_DIMENSION_3D} finite non-negative values."
            )
        if (
            initial.shape != (_ERROR_DIMENSION_3D,)
            or not np.all(np.isfinite(initial))
            or np.any(initial <= 0.0)
        ):
            raise ValueError(
                f"initial_state_std must contain {_ERROR_DIMENSION_3D} finite positive values."
            )


class ExtendedKalmanFilter:
    """Estimate 3D physical, actuator, gyro-bias, and accelerometer-bias states."""

    def __init__(
        self,
        vehicle: VehicleParameters3D,
        actuator_parameters: ActuatorParameters3D,
        sensor_config: SensorConfig3D,
        estimator_config: EstimatorConfig,
        initial_measurement: SensorMeasurement3D,
        *,
        gravity_m_s2: float = 9.81,
        initial_time_s: float = 0.0,
    ) -> None:
        self.vehicle = vehicle
        self.actuator_parameters = actuator_parameters
        self.sensor_config = sensor_config
        self.estimator_config = estimator_config
        self.gravity_m_s2 = float(gravity_m_s2)

        self.physical_state = initial_measurement.physical_state.copy()
        self.physical_state[6:10] = normalize_quaternion(self.physical_state[6:10])
        self.actuator_state = constrain_actuator_state_3d(
            initial_measurement.actuator_state, actuator_parameters
        )
        self.gyro_bias = np.zeros(3, dtype=float)
        self.accelerometer_bias = np.zeros(3, dtype=float)
        self._applied_command = self.actuator_state[:3].copy()
        self.covariance = np.diag(np.square(estimator_config.initial_state_std))
        self.time_s = float(initial_time_s)
        # Track last seen sample time per logical channel:
        # pos(3), vel(3), att(1), gyro(3), thrust(1), gimbal(2),
        # gimbal_rate(2), accelerometer(3) = 18
        self._last_channel_times = np.full(18, -np.inf, dtype=float)
        self._measurement_update(initial_measurement)

    def update(
        self,
        time_s: float,
        measurement: SensorMeasurement3D,
        applied_command: ArrayLike | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict with the previous held command, then fuse new 3D sensor samples."""
        if not np.isfinite(time_s) or time_s < self.time_s - 1e-12:
            raise ValueError("Estimator update time must be finite and non-decreasing.")
        elapsed_s = max(0.0, float(time_s) - self.time_s)
        self._applied_command = np.asarray(
            applied_command if applied_command is not None else self._applied_command,
            dtype=float,
        ).copy()
        if elapsed_s > 0.0 and applied_command is not None:
            self._predict(elapsed_s, np.asarray(applied_command, dtype=float))
        self.time_s = float(time_s)
        self._measurement_update(measurement)
        return self.physical_state.copy(), self.actuator_state.copy()

    def _nominal_derivative(
        self,
        physical: NDArray[np.float64],
        actuator: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        actuator_eval = evaluate_actuator_dynamics_3d(
            actuator,
            command,
            self.actuator_parameters,
            apply_command_imperfections=False,
        )
        physical_eval = evaluate_dynamics_3d(
            physical,
            actuator_eval.actual_control,
            self.vehicle,
            self.gravity_m_s2,
        )
        return physical_eval.state_derivative, actuator_eval.state_derivative

    def _error_dynamics(
        self,
        base_physical: NDArray[np.float64],
        base_actuator: NDArray[np.float64],
        base_bias: NDArray[np.float64],
        error_state: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        physical = base_physical.copy()
        physical[:6] += error_state[:6]
        physical[6:10] = normalize_quaternion(
            quaternion_multiply(
                base_physical[6:10],
                _rotation_vector_to_quaternion(error_state[6:9]),
            )
        )
        physical[10:13] += error_state[9:12]
        actuator = constrain_actuator_state_3d(
            base_actuator + error_state[12:17], self.actuator_parameters
        )
        _ = base_bias + error_state[17:23]
        phys_dot, act_dot = self._nominal_derivative(physical, actuator, command)
        return np.concatenate(
            (
                phys_dot[:6],
                physical[10:13],
                phys_dot[10:13],
                act_dot,
                np.zeros(6, dtype=float),
            )
        )

    def _jacobian(
        self,
        base_physical: NDArray[np.float64],
        base_actuator: NDArray[np.float64],
        base_bias: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        jacobian = np.empty((_ERROR_DIMENSION_3D, _ERROR_DIMENSION_3D), dtype=float)
        step = 1e-6
        for index in range(_ERROR_DIMENSION_3D):
            offset = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            offset[index] = step
            plus = self._error_dynamics(
                base_physical, base_actuator, base_bias, offset, command
            )
            minus = self._error_dynamics(
                base_physical, base_actuator, base_bias, -offset, command
            )
            jacobian[:, index] = (plus - minus) / (2.0 * step)
        return jacobian

    def _predict(self, elapsed_s: float, command: NDArray[np.float64]) -> None:
        if command.shape != (3,) or not np.all(np.isfinite(command)):
            raise ValueError("applied_command must contain three finite values.")
        continuous_jacobian = self._jacobian(
            self.physical_state,
            self.actuator_state,
            np.concatenate((self.gyro_bias, self.accelerometer_bias)),
            command,
        )
        transition = np.eye(_ERROR_DIMENSION_3D) + continuous_jacobian * elapsed_s
        process_variance = np.square(self.estimator_config.process_noise_std)
        gyro_drift_var = np.square(
            self.sensor_config.gyro_bias_drift_std_rad_s_sqrt_s
        )
        process_variance[17:20] = np.maximum(process_variance[17:20], gyro_drift_var)
        accel_drift_var = np.square(
            self.sensor_config.accelerometer_bias_drift_std_m_s2_sqrt_s
        )
        process_variance[20:23] = np.maximum(
            process_variance[20:23], accel_drift_var
        )
        self.covariance = (
            transition @ self.covariance @ transition.T
            + np.diag(process_variance * elapsed_s)
        )

        steps = max(1, int(np.ceil(elapsed_s / 0.01)))
        step_s = elapsed_s / steps
        physical = self.physical_state.copy()
        actuator = self.actuator_state.copy()
        for _ in range(steps):
            k1_p, k1_a = self._nominal_derivative(physical, actuator, command)
            p2 = physical + 0.5 * step_s * k1_p
            p2[6:10] = normalize_quaternion(p2[6:10])
            a2 = constrain_actuator_state_3d(
                actuator + 0.5 * step_s * k1_a, self.actuator_parameters
            )
            k2_p, k2_a = self._nominal_derivative(p2, a2, command)
            p3 = physical + 0.5 * step_s * k2_p
            p3[6:10] = normalize_quaternion(p3[6:10])
            a3 = constrain_actuator_state_3d(
                actuator + 0.5 * step_s * k2_a, self.actuator_parameters
            )
            k3_p, k3_a = self._nominal_derivative(p3, a3, command)
            p4 = physical + step_s * k3_p
            p4[6:10] = normalize_quaternion(p4[6:10])
            a4 = constrain_actuator_state_3d(
                actuator + step_s * k3_a, self.actuator_parameters
            )
            k4_p, k4_a = self._nominal_derivative(p4, a4, command)
            physical = physical + (step_s / 6.0) * (
                k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p
            )
            physical[6:10] = normalize_quaternion(physical[6:10])
            actuator = constrain_actuator_state_3d(
                actuator + (step_s / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a),
                self.actuator_parameters,
            )
        self.physical_state = physical
        self.actuator_state = actuator
        self.covariance = 0.5 * (self.covariance + self.covariance.T)

    def _measurement_update(self, measurement: SensorMeasurement3D) -> None:
        phys_t = measurement.physical_sample_time_s
        act_t = measurement.actuator_sample_time_s
        # Logical channel timestamps (18):
        # 0..2: pos xyz, 3..5: vel xyz, 6: attitude, 7..9: gyro xyz,
        # 10: thrust, 11..12: gimbal 1..2, 13..14: gimbal rate 1..2,
        # 15..17: accelerometer xyz
        channel_times = np.array(
            [
                phys_t[0], phys_t[1], phys_t[2],
                phys_t[3], phys_t[4], phys_t[5],
                phys_t[6],
                phys_t[10], phys_t[11], phys_t[12],
                act_t[0], act_t[1], act_t[2], act_t[3], act_t[4],
                phys_t[13], phys_t[14], phys_t[15],
            ],
            dtype=float,
        )
        new_mask = channel_times > self._last_channel_times + 1e-12
        if not np.any(new_mask):
            return

        ages = np.maximum(self.time_s - channel_times, 0.0)
        sensor = self.sensor_config

        rows: list[NDArray[np.float64]] = []
        residuals: list[float] = []
        variances: list[float] = []

        # Position (error indices 0..2)
        for axis in range(3):
            if not new_mask[axis]:
                continue
            age = float(ages[axis])
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[axis] = 1.0
            rows.append(row)
            compensated = float(measurement.physical_state[axis]) + float(
                self.physical_state[3 + axis]
            ) * age
            residuals.append(compensated - float(self.physical_state[axis]))
            var = (
                sensor.position_noise_std_m[axis] ** 2
                + sensor.position_resolution_m[axis] ** 2 / 12.0
                + (age**2) * float(self.covariance[3 + axis, 3 + axis])
            )
            variances.append(var)

        # Velocity (error indices 3..5)
        for axis in range(3):
            if not new_mask[3 + axis]:
                continue
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[3 + axis] = 1.0
            rows.append(row)
            residuals.append(
                float(measurement.physical_state[3 + axis])
                - float(self.physical_state[3 + axis])
            )
            var = (
                sensor.velocity_noise_std_m_s[axis] ** 2
                + sensor.velocity_resolution_m_s[axis] ** 2 / 12.0
            )
            variances.append(var)

        # Attitude (error indices 6..8)
        if new_mask[6]:
            att_error = quaternion_error_rotation_vector(
                measurement.physical_state[6:10], self.physical_state[6:10]
            )
            for axis in range(3):
                row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
                row[6 + axis] = 1.0
                rows.append(row)
                residuals.append(float(att_error[axis]))
                var = (
                    sensor.attitude_noise_std_rad[axis] ** 2
                    + sensor.attitude_resolution_rad[axis] ** 2 / 12.0
                )
                variances.append(var)

        # Gyro (error indices 9..11 + bias 17..19)
        for axis in range(3):
            if not new_mask[7 + axis]:
                continue
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[9 + axis] = 1.0
            row[17 + axis] = 1.0
            rows.append(row)
            predicted_gyro = float(self.physical_state[10 + axis]) + float(
                self.gyro_bias[axis]
            )
            residuals.append(
                float(measurement.physical_state[10 + axis]) - predicted_gyro
            )
            variances.append(float(sensor.gyro_noise_std_rad_s[axis] ** 2))

        # Thrust encoder (error index 12)
        if new_mask[10]:
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[12] = 1.0
            rows.append(row)
            residuals.append(
                float(measurement.actuator_state[0]) - float(self.actuator_state[0])
            )
            variances.append(
                float(
                    sensor.thrust_encoder_noise_std_n**2
                    + sensor.thrust_encoder_resolution_n**2 / 12.0
                )
            )

        # Gimbal angle encoders (error indices 13..14)
        for axis in range(2):
            if not new_mask[11 + axis]:
                continue
            age = float(ages[11 + axis])
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[13 + axis] = 1.0
            rows.append(row)
            compensated = float(measurement.actuator_state[1 + axis]) + float(
                self.actuator_state[3 + axis]
            ) * age
            residuals.append(compensated - float(self.actuator_state[1 + axis]))
            variances.append(
                float(
                    sensor.gimbal_encoder_noise_std_rad[axis] ** 2
                    + sensor.gimbal_encoder_resolution_rad[axis] ** 2 / 12.0
                    + (age**2) * float(self.covariance[15 + axis, 15 + axis])
                )
            )

        # Gimbal rate encoders (error indices 15..16)
        for axis in range(2):
            if not new_mask[13 + axis]:
                continue
            row = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
            row[15 + axis] = 1.0
            rows.append(row)
            residuals.append(
                float(measurement.actuator_state[3 + axis])
                - float(self.actuator_state[3 + axis])
            )
            variances.append(
                float(sensor.gimbal_rate_encoder_noise_std_rad_s[axis] ** 2)
            )

        # Accelerometer (body-specific force) plus attitude and actuator error
        # sensitivity (error indices 20..22 are accelerometer bias).
        if np.any(new_mask[15:18]):
            actuator_eval = evaluate_actuator_dynamics_3d(
                self.actuator_state,
                self._applied_command,
                self.actuator_parameters,
                apply_command_imperfections=False,
            )
            base_dynamics = evaluate_dynamics_3d(
                self.physical_state,
                actuator_eval.actual_control,
                self.vehicle,
                self.gravity_m_s2,
            )
            predicted_accel = (
                base_dynamics.specific_force_body_m_s2
                + self.accelerometer_bias
            )
            residual_accel = (
                measurement.accelerometer_specific_force_body_m_s2
                - predicted_accel
            )

            sensitivity = np.zeros((3, _ERROR_DIMENSION_3D), dtype=float)
            step = 1e-6
            for error_index in (6, 7, 8, 12, 13, 14):
                plus_error = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
                minus_error = np.zeros(_ERROR_DIMENSION_3D, dtype=float)
                plus_error[error_index] = step
                minus_error[error_index] = -step

                plus_physical = self.physical_state.copy()
                plus_actuator = self.actuator_state.copy()
                minus_physical = self.physical_state.copy()
                minus_actuator = self.actuator_state.copy()
                if error_index < 9:
                    plus_physical[6:10] = normalize_quaternion(
                        quaternion_multiply(
                            self.physical_state[6:10],
                            _rotation_vector_to_quaternion(
                                plus_error[6:9]
                            ),
                        )
                    )
                    minus_physical[6:10] = normalize_quaternion(
                        quaternion_multiply(
                            self.physical_state[6:10],
                            _rotation_vector_to_quaternion(
                                minus_error[6:9]
                            ),
                        )
                    )
                else:
                    actuator_offset = (plus_error[12:17], minus_error[12:17])
                    plus_actuator = constrain_actuator_state_3d(
                        self.actuator_state + actuator_offset[0],
                        self.actuator_parameters,
                    )
                    minus_actuator = constrain_actuator_state_3d(
                        self.actuator_state + actuator_offset[1],
                        self.actuator_parameters,
                    )

                plus_eval = evaluate_dynamics_3d(
                    plus_physical,
                    evaluate_actuator_dynamics_3d(
                        plus_actuator,
                        self._applied_command,
                        self.actuator_parameters,
                        apply_command_imperfections=False,
                    ).actual_control,
                    self.vehicle,
                    self.gravity_m_s2,
                )
                minus_eval = evaluate_dynamics_3d(
                    minus_physical,
                    evaluate_actuator_dynamics_3d(
                        minus_actuator,
                        self._applied_command,
                        self.actuator_parameters,
                        apply_command_imperfections=False,
                    ).actual_control,
                    self.vehicle,
                    self.gravity_m_s2,
                )
                sensitivity[:, error_index] = (
                    plus_eval.specific_force_body_m_s2
                    - minus_eval.specific_force_body_m_s2
                ) / (2.0 * step)
            sensitivity[:, 20:23] = np.eye(3)

            for axis in range(3):
                channel_index = 15 + axis
                if not new_mask[channel_index]:
                    continue
                age = float(ages[channel_index])
                row = sensitivity[axis].copy()
                rows.append(row)
                residuals.append(float(residual_accel[axis]))
                variances.append(
                    float(
                        sensor.accelerometer_noise_std_m_s2[axis] ** 2
                        + sensor.accelerometer_resolution_m_s2[axis] ** 2
                        / 12.0
                        + age**2
                        * float(
                            self.covariance[20 + axis, 20 + axis]
                        )
                    )
                )

        observation = np.vstack(rows)
        residual_vec = np.asarray(residuals, dtype=float)
        noise = np.diag(np.maximum(np.asarray(variances, dtype=float), 1e-12))
        innovation_cov = observation @ self.covariance @ observation.T + noise
        gain = np.linalg.solve(innovation_cov, observation @ self.covariance).T
        delta = gain @ residual_vec

        self.physical_state[:6] += delta[:6]
        self.physical_state[6:10] = normalize_quaternion(
            quaternion_multiply(
                self.physical_state[6:10],
                _rotation_vector_to_quaternion(delta[6:9]),
            )
        )
        self.physical_state[10:13] += delta[9:12]
        self.actuator_state = constrain_actuator_state_3d(
            self.actuator_state + delta[12:17], self.actuator_parameters
        )
        self.gyro_bias += delta[17:20]
        self.accelerometer_bias += delta[20:23]

        identity = np.eye(_ERROR_DIMENSION_3D)
        remainder = identity - gain @ observation
        self.covariance = (
            remainder @ self.covariance @ remainder.T + gain @ noise @ gain.T
        )
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        self._last_channel_times[new_mask] = channel_times[new_mask]
