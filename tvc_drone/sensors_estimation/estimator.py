"""A small EKF for the nominal vehicle, actuator, and gyro-bias state."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tvc_drone.physics.actuators import evaluate_actuator_dynamics
from parameters import SimulationConfig, VehicleParameters
from physics import evaluate_dynamics
from tvc_drone.sensors_estimation.sensors import SensorMeasurement


@dataclass(frozen=True)
class EstimatorConfig:
    """Discrete EKF tuning for [vehicle, actuators, gyro bias] state."""

    enabled: bool = False
    process_noise_std: tuple[float, ...] = (
        0.02,
        0.02,
        0.10,
        0.10,
        0.01,
        0.05,
        0.05,
        0.01,
        0.05,
        0.002,
    )
    initial_state_std: tuple[float, ...] = (
        0.5,
        0.5,
        0.5,
        0.5,
        0.2,
        0.3,
        1.0,
        0.1,
        0.3,
        0.05,
    )

    def __post_init__(self) -> None:
        process = np.asarray(self.process_noise_std, dtype=float)
        initial = np.asarray(self.initial_state_std, dtype=float)
        if process.shape != (10,) or not np.all(np.isfinite(process)) or np.any(process < 0.0):
            raise ValueError("process_noise_std must contain ten finite non-negative values.")
        if initial.shape != (10,) or not np.all(np.isfinite(initial)) or np.any(initial <= 0.0):
            raise ValueError("initial_state_std must contain ten finite positive values.")


class ExtendedKalmanFilter:
    """Estimate physical state and actuator outputs from delayed measurements."""

    def __init__(
        self,
        vehicle: VehicleParameters,
        simulation_config: SimulationConfig,
        estimator_config: EstimatorConfig,
        initial_measurement: SensorMeasurement,
        initial_time_s: float = 0.0,
    ) -> None:
        self.vehicle = vehicle
        self.simulation_config = simulation_config
        self.estimator_config = estimator_config
        self.state = np.concatenate(
            (
                initial_measurement.physical_state,
                initial_measurement.actuator_state,
                np.zeros(1, dtype=float),
            )
        )
        self.covariance = np.diag(
            np.square(estimator_config.initial_state_std)
        )
        self.time_s = float(initial_time_s)
        self._last_measurement_times = np.full(9, -np.inf, dtype=float)
        self._measurement_update(initial_measurement)

    def update(
        self,
        time_s: float,
        measurement: SensorMeasurement,
        applied_command: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict with the previous held command, then fuse new sensor samples."""
        if not np.isfinite(time_s) or time_s < self.time_s - 1e-12:
            raise ValueError("Estimator update time must be finite and non-decreasing.")
        elapsed_s = max(0.0, time_s - self.time_s)
        if elapsed_s > 0.0 and applied_command is not None:
            self._predict(elapsed_s, np.asarray(applied_command, dtype=float))
        self.time_s = float(time_s)
        self._measurement_update(measurement)
        return self.state[:6].copy(), self.state[6:9].copy()

    def _derivative(
        self,
        state: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        actuator = evaluate_actuator_dynamics(
            state[6:9], command, self.simulation_config
        )
        physical = evaluate_dynamics(
            state[:6],
            actuator.actual_control,
            self.vehicle,
            self.simulation_config.gravity_m_s2,
        )
        return np.concatenate(
            (physical.state_derivative, actuator.state_derivative, [0.0])
        )

    def _predict(
        self,
        elapsed_s: float,
        command: NDArray[np.float64],
    ) -> None:
        if command.shape != (2,) or not np.all(np.isfinite(command)):
            raise ValueError("applied_command must contain finite thrust and gimbal values.")
        steps = max(1, int(np.ceil(elapsed_s / 0.02)))
        step_s = elapsed_s / steps
        continuous_jacobian = self._jacobian(self.state, command)
        transition = np.eye(10) + continuous_jacobian * elapsed_s
        process_variance = np.square(self.estimator_config.process_noise_std)
        process_variance[9] = max(
            process_variance[9],
            self.simulation_config.sensor_config.gyro_bias_drift_std_rad_s_sqrt_s
            ** 2,
        )
        self.covariance = (
            transition @ self.covariance @ transition.T
            + np.diag(process_variance * elapsed_s)
        )
        for _ in range(steps):
            current = self.state
            first = self._derivative(current, command)
            second = self._derivative(current + 0.5 * step_s * first, command)
            third = self._derivative(current + 0.5 * step_s * second, command)
            fourth = self._derivative(current + step_s * third, command)
            self.state = current + step_s * (
                first + 2.0 * second + 2.0 * third + fourth
            ) / 6.0
        self.covariance = 0.5 * (self.covariance + self.covariance.T)

    def _jacobian(
        self,
        state: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        jacobian = np.empty((10, 10), dtype=float)
        for index in range(10):
            step = 1e-6 * max(1.0, abs(float(state[index])))
            offset = np.zeros(10, dtype=float)
            offset[index] = step
            jacobian[:, index] = (
                self._derivative(state + offset, command)
                - self._derivative(state - offset, command)
            ) / (2.0 * step)
        return jacobian

    def _measurement_update(self, measurement: SensorMeasurement) -> None:
        values = np.concatenate(
            (measurement.physical_state, measurement.actuator_state)
        )
        sample_times = np.concatenate(
            (
                measurement.physical_sample_time_s,
                measurement.actuator_sample_time_s,
            )
        )
        measurement_ages = np.maximum(self.time_s - sample_times, 0.0)
        values = values.copy()
        values[0:2] += self.state[2:4] * measurement_ages[0:2]
        values[4] += self.state[5] * measurement_ages[4]
        values[7] += self.state[8] * measurement_ages[7]
        new_indices = np.flatnonzero(
            sample_times > self._last_measurement_times + 1e-12
        )
        if new_indices.size == 0:
            return

        observation = np.zeros((new_indices.size, 10), dtype=float)
        variances = np.empty(new_indices.size, dtype=float)
        sensor = self.simulation_config.sensor_config
        for row, index in enumerate(new_indices):
            if index < 5:
                observation[row, index] = 1.0
            elif index == 5:
                observation[row, 5] = 1.0
                observation[row, 9] = 1.0
            else:
                observation[row, index] = 1.0
            variances[row] = self._measurement_variance(int(index), sensor)
            age_s = measurement_ages[index]
            if index < 2:
                variances[row] += age_s**2 * self.covariance[index + 2, index + 2]
            elif index == 4:
                variances[row] += age_s**2 * self.covariance[5, 5]
            elif index == 7:
                variances[row] += age_s**2 * self.covariance[8, 8]

        prediction = observation @ self.state
        residual = values[new_indices] - prediction
        for row, index in enumerate(new_indices):
            if index == 4:
                residual[row] = (
                    residual[row] + np.pi
                ) % (2.0 * np.pi) - np.pi
        noise = np.diag(np.maximum(variances, 1e-12))
        innovation_covariance = (
            observation @ self.covariance @ observation.T + noise
        )
        gain = np.linalg.solve(
            innovation_covariance,
            observation @ self.covariance,
        ).T
        self.state += gain @ residual
        identity = np.eye(10)
        remainder = identity - gain @ observation
        self.covariance = (
            remainder @ self.covariance @ remainder.T
            + gain @ noise @ gain.T
        )
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        self._last_measurement_times[new_indices] = sample_times[new_indices]

    @staticmethod
    def _measurement_variance(index: int, sensor) -> float:
        if index < 2:
            noise = sensor.position_noise_std_m[index]
            resolution = sensor.position_resolution_m[index]
        elif index < 4:
            component = index - 2
            noise = sensor.velocity_noise_std_m_s[component]
            resolution = sensor.velocity_resolution_m_s[component]
        elif index == 4:
            noise = sensor.attitude_noise_std_rad
            resolution = sensor.attitude_resolution_rad
        elif index == 5:
            noise = sensor.gyro_noise_std_rad_s
            resolution = 0.0
        elif index == 6:
            noise = sensor.thrust_encoder_noise_std_n
            resolution = sensor.thrust_encoder_resolution_n
        elif index == 7:
            noise = sensor.gimbal_encoder_noise_std_rad
            resolution = sensor.gimbal_encoder_resolution_rad
        else:
            noise = sensor.gimbal_rate_encoder_noise_std_rad_s
            resolution = 0.0
        return float(noise**2 + resolution**2 / 12.0)
