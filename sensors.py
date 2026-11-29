"""Deterministic sensor sampling, latency, quantization, and measurement noise."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from parameters import SensorConfig


@dataclass(frozen=True)
class SensorMeasurement:
    physical_state: NDArray[np.float64]
    actuator_state: NDArray[np.float64]
    physical_sample_time_s: NDArray[np.float64]
    actuator_sample_time_s: NDArray[np.float64]


class _SensorChannel:
    def __init__(
        self,
        *,
        update_frequency_hz: float,
        latency_s: float,
        noise_std: NDArray[np.float64],
        resolution: NDArray[np.float64],
        rng: np.random.Generator,
        bias: float = 0.0,
        bias_drift_std: float = 0.0,
    ) -> None:
        self.period_s = (
            0.0 if np.isinf(update_frequency_hz) else 1.0 / update_frequency_hz
        )
        self.latency_s = latency_s
        self.noise_std = noise_std
        self.resolution = resolution
        self.rng = rng
        self.bias = bias
        self.bias_drift_std = bias_drift_std
        self.last_sample_time_s: float | None = None
        self.latest: NDArray[np.float64] | None = None
        self.pending: deque[
            tuple[float, float, NDArray[np.float64]]
        ] = deque()
        self.latest_sample_time_s: float | None = None

    def read(
        self, time_s: float, truth: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        due = (
            self.last_sample_time_s is None
            or time_s - self.last_sample_time_s >= self.period_s - 1e-12
        )
        if due:
            elapsed_s = (
                0.0
                if self.last_sample_time_s is None
                else max(0.0, time_s - self.last_sample_time_s)
            )
            if self.bias_drift_std > 0.0 and elapsed_s > 0.0:
                self.bias += float(
                    self.rng.normal(
                        0.0, self.bias_drift_std * np.sqrt(elapsed_s)
                    )
                )
            measurement = truth + self.bias
            if np.any(self.noise_std):
                measurement = measurement + self.rng.normal(
                    0.0, self.noise_std, size=truth.shape
                )
            if np.any(self.resolution > 0.0):
                measurement = measurement.copy()
                quantized = self.resolution > 0.0
                measurement[quantized] = (
                    np.round(measurement[quantized] / self.resolution[quantized])
                    * self.resolution[quantized]
                )
            ready_time_s = time_s + self.latency_s
            self.pending.append(
                (ready_time_s, time_s, np.asarray(measurement, dtype=float))
            )
            self.last_sample_time_s = time_s
            if self.latest is None:
                self.latest = np.asarray(measurement, dtype=float).copy()
                self.latest_sample_time_s = time_s

        while self.pending and self.pending[0][0] <= time_s + 1e-12:
            _, self.latest_sample_time_s, self.latest = self.pending.popleft()
        if self.latest is None or self.latest_sample_time_s is None:
            raise RuntimeError("Sensor channel has no initialized measurement.")
        return self.latest.copy(), self.latest_sample_time_s


class SensorSuite:
    """Convert ground-truth states into independently sampled sensor channels."""

    def __init__(self, config: SensorConfig) -> None:
        self.config = config
        generators = np.random.SeedSequence(config.random_seed).spawn(7)
        rngs = [np.random.default_rng(seed) for seed in generators]
        self._position = _SensorChannel(
            update_frequency_hz=config.position_update_frequency_hz,
            latency_s=config.position_latency_s,
            noise_std=np.asarray(config.position_noise_std_m, dtype=float),
            resolution=np.asarray(config.position_resolution_m, dtype=float),
            rng=rngs[0],
        )
        self._velocity = _SensorChannel(
            update_frequency_hz=config.velocity_update_frequency_hz,
            latency_s=config.velocity_latency_s,
            noise_std=np.asarray(config.velocity_noise_std_m_s, dtype=float),
            resolution=np.asarray(config.velocity_resolution_m_s, dtype=float),
            rng=rngs[1],
        )
        self._attitude = _SensorChannel(
            update_frequency_hz=config.attitude_update_frequency_hz,
            latency_s=config.attitude_latency_s,
            noise_std=np.array([config.attitude_noise_std_rad]),
            resolution=np.array([config.attitude_resolution_rad]),
            rng=rngs[2],
        )
        self._gyro = _SensorChannel(
            update_frequency_hz=config.gyro_update_frequency_hz,
            latency_s=config.gyro_latency_s,
            noise_std=np.array([config.gyro_noise_std_rad_s]),
            resolution=np.zeros(1),
            rng=rngs[3],
            bias=config.gyro_bias_rad_s,
            bias_drift_std=config.gyro_bias_drift_std_rad_s_sqrt_s,
        )
        self._thrust_encoder = _SensorChannel(
            update_frequency_hz=config.thrust_encoder_update_frequency_hz,
            latency_s=config.thrust_encoder_latency_s,
            noise_std=np.array([config.thrust_encoder_noise_std_n]),
            resolution=np.array([config.thrust_encoder_resolution_n]),
            rng=rngs[4],
        )
        self._gimbal_encoder = _SensorChannel(
            update_frequency_hz=config.gimbal_encoder_update_frequency_hz,
            latency_s=config.gimbal_encoder_latency_s,
            noise_std=np.array([config.gimbal_encoder_noise_std_rad]),
            resolution=np.array([config.gimbal_encoder_resolution_rad]),
            rng=rngs[5],
        )
        self._gimbal_rate_encoder = _SensorChannel(
            update_frequency_hz=config.gimbal_rate_encoder_update_frequency_hz,
            latency_s=config.gimbal_rate_encoder_latency_s,
            noise_std=np.array([config.gimbal_rate_encoder_noise_std_rad_s]),
            resolution=np.zeros(1),
            rng=rngs[6],
        )

    def measure(
        self,
        time_s: float,
        physical_state: NDArray[np.float64],
        actuator_state: NDArray[np.float64],
    ) -> SensorMeasurement:
        """Return the latest available measurements at ``time_s``."""
        state = np.asarray(physical_state, dtype=float)
        actuators = np.asarray(actuator_state, dtype=float)
        if not np.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative.")
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError("physical_state must contain six finite values.")
        if actuators.shape != (3,) or not np.all(np.isfinite(actuators)):
            raise ValueError("actuator_state must contain three finite values.")
        if self.config.is_ideal:
            return SensorMeasurement(
                state.copy(),
                actuators.copy(),
                np.full(6, time_s, dtype=float),
                np.full(3, time_s, dtype=float),
            )

        measured_state = np.empty(6, dtype=float)
        measured_state[0:2], position_time = self._position.read(time_s, state[0:2])
        measured_state[2:4], velocity_time = self._velocity.read(
            time_s, state[2:4]
        )
        attitude, attitude_time = self._attitude.read(
            time_s, np.array([state[4]], dtype=float)
        )
        measured_state[4] = attitude[0]
        gyro, gyro_time = self._gyro.read(
            time_s, np.array([state[5]], dtype=float)
        )
        measured_state[5] = gyro[0]

        measured_actuators = actuators.copy()
        thrust, thrust_time = self._thrust_encoder.read(
            time_s, np.array([actuators[0]], dtype=float)
        )
        measured_actuators[0] = thrust[0]
        gimbal, gimbal_time = self._gimbal_encoder.read(
            time_s, np.array([actuators[1]], dtype=float)
        )
        measured_actuators[1] = gimbal[0]
        gimbal_rate, gimbal_rate_time = self._gimbal_rate_encoder.read(
            time_s, np.array([actuators[2]], dtype=float)
        )
        measured_actuators[2] = gimbal_rate[0]
        return SensorMeasurement(
            measured_state,
            measured_actuators,
            np.array(
                [
                    position_time,
                    position_time,
                    velocity_time,
                    velocity_time,
                    attitude_time,
                    gyro_time,
                ],
                dtype=float,
            ),
            np.array(
                [thrust_time, gimbal_time, gimbal_rate_time], dtype=float
            ),
        )
