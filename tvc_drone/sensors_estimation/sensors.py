"""Deterministic sensor sampling, latency, quantization, and measurement noise."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tvc_drone.physics.attitude import normalize_quaternion, quaternion_from_euler, quaternion_to_euler


def _vector2(value: tuple[float, float], name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain two finite values.")
    return vector


def _vector3(value: tuple[float, float, float], name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    return vector


@dataclass(frozen=True)
class SensorConfig3D:
    """Independent 3D measurement-channel noise, bias, timing, and resolution."""

    position_noise_std_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_bias_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_bias_drift_std_m_sqrt_s: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    position_resolution_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_update_frequency_hz: float = np.inf
    position_latency_s: float = 0.0
    velocity_noise_std_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_bias_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_bias_drift_std_m_s_sqrt_s: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    velocity_resolution_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_update_frequency_hz: float = np.inf
    velocity_latency_s: float = 0.0
    accelerometer_noise_std_m_s2: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    accelerometer_bias_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accelerometer_bias_drift_std_m_s2_sqrt_s: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    accelerometer_resolution_m_s2: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    accelerometer_update_frequency_hz: float = np.inf
    accelerometer_latency_s: float = 0.0
    attitude_noise_std_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_bias_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_bias_drift_std_rad_sqrt_s: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    attitude_resolution_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_update_frequency_hz: float = np.inf
    attitude_latency_s: float = 0.0
    gyro_noise_std_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_drift_std_rad_s_sqrt_s: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    gyro_update_frequency_hz: float = np.inf
    gyro_latency_s: float = 0.0
    thrust_encoder_noise_std_n: float = 0.0
    thrust_encoder_resolution_n: float = 0.0
    thrust_encoder_update_frequency_hz: float = np.inf
    thrust_encoder_latency_s: float = 0.0
    gimbal_encoder_noise_std_rad: tuple[float, float] = (0.0, 0.0)
    gimbal_encoder_resolution_rad: tuple[float, float] = (0.0, 0.0)
    gimbal_encoder_update_frequency_hz: float = np.inf
    gimbal_encoder_latency_s: float = 0.0
    gimbal_rate_encoder_noise_std_rad_s: tuple[float, float] = (0.0, 0.0)
    gimbal_rate_encoder_update_frequency_hz: float = np.inf
    gimbal_rate_encoder_latency_s: float = 0.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        for name in (
            "position_noise_std_m",
            "position_bias_drift_std_m_sqrt_s",
            "position_resolution_m",
            "velocity_noise_std_m_s",
            "velocity_bias_drift_std_m_s_sqrt_s",
            "velocity_resolution_m_s",
            "accelerometer_noise_std_m_s2",
            "accelerometer_bias_drift_std_m_s2_sqrt_s",
            "accelerometer_resolution_m_s2",
            "attitude_noise_std_rad",
            "attitude_bias_drift_std_rad_sqrt_s",
            "attitude_resolution_rad",
            "gyro_noise_std_rad_s",
            "gyro_bias_drift_std_rad_s_sqrt_s",
        ):
            if np.any(_vector3(getattr(self, name), name) < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name in (
            "position_bias_m",
            "velocity_bias_m_s",
            "accelerometer_bias_m_s2",
            "attitude_bias_rad",
            "gyro_bias_rad_s",
        ):
            _vector3(getattr(self, name), name)
        for name in (
            "gimbal_encoder_noise_std_rad",
            "gimbal_encoder_resolution_rad",
            "gimbal_rate_encoder_noise_std_rad_s",
        ):
            if np.any(_vector2(getattr(self, name), name) < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name, value in (
            ("thrust_encoder_noise_std_n", self.thrust_encoder_noise_std_n),
            ("thrust_encoder_resolution_n", self.thrust_encoder_resolution_n),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name, value in (
            ("position_update_frequency_hz", self.position_update_frequency_hz),
            ("velocity_update_frequency_hz", self.velocity_update_frequency_hz),
            (
                "accelerometer_update_frequency_hz",
                self.accelerometer_update_frequency_hz,
            ),
            ("attitude_update_frequency_hz", self.attitude_update_frequency_hz),
            ("gyro_update_frequency_hz", self.gyro_update_frequency_hz),
            (
                "thrust_encoder_update_frequency_hz",
                self.thrust_encoder_update_frequency_hz,
            ),
            (
                "gimbal_encoder_update_frequency_hz",
                self.gimbal_encoder_update_frequency_hz,
            ),
            (
                "gimbal_rate_encoder_update_frequency_hz",
                self.gimbal_rate_encoder_update_frequency_hz,
            ),
        ):
            if np.isnan(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive.")
        for name, value in (
            ("position_latency_s", self.position_latency_s),
            ("velocity_latency_s", self.velocity_latency_s),
            ("accelerometer_latency_s", self.accelerometer_latency_s),
            ("attitude_latency_s", self.attitude_latency_s),
            ("gyro_latency_s", self.gyro_latency_s),
            ("thrust_encoder_latency_s", self.thrust_encoder_latency_s),
            ("gimbal_encoder_latency_s", self.gimbal_encoder_latency_s),
            ("gimbal_rate_encoder_latency_s", self.gimbal_rate_encoder_latency_s),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer.")

    @property
    def is_ideal(self) -> bool:
        """Whether every 3D channel is immediate, unbiased, and noiseless."""
        zero_fields = (
            self.position_noise_std_m,
            self.position_bias_m,
            self.position_bias_drift_std_m_sqrt_s,
            self.position_resolution_m,
            self.velocity_noise_std_m_s,
            self.velocity_bias_m_s,
            self.velocity_bias_drift_std_m_s_sqrt_s,
            self.velocity_resolution_m_s,
            self.accelerometer_noise_std_m_s2,
            self.accelerometer_bias_m_s2,
            self.accelerometer_bias_drift_std_m_s2_sqrt_s,
            self.accelerometer_resolution_m_s2,
            self.attitude_noise_std_rad,
            self.attitude_bias_rad,
            self.attitude_bias_drift_std_rad_sqrt_s,
            self.attitude_resolution_rad,
            self.gyro_noise_std_rad_s,
            self.gyro_bias_rad_s,
            self.gyro_bias_drift_std_rad_s_sqrt_s,
            self.gimbal_encoder_noise_std_rad,
            self.gimbal_encoder_resolution_rad,
            self.gimbal_rate_encoder_noise_std_rad_s,
        )
        scalar_zero_fields = (
            self.thrust_encoder_noise_std_n,
            self.thrust_encoder_resolution_n,
        )
        frequencies = (
            self.position_update_frequency_hz,
            self.velocity_update_frequency_hz,
            self.accelerometer_update_frequency_hz,
            self.attitude_update_frequency_hz,
            self.gyro_update_frequency_hz,
            self.thrust_encoder_update_frequency_hz,
            self.gimbal_encoder_update_frequency_hz,
            self.gimbal_rate_encoder_update_frequency_hz,
        )
        latencies = (
            self.position_latency_s,
            self.velocity_latency_s,
            self.accelerometer_latency_s,
            self.attitude_latency_s,
            self.gyro_latency_s,
            self.thrust_encoder_latency_s,
            self.gimbal_encoder_latency_s,
            self.gimbal_rate_encoder_latency_s,
        )
        return (
            all(np.all(np.asarray(values) == 0.0) for values in zero_fields)
            and all(value == 0.0 for value in scalar_zero_fields)
            and all(np.isinf(value) for value in frequencies)
            and all(value == 0.0 for value in latencies)
        )


@dataclass(frozen=True)
class SensorMeasurement3D:
    """3D sensor outputs; physical_state keeps the 13-state Stage 1 ordering.

    Actuator state order is [thrust, gimbal_1, gimbal_2, rate_1, rate_2].
    physical_sample_time_s follows [position xyz, velocity xyz, attitude wxyz,
    gyro xyz, accelerometer xyz]; actuator_sample_time_s follows actuator order.
    """

    physical_state: NDArray[np.float64]
    actuator_state: NDArray[np.float64]
    accelerometer_specific_force_body_m_s2: NDArray[np.float64]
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
        bias: float | NDArray[np.float64] = 0.0,
        bias_drift_std: float | NDArray[np.float64] = 0.0,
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
            drift_std = np.asarray(self.bias_drift_std, dtype=float)
            if np.any(drift_std > 0.0) and elapsed_s > 0.0:
                self.bias = np.asarray(self.bias, dtype=float) + self.rng.normal(
                    0.0, drift_std * np.sqrt(elapsed_s)
                )
                if self.bias.ndim == 0:
                    self.bias = float(self.bias)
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


class SensorSuite3D:
    """Sample 3D truth into independently timed, noisy sensor measurements."""

    def __init__(self, config: SensorConfig3D) -> None:
        self.config = config
        generators = np.random.SeedSequence(config.random_seed).spawn(8)
        rngs = [np.random.default_rng(seed) for seed in generators]
        self._position = _SensorChannel(
            update_frequency_hz=config.position_update_frequency_hz,
            latency_s=config.position_latency_s,
            noise_std=np.asarray(config.position_noise_std_m, dtype=float),
            resolution=np.asarray(config.position_resolution_m, dtype=float),
            rng=rngs[0],
            bias=np.asarray(config.position_bias_m, dtype=float),
            bias_drift_std=np.asarray(
                config.position_bias_drift_std_m_sqrt_s, dtype=float
            ),
        )
        self._velocity = _SensorChannel(
            update_frequency_hz=config.velocity_update_frequency_hz,
            latency_s=config.velocity_latency_s,
            noise_std=np.asarray(config.velocity_noise_std_m_s, dtype=float),
            resolution=np.asarray(config.velocity_resolution_m_s, dtype=float),
            rng=rngs[1],
            bias=np.asarray(config.velocity_bias_m_s, dtype=float),
            bias_drift_std=np.asarray(
                config.velocity_bias_drift_std_m_s_sqrt_s, dtype=float
            ),
        )
        self._accelerometer = _SensorChannel(
            update_frequency_hz=config.accelerometer_update_frequency_hz,
            latency_s=config.accelerometer_latency_s,
            noise_std=np.asarray(config.accelerometer_noise_std_m_s2, dtype=float),
            resolution=np.asarray(
                config.accelerometer_resolution_m_s2, dtype=float
            ),
            rng=rngs[2],
            bias=np.asarray(config.accelerometer_bias_m_s2, dtype=float),
            bias_drift_std=np.asarray(
                config.accelerometer_bias_drift_std_m_s2_sqrt_s, dtype=float
            ),
        )
        self._attitude = _SensorChannel(
            update_frequency_hz=config.attitude_update_frequency_hz,
            latency_s=config.attitude_latency_s,
            noise_std=np.asarray(config.attitude_noise_std_rad, dtype=float),
            resolution=np.asarray(config.attitude_resolution_rad, dtype=float),
            rng=rngs[3],
            bias=np.asarray(config.attitude_bias_rad, dtype=float),
            bias_drift_std=np.asarray(
                config.attitude_bias_drift_std_rad_sqrt_s, dtype=float
            ),
        )
        self._gyro = _SensorChannel(
            update_frequency_hz=config.gyro_update_frequency_hz,
            latency_s=config.gyro_latency_s,
            noise_std=np.asarray(config.gyro_noise_std_rad_s, dtype=float),
            resolution=np.zeros(3, dtype=float),
            rng=rngs[4],
            bias=np.asarray(config.gyro_bias_rad_s, dtype=float),
            bias_drift_std=np.asarray(
                config.gyro_bias_drift_std_rad_s_sqrt_s, dtype=float
            ),
        )
        self._thrust_encoder = _SensorChannel(
            update_frequency_hz=config.thrust_encoder_update_frequency_hz,
            latency_s=config.thrust_encoder_latency_s,
            noise_std=np.array([config.thrust_encoder_noise_std_n]),
            resolution=np.array([config.thrust_encoder_resolution_n]),
            rng=rngs[5],
        )
        self._gimbal_encoder = _SensorChannel(
            update_frequency_hz=config.gimbal_encoder_update_frequency_hz,
            latency_s=config.gimbal_encoder_latency_s,
            noise_std=np.asarray(config.gimbal_encoder_noise_std_rad, dtype=float),
            resolution=np.asarray(config.gimbal_encoder_resolution_rad, dtype=float),
            rng=rngs[6],
        )
        self._gimbal_rate_encoder = _SensorChannel(
            update_frequency_hz=config.gimbal_rate_encoder_update_frequency_hz,
            latency_s=config.gimbal_rate_encoder_latency_s,
            noise_std=np.asarray(
                config.gimbal_rate_encoder_noise_std_rad_s, dtype=float
            ),
            resolution=np.zeros(2, dtype=float),
            rng=rngs[7],
        )

    def measure(
        self,
        time_s: float,
        physical_state: ArrayLike,
        actuator_state: ArrayLike,
        specific_force_body_m_s2: ArrayLike,
    ) -> SensorMeasurement3D:
        """Return the latest available 3D measurements at ``time_s``.

        Attitude noise, bias, and resolution are applied to Z-Y-X display Euler
        angles, then converted back to a normalized quaternion. The accelerometer
        input is specific force in body axes (gravity excluded).
        """
        state = np.asarray(physical_state, dtype=float)
        actuators = np.asarray(actuator_state, dtype=float)
        specific_force = np.asarray(specific_force_body_m_s2, dtype=float)
        if not np.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative.")
        if state.shape != (13,) or not np.all(np.isfinite(state)):
            raise ValueError("physical_state must contain thirteen finite values.")
        if actuators.shape != (5,) or not np.all(np.isfinite(actuators)):
            raise ValueError("actuator_state must contain five finite values.")
        if specific_force.shape != (3,) or not np.all(np.isfinite(specific_force)):
            raise ValueError(
                "specific_force_body_m_s2 must contain three finite values."
            )
        normalized_truth_attitude = normalize_quaternion(state[6:10])
        if self.config.is_ideal:
            measured_state = state.copy()
            measured_state[6:10] = normalized_truth_attitude
            return SensorMeasurement3D(
                measured_state,
                actuators.copy(),
                specific_force.copy(),
                np.full(16, time_s, dtype=float),
                np.full(5, time_s, dtype=float),
            )

        position, position_time = self._position.read(time_s, state[0:3])
        velocity, velocity_time = self._velocity.read(time_s, state[3:6])
        attitude_euler, attitude_time = self._attitude.read(
            time_s, quaternion_to_euler(normalized_truth_attitude)
        )
        measured_attitude = quaternion_from_euler(*attitude_euler)
        gyro, gyro_time = self._gyro.read(time_s, state[10:13])
        accelerometer, accelerometer_time = self._accelerometer.read(
            time_s, specific_force
        )

        thrust, thrust_time = self._thrust_encoder.read(
            time_s, np.array([actuators[0]], dtype=float)
        )
        gimbal, gimbal_time = self._gimbal_encoder.read(time_s, actuators[1:3])
        gimbal_rate, gimbal_rate_time = self._gimbal_rate_encoder.read(
            time_s, actuators[3:5]
        )
        measured_state = np.concatenate(
            (position, velocity, measured_attitude, gyro)
        )
        measured_actuators = np.concatenate((thrust, gimbal, gimbal_rate))
        physical_sample_times = np.concatenate(
            (
                np.full(3, position_time),
                np.full(3, velocity_time),
                np.full(4, attitude_time),
                np.full(3, gyro_time),
                np.full(3, accelerometer_time),
            )
        )
        actuator_sample_times = np.array(
            [
                thrust_time,
                gimbal_time,
                gimbal_time,
                gimbal_rate_time,
                gimbal_rate_time,
            ],
            dtype=float,
        )
        return SensorMeasurement3D(
            measured_state,
            measured_actuators,
            accelerometer,
            physical_sample_times,
            actuator_sample_times,
        )
