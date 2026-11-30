"""Configurable SI-unit parameters for the planar vehicle model."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from attitude import quaternion_from_euler
from controller import StateFeedbackController
from references import ReferenceTrajectory
from references_3d import ReferenceState3D

Vector2 = NDArray[np.float64]
Vector3 = NDArray[np.float64]


def _vector2(value: tuple[float, float], name: str) -> Vector2:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain two finite values.")
    return vector


def _vector3(value: tuple[float, float, float], name: str) -> Vector3:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    return vector


@dataclass(frozen=True)
class VehicleParameters:
    """Rigid-body properties; body vectors use (x, z) axes in metres."""

    mass_kg: float = 1.0
    moment_of_inertia_kg_m2: float = 0.025
    center_of_mass_body_m: tuple[float, float] = (0.0, 0.0)
    propulsion_point_body_m: tuple[float, float] = (0.0, -0.20)
    body_dimensions_body_m: tuple[float, float] = (0.4, 0.5)

    def __post_init__(self) -> None:
        if not np.isfinite(self.mass_kg) or self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be finite and greater than zero.")
        if (
            not np.isfinite(self.moment_of_inertia_kg_m2)
            or self.moment_of_inertia_kg_m2 <= 0.0
        ):
            raise ValueError(
                "moment_of_inertia_kg_m2 must be finite and greater than zero."
            )
        _vector2(self.center_of_mass_body_m, "center_of_mass_body_m")
        _vector2(self.propulsion_point_body_m, "propulsion_point_body_m")
        dimensions = _vector2(self.body_dimensions_body_m, "body_dimensions_body_m")
        if np.any(dimensions <= 0.0):
            raise ValueError("body_dimensions_body_m values must be greater than zero.")
        half_dimensions = dimensions / 2.0
        for name, point in (
            ("center_of_mass_body_m", self.center_of_mass_body_m),
            ("propulsion_point_body_m", self.propulsion_point_body_m),
        ):
            if np.any(np.abs(_vector2(point, name)) > half_dimensions):
                raise ValueError(f"{name} must be inside body_dimensions_body_m.")

    @property
    def propulsion_offset_from_com_body_m(self) -> Vector2:
        """Return r from the center of mass to the thrust application point."""
        return (
            np.asarray(self.propulsion_point_body_m, dtype=float)
            - np.asarray(self.center_of_mass_body_m, dtype=float)
        )


@dataclass(frozen=True)
class VehicleParameters3D:
    """3D rigid-body properties in right-handed body axes (x, y, z), metres."""

    mass_kg: float = 1.0
    body_dimensions_body_m: tuple[float, float, float] = (0.11, 0.11, 0.30)
    center_of_mass_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    propulsion_point_body_m: tuple[float, float, float] = (0.0, 0.0, -0.20)
    propeller_radius_m: float = 0.11
    inertia_tensor_body_kg_m2: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.mass_kg) or self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be finite and greater than zero.")
        dimensions = _vector3(self.body_dimensions_body_m, "body_dimensions_body_m")
        if np.any(dimensions <= 0.0):
            raise ValueError("body_dimensions_body_m values must be greater than zero.")
        if not np.isfinite(self.propeller_radius_m) or self.propeller_radius_m <= 0.0:
            raise ValueError("propeller_radius_m must be finite and greater than zero.")
        center_of_mass = _vector3(
            self.center_of_mass_body_m, "center_of_mass_body_m"
        )
        _vector3(self.propulsion_point_body_m, "propulsion_point_body_m")

        inertia = self.inertia_tensor_body_kg_m2
        if inertia is None:
            if not np.allclose(center_of_mass, 0.0, atol=1e-12):
                raise ValueError(
                    "A supplied inertia tensor is required when the COM is offset "
                    "from the uniform cuboid center."
                )
            x_m, y_m, z_m = dimensions
            inertia_matrix = np.diag(
                [
                    self.mass_kg * (y_m**2 + z_m**2) / 12.0,
                    self.mass_kg * (x_m**2 + z_m**2) / 12.0,
                    self.mass_kg * (x_m**2 + y_m**2) / 12.0,
                ]
            )
            object.__setattr__(
                self,
                "inertia_tensor_body_kg_m2",
                tuple(tuple(float(value) for value in row) for row in inertia_matrix),
            )
        else:
            inertia_matrix = np.asarray(inertia, dtype=float)
            if inertia_matrix.shape != (3, 3) or not np.all(np.isfinite(inertia_matrix)):
                raise ValueError("inertia_tensor_body_kg_m2 must be a finite 3x3 matrix.")
            if not np.allclose(inertia_matrix, inertia_matrix.T, atol=1e-12):
                raise ValueError("inertia_tensor_body_kg_m2 must be symmetric.")
            if np.min(np.linalg.eigvalsh(inertia_matrix)) <= 0.0:
                raise ValueError("inertia_tensor_body_kg_m2 must be positive definite.")
            object.__setattr__(
                self,
                "inertia_tensor_body_kg_m2",
                tuple(
                    tuple(float(value) for value in row)
                    for row in inertia_matrix
                ),
            )


@dataclass(frozen=True)
class ActuatorParameters3D:
    """Limits, command conditioning, and response times for thrust and two gimbals."""

    minimum_thrust_n: float = 0.0
    maximum_thrust_n: float = 20.0
    thrust_response_lag_s: float = 0.10
    minimum_gimbal_angle_rad: tuple[float, float] = (
        -np.deg2rad(15.0),
        -np.deg2rad(15.0),
    )
    maximum_gimbal_angle_rad: tuple[float, float] = (
        np.deg2rad(15.0),
        np.deg2rad(15.0),
    )
    gimbal_response_lag_s: tuple[float, float] = (0.05, 0.05)
    maximum_gimbal_angular_velocity_rad_s: tuple[float, float] = (
        np.deg2rad(270.0),
        np.deg2rad(270.0),
    )
    maximum_gimbal_angular_acceleration_rad_s2: tuple[float, float] = (
        np.deg2rad(720.0),
        np.deg2rad(720.0),
    )
    gimbal_deadband_rad: tuple[float, float] = (0.0, 0.0)
    gimbal_position_resolution_rad: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.minimum_thrust_n)
            or not np.isfinite(self.maximum_thrust_n)
            or self.minimum_thrust_n < 0.0
            or self.maximum_thrust_n <= self.minimum_thrust_n
        ):
            raise ValueError(
                "Thrust limits must be finite, non-negative, and strictly ordered."
            )
        if (
            not np.isfinite(self.thrust_response_lag_s)
            or self.thrust_response_lag_s <= 0.0
        ):
            raise ValueError("thrust_response_lag_s must be finite and positive.")
        for name, value in (
            ("minimum_gimbal_angle_rad", self.minimum_gimbal_angle_rad),
            ("maximum_gimbal_angle_rad", self.maximum_gimbal_angle_rad),
            ("gimbal_response_lag_s", self.gimbal_response_lag_s),
            (
                "maximum_gimbal_angular_velocity_rad_s",
                self.maximum_gimbal_angular_velocity_rad_s,
            ),
            (
                "maximum_gimbal_angular_acceleration_rad_s2",
                self.maximum_gimbal_angular_acceleration_rad_s2,
            ),
            ("gimbal_deadband_rad", self.gimbal_deadband_rad),
            ("gimbal_position_resolution_rad", self.gimbal_position_resolution_rad),
        ):
            vector = _vector2(value, name)
            if name in (
                "gimbal_response_lag_s",
                "maximum_gimbal_angular_velocity_rad_s",
                "maximum_gimbal_angular_acceleration_rad_s2",
            ) and np.any(vector <= 0.0):
                raise ValueError(f"{name} values must be finite and positive.")
            if name in (
                "gimbal_deadband_rad",
                "gimbal_position_resolution_rad",
            ) and np.any(vector < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        if np.any(
            np.asarray(self.minimum_gimbal_angle_rad, dtype=float)
            >= np.asarray(self.maximum_gimbal_angle_rad, dtype=float)
        ):
            raise ValueError("Gimbal angle limits must be strictly ordered per axis.")


@dataclass(frozen=True)
class SensorConfig:
    """Noise, resolution, update rate, and latency for sensor channels."""

    position_noise_std_m: tuple[float, float] = (0.0, 0.0)
    position_resolution_m: tuple[float, float] = (0.0, 0.0)
    position_update_frequency_hz: float = np.inf
    position_latency_s: float = 0.0
    velocity_noise_std_m_s: tuple[float, float] = (0.0, 0.0)
    velocity_resolution_m_s: tuple[float, float] = (0.0, 0.0)
    velocity_update_frequency_hz: float = np.inf
    velocity_latency_s: float = 0.0
    attitude_noise_std_rad: float = 0.0
    attitude_resolution_rad: float = 0.0
    attitude_update_frequency_hz: float = np.inf
    attitude_latency_s: float = 0.0
    gyro_noise_std_rad_s: float = 0.0
    gyro_bias_rad_s: float = 0.0
    gyro_bias_drift_std_rad_s_sqrt_s: float = 0.0
    gyro_update_frequency_hz: float = np.inf
    gyro_latency_s: float = 0.0
    thrust_encoder_noise_std_n: float = 0.0
    thrust_encoder_resolution_n: float = 0.0
    thrust_encoder_update_frequency_hz: float = np.inf
    thrust_encoder_latency_s: float = 0.0
    gimbal_encoder_noise_std_rad: float = 0.0
    gimbal_encoder_resolution_rad: float = 0.0
    gimbal_encoder_update_frequency_hz: float = np.inf
    gimbal_encoder_latency_s: float = 0.0
    gimbal_rate_encoder_noise_std_rad_s: float = 0.0
    gimbal_rate_encoder_update_frequency_hz: float = np.inf
    gimbal_rate_encoder_latency_s: float = 0.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("position_noise_std_m", self.position_noise_std_m),
            ("position_resolution_m", self.position_resolution_m),
            ("velocity_noise_std_m_s", self.velocity_noise_std_m_s),
            ("velocity_resolution_m_s", self.velocity_resolution_m_s),
        ):
            vector = _vector2(value, name)
            if np.any(vector < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name, value in (
            ("attitude_noise_std_rad", self.attitude_noise_std_rad),
            ("attitude_resolution_rad", self.attitude_resolution_rad),
            ("gyro_noise_std_rad_s", self.gyro_noise_std_rad_s),
            ("gyro_bias_drift_std_rad_s_sqrt_s", self.gyro_bias_drift_std_rad_s_sqrt_s),
            ("thrust_encoder_noise_std_n", self.thrust_encoder_noise_std_n),
            ("thrust_encoder_resolution_n", self.thrust_encoder_resolution_n),
            ("gimbal_encoder_noise_std_rad", self.gimbal_encoder_noise_std_rad),
            ("gimbal_encoder_resolution_rad", self.gimbal_encoder_resolution_rad),
            ("gimbal_rate_encoder_noise_std_rad_s", self.gimbal_rate_encoder_noise_std_rad_s),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not np.isfinite(self.gyro_bias_rad_s):
            raise ValueError("gyro_bias_rad_s must be finite.")
        for name, value in (
            ("position_update_frequency_hz", self.position_update_frequency_hz),
            ("velocity_update_frequency_hz", self.velocity_update_frequency_hz),
            ("attitude_update_frequency_hz", self.attitude_update_frequency_hz),
            ("gyro_update_frequency_hz", self.gyro_update_frequency_hz),
            ("thrust_encoder_update_frequency_hz", self.thrust_encoder_update_frequency_hz),
            ("gimbal_encoder_update_frequency_hz", self.gimbal_encoder_update_frequency_hz),
            ("gimbal_rate_encoder_update_frequency_hz", self.gimbal_rate_encoder_update_frequency_hz),
        ):
            if np.isnan(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive.")
        for name, value in (
            ("position_latency_s", self.position_latency_s),
            ("velocity_latency_s", self.velocity_latency_s),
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
        """Whether every channel reports perfect, immediate measurements."""
        return (
            all(value == 0.0 for value in self.position_noise_std_m)
            and all(value == 0.0 for value in self.position_resolution_m)
            and np.isinf(self.position_update_frequency_hz)
            and self.position_latency_s == 0.0
            and all(value == 0.0 for value in self.velocity_noise_std_m_s)
            and all(value == 0.0 for value in self.velocity_resolution_m_s)
            and np.isinf(self.velocity_update_frequency_hz)
            and self.velocity_latency_s == 0.0
            and self.attitude_noise_std_rad == 0.0
            and self.attitude_resolution_rad == 0.0
            and np.isinf(self.attitude_update_frequency_hz)
            and self.attitude_latency_s == 0.0
            and self.gyro_noise_std_rad_s == 0.0
            and self.gyro_bias_rad_s == 0.0
            and self.gyro_bias_drift_std_rad_s_sqrt_s == 0.0
            and np.isinf(self.gyro_update_frequency_hz)
            and self.gyro_latency_s == 0.0
            and self.thrust_encoder_noise_std_n == 0.0
            and self.thrust_encoder_resolution_n == 0.0
            and np.isinf(self.thrust_encoder_update_frequency_hz)
            and self.thrust_encoder_latency_s == 0.0
            and self.gimbal_encoder_noise_std_rad == 0.0
            and self.gimbal_encoder_resolution_rad == 0.0
            and np.isinf(self.gimbal_encoder_update_frequency_hz)
            and self.gimbal_encoder_latency_s == 0.0
            and self.gimbal_rate_encoder_noise_std_rad_s == 0.0
            and np.isinf(self.gimbal_rate_encoder_update_frequency_hz)
            and self.gimbal_rate_encoder_latency_s == 0.0
        )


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


@dataclass(frozen=True)
class DisturbanceConfig:
    """External world-frame forces and body torque applied by the plant."""

    enabled: bool = False
    constant_force_world_n: tuple[float, float] = (0.0, 0.0)
    periodic_force_amplitude_world_n: tuple[float, float] = (0.0, 0.0)
    periodic_force_period_s: float = 10.0
    constant_torque_nm: float = 0.0
    periodic_torque_amplitude_nm: float = 0.0
    periodic_torque_period_s: float = 10.0
    stochastic_force_std_n: tuple[float, float] = (0.0, 0.0)
    stochastic_torque_std_nm: float = 0.0
    stochastic_update_frequency_hz: float = 10.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("constant_force_world_n", self.constant_force_world_n),
            ("periodic_force_amplitude_world_n", self.periodic_force_amplitude_world_n),
            ("stochastic_force_std_n", self.stochastic_force_std_n),
        ):
            vector = _vector2(value, name)
            if name == "stochastic_force_std_n" and np.any(vector < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name, value in (
            ("periodic_force_period_s", self.periodic_force_period_s),
            ("periodic_torque_period_s", self.periodic_torque_period_s),
            ("stochastic_update_frequency_hz", self.stochastic_update_frequency_hz),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name, value in (
            ("constant_torque_nm", self.constant_torque_nm),
            ("periodic_torque_amplitude_nm", self.periodic_torque_amplitude_nm),
            ("stochastic_torque_std_nm", self.stochastic_torque_std_nm),
        ):
            if not np.isfinite(value) or (
                name == "stochastic_torque_std_nm" and value < 0.0
            ):
                expectation = (
                    "finite and non-negative"
                    if name == "stochastic_torque_std_nm"
                    else "finite"
                )
                raise ValueError(f"{name} must be {expectation}.")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer.")


@dataclass(frozen=True)
class ModelMismatchConfig:
    """Actual-plant offsets from the nominal parameters used by controllers."""

    enabled: bool = False
    mass_scale: float = 1.0
    inertia_scale: float = 1.0
    thrust_scale: float = 1.0
    center_of_mass_offset_body_m: tuple[float, float] = (0.0, 0.0)
    translational_damping_n_s_m: float = 0.0
    rotational_damping_nm_s_rad: float = 0.0
    actual_gimbal_actuator_lag_s: float | None = None
    actual_thrust_response_lag_s: float | None = None
    actual_maximum_gimbal_angular_velocity_rad_s: float | None = None
    actual_maximum_gimbal_angular_acceleration_rad_s2: float | None = None
    actual_gimbal_position_resolution_rad: float | None = None
    actual_gimbal_deadband_rad: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.mass_scale) or self.mass_scale <= 0.0:
            raise ValueError("mass_scale must be finite and positive.")
        if not np.isfinite(self.inertia_scale) or self.inertia_scale <= 0.0:
            raise ValueError("inertia_scale must be finite and positive.")
        if not np.isfinite(self.thrust_scale) or self.thrust_scale <= 0.0:
            raise ValueError("thrust_scale must be finite and positive.")
        _vector2(self.center_of_mass_offset_body_m, "center_of_mass_offset_body_m")
        for name, value in (
            ("translational_damping_n_s_m", self.translational_damping_n_s_m),
            ("rotational_damping_nm_s_rad", self.rotational_damping_nm_s_rad),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name, value in (
            ("actual_gimbal_actuator_lag_s", self.actual_gimbal_actuator_lag_s),
            ("actual_thrust_response_lag_s", self.actual_thrust_response_lag_s),
            (
                "actual_gimbal_position_resolution_rad",
                self.actual_gimbal_position_resolution_rad,
            ),
            ("actual_gimbal_deadband_rad", self.actual_gimbal_deadband_rad),
        ):
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative.")
        for name, value in (
            (
                "actual_maximum_gimbal_angular_velocity_rad_s",
                self.actual_maximum_gimbal_angular_velocity_rad_s,
            ),
            (
                "actual_maximum_gimbal_angular_acceleration_rad_s2",
                self.actual_maximum_gimbal_angular_acceleration_rad_s2,
            ),
        ):
            if value is not None and (np.isnan(value) or value < 0.0):
                raise ValueError(f"{name} must be non-negative.")


@dataclass(frozen=True)
class SimulationConfig:
    """Initial conditions, propulsion input, optional state feedback, and solver settings."""

    duration_s: float = 5.0
    output_step_s: float = 0.02
    initial_position_world_m: tuple[float, float] = (0.0, 0.0)
    initial_velocity_world_m_s: tuple[float, float] = (0.0, 0.0)
    initial_angle_rad: float = 0.0
    initial_angular_velocity_rad_s: float = 0.0
    thrust_magnitude_n: float = 12.0
    gimbal_angle_rad: float = 0.0
    controller: StateFeedbackController | None = None
    reference_trajectory: ReferenceTrajectory | None = None
    gravity_m_s2: float = 9.81
    relative_tolerance: float = 1e-8
    absolute_tolerance: float = 1e-10
    minimum_thrust_n: float = 0.0
    maximum_thrust_n: float = np.inf
    maximum_gimbal_angular_velocity_rad_s: float = np.inf
    gimbal_actuator_lag_s: float = 0.0
    thrust_response_lag_s: float = 0.0
    maximum_gimbal_angular_acceleration_rad_s2: float = np.inf
    gimbal_position_resolution_rad: float = 0.0
    gimbal_deadband_rad: float = 0.0
    minimum_gimbal_angle_rad: float = -np.inf
    maximum_gimbal_angle_rad: float = np.inf
    sensor_config: SensorConfig = field(default_factory=SensorConfig)
    estimator_config: EstimatorConfig = field(default_factory=EstimatorConfig)
    disturbance_config: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    model_mismatch: ModelMismatchConfig = field(default_factory=ModelMismatchConfig)

    def __post_init__(self) -> None:
        positive_values = {
            "duration_s": self.duration_s,
            "output_step_s": self.output_step_s,
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
        }
        for name, value in positive_values.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero.")
        if not np.isfinite(self.thrust_magnitude_n) or self.thrust_magnitude_n < 0:
            raise ValueError("thrust_magnitude_n must be finite and non-negative.")
        if not np.isfinite(self.minimum_thrust_n) or self.minimum_thrust_n < 0.0:
            raise ValueError("minimum_thrust_n must be finite and non-negative.")
        if (
            np.isnan(self.maximum_thrust_n)
            or self.maximum_thrust_n < self.minimum_thrust_n
        ):
            raise ValueError(
                "maximum_thrust_n must be greater than or equal to minimum_thrust_n."
            )
        if (
            np.isnan(self.maximum_gimbal_angular_velocity_rad_s)
            or self.maximum_gimbal_angular_velocity_rad_s < 0.0
        ):
            raise ValueError(
                "maximum_gimbal_angular_velocity_rad_s must be non-negative."
            )
        if (
            np.isnan(self.maximum_gimbal_angular_acceleration_rad_s2)
            or self.maximum_gimbal_angular_acceleration_rad_s2 < 0.0
        ):
            raise ValueError(
                "maximum_gimbal_angular_acceleration_rad_s2 must be non-negative."
            )
        for name, value in (
            ("gimbal_actuator_lag_s", self.gimbal_actuator_lag_s),
            ("thrust_response_lag_s", self.thrust_response_lag_s),
            ("gimbal_position_resolution_rad", self.gimbal_position_resolution_rad),
            ("gimbal_deadband_rad", self.gimbal_deadband_rad),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if (
            np.isnan(self.minimum_gimbal_angle_rad)
            or np.isnan(self.maximum_gimbal_angle_rad)
            or self.minimum_gimbal_angle_rad > self.maximum_gimbal_angle_rad
        ):
            raise ValueError(
                "Gimbal angle limits must be ordered and cannot be NaN."
            )
        if not np.isfinite(self.gravity_m_s2) or self.gravity_m_s2 < 0:
            raise ValueError("gravity_m_s2 must be finite and non-negative.")
        if self.reference_trajectory is not None and not callable(self.reference_trajectory):
            raise ValueError("reference_trajectory must be callable.")
        angles_and_rates = (
            self.initial_angle_rad,
            self.initial_angular_velocity_rad_s,
            self.gimbal_angle_rad,
        )
        if not all(np.isfinite(value) for value in angles_and_rates):
            raise ValueError("Initial angles, angular velocity, and gimbal angle must be finite.")
        _vector2(self.initial_position_world_m, "initial_position_world_m")
        _vector2(self.initial_velocity_world_m_s, "initial_velocity_world_m_s")


@dataclass(frozen=True)
class SimulationConfig3D:
    """3D initial/reference states and sampled-simulation settings."""

    duration_s: float = 8.0
    control_period_s: float = 0.05
    integration_step_s: float = 0.005
    lqr_control_period_s: float = 0.01
    gravity_m_s2: float = 9.81
    nmpc_horizon_steps: int = 6
    nmpc_control_hold_steps: int = 2
    nmpc_max_iterations: int = 8
    initial_state: ReferenceState3D = field(
        default_factory=lambda: ReferenceState3D(
            position_world_m=(0.04, -0.03, 0.0),
            velocity_world_m_s=(0.00, 0.00, 0.00),
            attitude_quaternion_wxyz=tuple(
                quaternion_from_euler(0.0, 0.00, 0.05)
            ),
            angular_velocity_body_rad_s=(0.01, -0.01, 0.005),
        )
    )
    reference_state: ReferenceState3D = field(
        default_factory=lambda: ReferenceState3D(
            position_world_m=(0.0, 0.0, 1.0)
        )
    )
    initial_actuator_state: tuple[float, float, float, float, float] = (
        9.81,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    sensor_config: SensorConfig3D = field(default_factory=SensorConfig3D)
    actuator_parameters: ActuatorParameters3D = field(
        default_factory=ActuatorParameters3D
    )
    profile_name: str = "ideal"

    def __post_init__(self) -> None:
        for name, value in (
            ("duration_s", self.duration_s),
            ("control_period_s", self.control_period_s),
            ("integration_step_s", self.integration_step_s),
            ("lqr_control_period_s", self.lqr_control_period_s),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero.")
        if not np.isfinite(self.gravity_m_s2) or self.gravity_m_s2 < 0.0:
            raise ValueError("gravity_m_s2 must be finite and non-negative.")
        if self.nmpc_horizon_steps < 2:
            raise ValueError("nmpc_horizon_steps must be at least two.")
        if self.nmpc_control_hold_steps < 1:
            raise ValueError("nmpc_control_hold_steps must be positive.")
        if self.nmpc_max_iterations < 1:
            raise ValueError("nmpc_max_iterations must be positive.")
        if not isinstance(self.initial_state, ReferenceState3D):
            raise ValueError("initial_state must be a ReferenceState3D.")
        if not isinstance(self.reference_state, ReferenceState3D):
            raise ValueError("reference_state must be a ReferenceState3D.")
        actuator_state = np.asarray(self.initial_actuator_state, dtype=float)
        if actuator_state.shape not in ((3,), (5,)) or not np.all(
            np.isfinite(actuator_state)
        ):
            raise ValueError(
                "initial_actuator_state must contain finite thrust, two gimbal "
                "angles, and optionally two gimbal rates."
            )
        if actuator_state.shape == (3,):
            actuator_state = np.concatenate((actuator_state, np.zeros(2)))
        object.__setattr__(
            self,
            "initial_actuator_state",
            tuple(float(value) for value in actuator_state),
        )
        if not isinstance(self.sensor_config, SensorConfig3D):
            raise ValueError("sensor_config must be a SensorConfig3D.")
        if not isinstance(self.actuator_parameters, ActuatorParameters3D):
            raise ValueError("actuator_parameters must be an ActuatorParameters3D.")
        if not isinstance(self.profile_name, str) or not self.profile_name:
            raise ValueError("profile_name must be a non-empty string.")


def simulation_profile_3d(name: str, **overrides: object) -> SimulationConfig3D:
    """Create ideal or mild 3D settings using the planar mild sensor behavior."""
    if name == "ideal":
        profile: dict[str, object] = {}
    elif name == "mild":
        profile = {
            "sensor_config": SensorConfig3D(
                position_noise_std_m=(0.01, 0.01, 0.01),
                position_update_frequency_hz=25.0,
                position_latency_s=0.025,
                velocity_noise_std_m_s=(0.02, 0.02, 0.02),
                velocity_update_frequency_hz=25.0,
                velocity_latency_s=0.025,
                attitude_noise_std_rad=(np.deg2rad(0.3),) * 3,
                attitude_update_frequency_hz=50.0,
                attitude_latency_s=0.01,
                gyro_noise_std_rad_s=(0.01, 0.01, 0.01),
                gyro_bias_rad_s=(0.005, 0.005, 0.005),
                gyro_bias_drift_std_rad_s_sqrt_s=(0.0005, 0.0005, 0.0005),
                gyro_update_frequency_hz=100.0,
                gyro_latency_s=0.005,
                thrust_encoder_noise_std_n=0.03,
                gimbal_encoder_noise_std_rad=(np.deg2rad(0.08),) * 2,
                gimbal_encoder_update_frequency_hz=100.0,
                gimbal_encoder_latency_s=0.005,
                gimbal_rate_encoder_noise_std_rad_s=(0.02, 0.02),
                gimbal_rate_encoder_update_frequency_hz=100.0,
                gimbal_rate_encoder_latency_s=0.005,
                random_seed=81,
            ),
            "actuator_parameters": ActuatorParameters3D(
                gimbal_deadband_rad=(np.deg2rad(0.05),) * 2,
                gimbal_position_resolution_rad=(np.deg2rad(0.1),) * 2,
            ),
        }
    else:
        raise ValueError("3D profile must be either 'ideal' or 'mild'.")
    profile["profile_name"] = name
    return SimulationConfig3D(**(profile | overrides))


def simulation_profile(name: str, **overrides: object) -> SimulationConfig:
    """Create ideal, mild, moderate, or strong repeatable simulation settings."""
    profiles = {
        "ideal": {},
        "mild": {
            "gimbal_actuator_lag_s": 0.05,
            "thrust_response_lag_s": 0.10,
            "maximum_gimbal_angular_velocity_rad_s": 2.6,
            "maximum_gimbal_angular_acceleration_rad_s2": 12.5,
            "minimum_gimbal_angle_rad": -np.deg2rad(15.0),
            "maximum_gimbal_angle_rad": np.deg2rad(15.0),
            "sensor_config": SensorConfig(
                position_noise_std_m=(0.01, 0.01),
                position_update_frequency_hz=25.0,
                position_latency_s=0.025,
                velocity_noise_std_m_s=(0.02, 0.02),
                velocity_update_frequency_hz=25.0,
                velocity_latency_s=0.025,
                attitude_noise_std_rad=np.deg2rad(0.3),
                attitude_update_frequency_hz=50.0,
                attitude_latency_s=0.01,
                gyro_noise_std_rad_s=0.01,
                gyro_bias_rad_s=0.005,
                gyro_bias_drift_std_rad_s_sqrt_s=0.0005,
                gyro_update_frequency_hz=100.0,
                gyro_latency_s=0.005,
                thrust_encoder_noise_std_n=0.03,
                gimbal_encoder_noise_std_rad=np.deg2rad(0.08),
                gimbal_encoder_update_frequency_hz=100.0,
                gimbal_encoder_latency_s=0.005,
                gimbal_rate_encoder_noise_std_rad_s=0.02,
                gimbal_rate_encoder_update_frequency_hz=100.0,
                random_seed=81,
            ),
            "estimator_config": EstimatorConfig(enabled=True),
            "disturbance_config": DisturbanceConfig(
                enabled=True,
                constant_force_world_n=(0.01, -0.01),
                periodic_force_amplitude_world_n=(0.1, 0.1),
                periodic_force_period_s=8.0,
                constant_torque_nm=0.005,
                periodic_torque_amplitude_nm=0.01,
                periodic_torque_period_s=6.0,
                stochastic_force_std_n=(0.02, 0.02),
                stochastic_torque_std_nm=0.003,
                stochastic_update_frequency_hz=20.0,
                random_seed=314,
            ),
            "model_mismatch": ModelMismatchConfig(
                enabled=True,
                mass_scale=1.00,
                inertia_scale=1.02,
                thrust_scale=0.99,
                center_of_mass_offset_body_m=(0.002, 0.0),
                translational_damping_n_s_m=0.02,
                rotational_damping_nm_s_rad=0.001,
                actual_gimbal_actuator_lag_s=0.06,
                actual_thrust_response_lag_s=0.12,
                actual_maximum_gimbal_angular_velocity_rad_s=2.5,
                actual_maximum_gimbal_angular_acceleration_rad_s2=12.0,
                actual_gimbal_position_resolution_rad=np.deg2rad(0.1),
                actual_gimbal_deadband_rad=np.deg2rad(0.05),
            ),
        },
        "moderate": {
            "gimbal_actuator_lag_s": 0.08,
            "thrust_response_lag_s": 0.15,
            "maximum_gimbal_angular_velocity_rad_s": 1.8,
            "maximum_gimbal_angular_acceleration_rad_s2": 8.0,
            "minimum_gimbal_angle_rad": -np.deg2rad(15.0),
            "maximum_gimbal_angle_rad": np.deg2rad(15.0),
            "sensor_config": SensorConfig(
                position_noise_std_m=(0.025, 0.025),
                position_update_frequency_hz=15.0,
                position_latency_s=0.05,
                velocity_noise_std_m_s=(0.05, 0.05),
                velocity_update_frequency_hz=15.0,
                velocity_latency_s=0.05,
                attitude_noise_std_rad=np.deg2rad(0.7),
                attitude_update_frequency_hz=30.0,
                attitude_latency_s=0.02,
                gyro_noise_std_rad_s=0.02,
                gyro_bias_rad_s=0.01,
                gyro_bias_drift_std_rad_s_sqrt_s=0.001,
                gyro_update_frequency_hz=80.0,
                gyro_latency_s=0.01,
                thrust_encoder_noise_std_n=0.06,
                gimbal_encoder_noise_std_rad=np.deg2rad(0.15),
                gimbal_encoder_update_frequency_hz=80.0,
                gimbal_encoder_latency_s=0.01,
                gimbal_rate_encoder_noise_std_rad_s=0.04,
                gimbal_rate_encoder_update_frequency_hz=80.0,
                random_seed=81,
            ),
            "estimator_config": EstimatorConfig(enabled=True),
            "disturbance_config": DisturbanceConfig(
                enabled=True,
                constant_force_world_n=(0.1, -0.06),
                periodic_force_amplitude_world_n=(0.2, 0.2),
                periodic_force_period_s=8.0,
                constant_torque_nm=0.01,
                periodic_torque_amplitude_nm=0.02,
                periodic_torque_period_s=6.0,
                stochastic_force_std_n=(0.04, 0.04),
                stochastic_torque_std_nm=0.006,
                stochastic_update_frequency_hz=20.0,
                random_seed=314,
            ),
            "model_mismatch": ModelMismatchConfig(
                enabled=True,
                mass_scale=1.05,
                inertia_scale=1.10,
                thrust_scale=1.03,
                center_of_mass_offset_body_m=(0.005, 0.0),
                translational_damping_n_s_m=0.05,
                rotational_damping_nm_s_rad=0.002,
                actual_gimbal_actuator_lag_s=0.10,
                actual_thrust_response_lag_s=0.18,
                actual_maximum_gimbal_angular_velocity_rad_s=1.6,
                actual_maximum_gimbal_angular_acceleration_rad_s2=7.5,
                actual_gimbal_position_resolution_rad=np.deg2rad(0.2),
                actual_gimbal_deadband_rad=np.deg2rad(0.1),
            ),
        },
        "strong": {
            "gimbal_actuator_lag_s": 0.12,
            "thrust_response_lag_s": 0.25,
            "maximum_gimbal_angular_velocity_rad_s": 1.2,
            "maximum_gimbal_angular_acceleration_rad_s2": 5.0,
            "minimum_gimbal_angle_rad": -np.deg2rad(15.0),
            "maximum_gimbal_angle_rad": np.deg2rad(15.0),
            "sensor_config": SensorConfig(
                position_noise_std_m=(0.05, 0.05),
                position_update_frequency_hz=10.0,
                position_latency_s=0.1,
                velocity_noise_std_m_s=(0.1, 0.1),
                velocity_update_frequency_hz=10.0,
                velocity_latency_s=0.1,
                attitude_noise_std_rad=np.deg2rad(1.5),
                attitude_update_frequency_hz=20.0,
                attitude_latency_s=0.05,
                gyro_noise_std_rad_s=0.04,
                gyro_bias_rad_s=0.02,
                gyro_bias_drift_std_rad_s_sqrt_s=0.002,
                gyro_update_frequency_hz=50.0,
                gyro_latency_s=0.02,
                thrust_encoder_noise_std_n=0.1,
                gimbal_encoder_noise_std_rad=np.deg2rad(0.3),
                gimbal_encoder_update_frequency_hz=50.0,
                gimbal_encoder_latency_s=0.02,
                gimbal_rate_encoder_noise_std_rad_s=0.08,
                gimbal_rate_encoder_update_frequency_hz=50.0,
                random_seed=81,
            ),
            "estimator_config": EstimatorConfig(enabled=True),
            "disturbance_config": DisturbanceConfig(
                enabled=True,
                constant_force_world_n=(0.2, -0.1),
                periodic_force_amplitude_world_n=(0.4, 0.4),
                periodic_force_period_s=8.0,
                constant_torque_nm=0.02,
                periodic_torque_amplitude_nm=0.04,
                periodic_torque_period_s=6.0,
                stochastic_force_std_n=(0.08, 0.08),
                stochastic_torque_std_nm=0.012,
                stochastic_update_frequency_hz=20.0,
                random_seed=314,
            ),
            "model_mismatch": ModelMismatchConfig(
                enabled=True,
                mass_scale=1.10,
                inertia_scale=1.20,
                thrust_scale=1.08,
                center_of_mass_offset_body_m=(0.01, 0.0),
                translational_damping_n_s_m=0.1,
                rotational_damping_nm_s_rad=0.004,
                actual_gimbal_actuator_lag_s=0.15,
                actual_thrust_response_lag_s=0.30,
                actual_maximum_gimbal_angular_velocity_rad_s=1.0,
                actual_maximum_gimbal_angular_acceleration_rad_s2=4.5,
                actual_gimbal_position_resolution_rad=np.deg2rad(0.5),
                actual_gimbal_deadband_rad=np.deg2rad(0.2),
            ),
        },
    }
    if name not in profiles:
        raise ValueError(
            "profile must be one of 'ideal', 'mild', 'moderate', or 'strong'."
        )
    return SimulationConfig(**(profiles[name] | overrides))
