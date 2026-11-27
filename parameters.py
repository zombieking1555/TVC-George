"""Configurable SI-unit parameters for the planar vehicle model."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from controller import StateFeedbackController
from references import ReferenceTrajectory

Vector2 = NDArray[np.float64]


def _vector2(value: tuple[float, float], name: str) -> Vector2:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain two finite values.")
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
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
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
