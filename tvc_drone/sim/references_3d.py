"""Reference states for the 3D single-propeller vehicle."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tvc_drone.physics.attitude import normalize_quaternion


@dataclass(frozen=True)
class ReferenceState3D:
    """Desired 3D state using world position/velocity and body angular rate."""

    position_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_world_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_quaternion_wxyz: tuple[float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
    )
    angular_velocity_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name, value in (
            ("position_world_m", self.position_world_m),
            ("velocity_world_m_s", self.velocity_world_m_s),
            ("angular_velocity_body_rad_s", self.angular_velocity_body_rad_s),
        ):
            vector = np.asarray(value, dtype=float)
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name} must contain three finite values.")
            object.__setattr__(
                self, name, tuple(float(component) for component in vector)
            )
        quaternion = normalize_quaternion(self.attitude_quaternion_wxyz)
        object.__setattr__(
            self,
            "attitude_quaternion_wxyz",
            tuple(float(component) for component in quaternion),
        )

    def as_array(self) -> NDArray[np.float64]:
        """Return the physical state in the 13-state dynamics ordering."""
        return np.array(
            [
                *self.position_world_m,
                *self.velocity_world_m_s,
                *self.attitude_quaternion_wxyz,
                *self.angular_velocity_body_rad_s,
            ],
            dtype=float,
        )
