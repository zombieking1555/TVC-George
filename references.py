"""Reference state values and simple time-varying reference trajectories."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from controller import wrapped_angle_error

StateArray = NDArray[np.float64]
ReferenceTrajectory = Callable[[float], "ReferenceState | StateArray"]


@dataclass(frozen=True)
class ReferenceState:
    """Desired planar state: x, z, vx, vz, theta, and omega in SI units."""

    x_m: float = 0.0
    z_m: float = 0.0
    vx_m_s: float = 0.0
    vz_m_s: float = 0.0
    theta_rad: float = 0.0
    omega_rad_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.as_array())):
            raise ValueError("Reference state values must all be finite.")

    def as_array(self) -> StateArray:
        """Return the reference in the established six-state ordering."""
        return np.array(
            [
                self.x_m,
                self.z_m,
                self.vx_m_s,
                self.vz_m_s,
                self.theta_rad,
                self.omega_rad_s,
            ],
            dtype=float,
        )


def stationary_reference(
    x_m: float = 0.0,
    z_m: float = 0.0,
    theta_rad: float = 0.0,
) -> ReferenceState:
    """Construct a stationary point at a chosen altitude and body attitude."""
    return ReferenceState(x_m=x_m, z_m=z_m, theta_rad=theta_rad)


def constant_reference(state: ReferenceState) -> ReferenceTrajectory:
    """Return a time-independent trajectory for the supplied reference."""
    return lambda _time_s: state


def linear_reference(
    start: ReferenceState,
    end: ReferenceState,
    duration_s: float,
) -> ReferenceTrajectory:
    """Create a linear interpolation between two reference states."""
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero.")
    start_vector = start.as_array()
    delta = end.as_array() - start_vector
    delta[4] = wrapped_angle_error(end.theta_rad, start.theta_rad)

    def trajectory(time_s: float) -> ReferenceState:
        if not np.isfinite(time_s):
            raise ValueError("Reference time must be finite.")
        fraction = float(np.clip(time_s / duration_s, 0.0, 1.0))
        values = start_vector + fraction * delta
        return ReferenceState(*values)

    return trajectory


def evaluate_reference(
    trajectory: ReferenceTrajectory | None,
    time_s: float,
    default: ReferenceState,
) -> StateArray:
    """Evaluate and validate a configured reference function or default."""
    value = default if trajectory is None else trajectory(time_s)
    if isinstance(value, ReferenceState):
        state = value.as_array()
    else:
        state = np.asarray(value, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("Reference trajectory must return six finite state values.")
    return state
