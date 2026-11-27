"""State-feedback controller interface and angle-error helper."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class StateFeedbackController(Protocol):
    """Map a controller's feedback state and physical reference to real inputs."""

    @property
    def equilibrium_state(self) -> NDArray[np.float64]:
        """Return the state at which this controller was designed."""
        ...

    @property
    def equilibrium_input(self) -> NDArray[np.float64]:
        """Return the input required at the design operating point."""
        ...

    def command(
        self, state: NDArray[np.float64], reference_state: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return [thrust magnitude (N), gimbal angle (rad)].

        state may include dynamic actuator coordinates; reference_state retains
        the physical six-state ordering.
        """
        ...


def wrapped_angle_error(setpoint_rad: float, angle_rad: float) -> float:
    """Return shortest signed angular error in the range [-pi, pi)."""
    return float((setpoint_rad - angle_rad + np.pi) % (2.0 * np.pi) - np.pi)
