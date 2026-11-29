"""Free-flight integration for the 3D single-propeller vehicle model."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from attitude import normalize_quaternion, quaternion_to_euler
from parameters import VehicleParameters3D
from physics_3d import STATE_DIMENSION_3D, evaluate_dynamics_3d


@dataclass(frozen=True)
class FreeFlightResult3D:
    """Integrated 3D state history with derived visualization Euler angles."""

    time_s: NDArray[np.float64]
    state: NDArray[np.float64]

    @property
    def position_world_m(self) -> NDArray[np.float64]:
        return self.state[:, 0:3]

    @property
    def velocity_world_m_s(self) -> NDArray[np.float64]:
        return self.state[:, 3:6]

    @property
    def euler_angles_rad(self) -> NDArray[np.float64]:
        return np.vstack([quaternion_to_euler(value[6:10]) for value in self.state])


def integrate_free_flight_3d(
    vehicle: VehicleParameters3D,
    initial_state: ArrayLike,
    control: ArrayLike,
    duration_s: float,
    output_step_s: float,
    *,
    gravity_m_s2: float = 9.81,
    relative_tolerance: float = 1e-8,
    absolute_tolerance: float = 1e-10,
) -> FreeFlightResult3D:
    """Integrate a constant [thrust, gimbal_1, gimbal_2] command in free flight."""
    state = np.asarray(initial_state, dtype=float).copy()
    command = np.asarray(control, dtype=float)
    if state.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain thirteen finite values.")
    if command.shape != (3,) or not np.all(np.isfinite(command)):
        raise ValueError("control must contain three finite values.")
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero.")
    if not np.isfinite(output_step_s) or output_step_s <= 0.0:
        raise ValueError("output_step_s must be finite and greater than zero.")
    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance <= 0.0
        or not np.isfinite(absolute_tolerance)
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("Integration tolerances must be finite and positive.")

    state[6:10] = normalize_quaternion(state[6:10])
    sample_count = int(np.floor(duration_s / output_step_s))
    sample_times = output_step_s * np.arange(sample_count + 1, dtype=float)
    if sample_times[-1] < duration_s:
        sample_times = np.append(sample_times, duration_s)
    else:
        sample_times[-1] = duration_s

    solution = solve_ivp(
        lambda _time_s, value: evaluate_dynamics_3d(
            value, command, vehicle, gravity_m_s2
        ).state_derivative,
        (0.0, duration_s),
        state,
        t_eval=sample_times,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )
    if not solution.success:
        raise RuntimeError(f"3D numerical integration failed: {solution.message}")
    states = solution.y.T.copy()
    states[:, 6:10] = np.vstack(
        [normalize_quaternion(value) for value in states[:, 6:10]]
    )
    if states.shape != (sample_times.size, STATE_DIMENSION_3D):
        raise RuntimeError("3D integration returned an incomplete state history.")
    return FreeFlightResult3D(time_s=sample_times, state=states)
