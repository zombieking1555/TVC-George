"""Quantitative tracking and handoff metrics for 3D simulation results."""

from dataclasses import dataclass

import numpy as np

from tvc_drone.physics.attitude import quaternion_error_rotation_vector
from tvc_drone.sim.simulation_3d import SimulationResult3D


@dataclass(frozen=True)
class EvaluationMetrics3D:
    position_rmse_world_m: tuple[float, float, float]
    position_rmse_m: float
    velocity_rmse_world_m_s: tuple[float, float, float]
    velocity_rmse_m_s: float
    attitude_rmse_rad: float
    maximum_attitude_error_rad: float
    maximum_angular_speed_rad_s: float
    handoff_time_s: float | None
    nmpc_updates: int
    lqr_updates: int


def evaluate_simulation_3d(result: SimulationResult3D) -> EvaluationMetrics3D:
    """Measure 3D tracking error and controller-mode transition timing."""
    count = result.time_s.size
    if count < 1:
        raise ValueError("3D simulation result must contain at least one sample.")
    if result.state.shape != (count, 13):
        raise ValueError("3D state history must contain thirteen values per sample.")
    if result.reference_state.shape != (count, 13):
        raise ValueError(
            "3D reference history must contain thirteen values per sample."
        )
    if result.controller_mode.shape != (count,):
        raise ValueError("3D controller mode history must contain one mode per sample.")
    if result.controller_updated is not None and (
        result.controller_updated.shape != (count,)
    ):
        raise ValueError("3D controller update history must contain one value per sample.")
    if (
        not np.all(np.isfinite(result.time_s))
        or not np.all(np.isfinite(result.state))
        or not np.all(np.isfinite(result.reference_state))
    ):
        raise ValueError("3D evaluation histories must contain only finite values.")

    position_error = result.state[:, :3] - result.reference_state[:, :3]
    velocity_error = result.state[:, 3:6] - result.reference_state[:, 3:6]
    attitude_error = np.vstack(
        [
            quaternion_error_rotation_vector(state[6:10], reference[6:10])
            for state, reference in zip(result.state, result.reference_state)
        ]
    )
    position_rmse = np.sqrt(np.mean(position_error**2, axis=0))
    velocity_rmse = np.sqrt(np.mean(velocity_error**2, axis=0))
    attitude_error_magnitude = np.linalg.norm(attitude_error, axis=1)
    angular_speed = np.linalg.norm(result.state[:, 10:13], axis=1)
    modes = result.controller_mode.astype(str)
    update_mask = (
        np.ones(count, dtype=bool)
        if result.controller_updated is None
        else result.controller_updated
    )
    handoff_time_s = None
    if np.any(modes == "NMPC") and np.any(modes == "LQR"):
        handoff_time_s = float(result.time_s[np.flatnonzero(modes == "LQR")[0]])

    return EvaluationMetrics3D(
        position_rmse_world_m=(
            float(position_rmse[0]),
            float(position_rmse[1]),
            float(position_rmse[2]),
        ),
        position_rmse_m=float(np.sqrt(np.mean(np.sum(position_error**2, axis=1)))),
        velocity_rmse_world_m_s=(
            float(velocity_rmse[0]),
            float(velocity_rmse[1]),
            float(velocity_rmse[2]),
        ),
        velocity_rmse_m_s=float(np.sqrt(np.mean(np.sum(velocity_error**2, axis=1)))),
        attitude_rmse_rad=float(np.sqrt(np.mean(attitude_error_magnitude**2))),
        maximum_attitude_error_rad=float(np.max(attitude_error_magnitude)),
        maximum_angular_speed_rad_s=float(np.max(angular_speed)),
        handoff_time_s=handoff_time_s,
        nmpc_updates=int(np.count_nonzero(update_mask & (modes == "NMPC"))),
        lqr_updates=int(np.count_nonzero(update_mask & (modes == "LQR"))),
    )
