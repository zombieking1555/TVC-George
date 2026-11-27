"""Planar rigid-body equations of motion and thrust/torque calculations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from parameters import SimulationConfig, VehicleParameters

StateVector = NDArray[np.float64]
ControlVector = NDArray[np.float64]


@dataclass(frozen=True)
class DynamicsEvaluation:
    """Nonlinear model outputs for one state and actual control input."""

    state_derivative: StateVector
    thrust_world_n: NDArray[np.float64]
    net_force_world_n: NDArray[np.float64]
    net_torque_nm: float


def evaluate_dynamics(
    state: StateVector,
    control: ControlVector,
    vehicle: VehicleParameters,
    gravity_m_s2: float = 9.81,
) -> DynamicsEvaluation:
    """Evaluate xdot=f(x,u) from state [x,z,vx,vz,theta,omega] and
    control [thrust magnitude in N, gimbal angle in rad].

    This function is controller-independent and is the shared model interface
    for simulation, finite-difference analysis, and model-based controllers.
    """
    state = np.asarray(state, dtype=float)
    control = np.asarray(control, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("state must contain six finite values.")
    if control.shape != (2,) or not np.all(np.isfinite(control)):
        raise ValueError("control must contain finite [thrust, gimbal] values.")
    if control[0] < 0.0:
        raise ValueError("Thrust magnitude must be non-negative.")
    if not np.isfinite(gravity_m_s2) or gravity_m_s2 < 0.0:
        raise ValueError("gravity_m_s2 must be finite and non-negative.")

    thrust_magnitude_n, gimbal_angle_rad = control
    vx, vz, angle_rad, angular_velocity_rad_s = state[2], state[3], state[4], state[5]
    rotation = rotation_matrix_body_to_world(angle_rad)
    thrust_body_n = thrust_force_body(thrust_magnitude_n, gimbal_angle_rad)
    thrust_world_n = rotation @ thrust_body_n
    net_force_world_n = thrust_world_n + np.array(
        [0.0, -vehicle.mass_kg * gravity_m_s2], dtype=float
    )
    acceleration_world = net_force_world_n / vehicle.mass_kg

    torque_nm = thrust_torque_about_com_body(vehicle, thrust_body_n)
    angular_acceleration_rad_s2 = torque_nm / vehicle.moment_of_inertia_kg_m2
    derivative = np.array(
        [
            vx,
            vz,
            acceleration_world[0],
            acceleration_world[1],
            angular_velocity_rad_s,
            angular_acceleration_rad_s2,
        ],
        dtype=float,
    )
    return DynamicsEvaluation(
        derivative, thrust_world_n, net_force_world_n, torque_nm
    )


def rotation_matrix_body_to_world(angle_rad: float) -> NDArray[np.float64]:
    """Rotate a vector from body (x, z) axes into world (x, z) axes."""
    cosine = np.cos(angle_rad)
    sine = np.sin(angle_rad)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


def thrust_force_body(
    thrust_magnitude_n: float, gimbal_angle_rad: float
) -> NDArray[np.float64]:
    """Return thrust in body axes; zero gimbal points along body +z."""
    return thrust_magnitude_n * np.array(
        [np.sin(gimbal_angle_rad), np.cos(gimbal_angle_rad)], dtype=float
    )


def thrust_torque_about_com_body(
    vehicle: VehicleParameters, thrust_body_n: NDArray[np.float64]
) -> float:
    """Compute planar r x F moment about the COM, positive counter-clockwise."""
    rx, rz = vehicle.propulsion_offset_from_com_body_m
    fx, fz = thrust_body_n
    return float(rx * fz - rz * fx)


def state_derivative(
    _time_s: float,
    state: StateVector,
    vehicle: VehicleParameters,
    config: SimulationConfig,
) -> StateVector:
    """Backward-compatible derivative for fixed controls in a SimulationConfig.

    State-feedback control is evaluated by simulation.py, not by this physics
    module.
    """
    return evaluate_dynamics(
        state,
        np.array([config.thrust_magnitude_n, config.gimbal_angle_rad]),
        vehicle,
        config.gravity_m_s2,
    ).state_derivative
