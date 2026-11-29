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
    *,
    external_force_world_n: NDArray[np.float64] | None = None,
    external_torque_nm: float = 0.0,
    translational_damping_n_s_m: float = 0.0,
    rotational_damping_nm_s_rad: float = 0.0,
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
    if external_force_world_n is None:
        external_force = np.zeros(2, dtype=float)
    else:
        external_force = np.asarray(external_force_world_n, dtype=float)
        if external_force.shape != (2,) or not np.all(np.isfinite(external_force)):
            raise ValueError("external_force_world_n must contain two finite values.")
    if not np.isfinite(external_torque_nm):
        raise ValueError("external_torque_nm must be finite.")
    if (
        not np.isfinite(translational_damping_n_s_m)
        or translational_damping_n_s_m < 0.0
    ):
        raise ValueError("translational_damping_n_s_m must be finite and non-negative.")
    if (
        not np.isfinite(rotational_damping_nm_s_rad)
        or rotational_damping_nm_s_rad < 0.0
    ):
        raise ValueError("rotational_damping_nm_s_rad must be finite and non-negative.")

    thrust_magnitude_n, gimbal_angle_rad = control
    vx, vz, angle_rad, angular_velocity_rad_s = state[2], state[3], state[4], state[5]
    rotation = rotation_matrix_body_to_world(angle_rad)
    thrust_body_n = thrust_force_body(thrust_magnitude_n, gimbal_angle_rad)
    thrust_world_n = rotation @ thrust_body_n
    velocity_world = np.array([vx, vz], dtype=float)
    net_force_world_n = (
        thrust_world_n
        + np.array([0.0, -vehicle.mass_kg * gravity_m_s2], dtype=float)
        + external_force
        - translational_damping_n_s_m * velocity_world
    )
    acceleration_world = net_force_world_n / vehicle.mass_kg

    torque_nm = (
        thrust_torque_about_com_body(vehicle, thrust_body_n)
        + external_torque_nm
        - rotational_damping_nm_s_rad * angular_velocity_rad_s
    )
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


def ground_contact_geometry(
    state: StateVector, vehicle: VehicleParameters
) -> tuple[float, NDArray[np.float64]]:
    """Return body clearance above z=0 and the lowest point offset from the COM."""
    angle_rad = float(state[4])
    half_x_m, half_z_m = np.asarray(vehicle.body_dimensions_body_m) / 2.0
    center_of_mass = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    corners_from_com = np.array(
        [
            [-half_x_m, -half_z_m],
            [half_x_m, -half_z_m],
            [half_x_m, half_z_m],
            [-half_x_m, half_z_m],
        ],
        dtype=float,
    ) - center_of_mass
    rotation = rotation_matrix_body_to_world(angle_rad)
    corners_world = (rotation @ corners_from_com.T).T
    lowest_z_m = float(np.min(corners_world[:, 1]))
    lowest_corners = corners_world[
        np.isclose(corners_world[:, 1], lowest_z_m, rtol=0.0, atol=1e-12)
    ]
    contact_offset_world_m = np.mean(lowest_corners, axis=0)
    return float(state[1] + lowest_z_m), contact_offset_world_m


def ground_force_contact_offset(
    state: StateVector,
    free_state_derivative: StateVector,
    vehicle: VehicleParameters,
) -> NDArray[np.float64]:
    _, contact_offset_world_m = ground_contact_geometry(state, vehicle)
    angle_rad = float(state[4])
    half_x_m, half_z_m = np.asarray(vehicle.body_dimensions_body_m) / 2.0
    center_of_mass = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    corners_from_com = np.array(
        [
            [-half_x_m, -half_z_m],
            [half_x_m, -half_z_m],
            [half_x_m, half_z_m],
            [-half_x_m, half_z_m],
        ],
        dtype=float,
    ) - center_of_mass
    corners_world = (
        rotation_matrix_body_to_world(angle_rad) @ corners_from_com.T
    ).T
    lowest_z_m = np.min(corners_world[:, 1])
    lowest_corners = corners_world[
        np.isclose(corners_world[:, 1], lowest_z_m, rtol=0.0, atol=1e-12)
    ]
    if lowest_corners.shape[0] > 1:
        normal_force_at_center_n = -vehicle.mass_kg * free_state_derivative[3]
        if normal_force_at_center_n > 0.0:
            required_x_m = (
                -vehicle.moment_of_inertia_kg_m2
                * free_state_derivative[5]
                / normal_force_at_center_n
            )
            if (
                np.min(lowest_corners[:, 0]) - 1e-12
                <= required_x_m
                <= np.max(lowest_corners[:, 0]) + 1e-12
            ):
                contact_offset_world_m[0] = required_x_m
                return contact_offset_world_m
        angular_acceleration = free_state_derivative[5]
        if abs(angular_acceleration) > 1e-12:
            corner = (
                lowest_corners[np.argmin(lowest_corners[:, 0])]
                if angular_acceleration > 0.0
                else lowest_corners[np.argmax(lowest_corners[:, 0])]
            )
            corner_clearance_acceleration = (
                free_state_derivative[3]
                + corner[0] * angular_acceleration
                - corner[1] * state[5] ** 2
            )
            corner_reaction_n = -corner_clearance_acceleration / (
                1.0 / vehicle.mass_kg
                + corner[0] ** 2 / vehicle.moment_of_inertia_kg_m2
            )
            if corner_reaction_n > 0.0:
                contact_offset_world_m = corner.copy()
    return contact_offset_world_m


def ground_reaction_force_n(
    state: StateVector,
    free_state_derivative: StateVector,
    vehicle: VehicleParameters,
) -> float:
    """Return the normal force required to hold the lowest body point at z=0."""
    contact_offset_world_m = ground_force_contact_offset(
        state, free_state_derivative, vehicle
    )
    contact_x_m, contact_z_m = contact_offset_world_m
    free_clearance_acceleration = (
        free_state_derivative[3]
        + contact_x_m * free_state_derivative[5]
        - contact_z_m * state[5] ** 2
    )
    effective_inverse_mass = (
        1.0 / vehicle.mass_kg
        + contact_x_m**2 / vehicle.moment_of_inertia_kg_m2
    )
    return float(-free_clearance_acceleration / effective_inverse_mass)


def apply_ground_reaction(
    state_derivative: StateVector,
    normal_force_n: float,
    state: StateVector,
    vehicle: VehicleParameters,
) -> StateVector:
    """Add the contact force and its torque to a free-flight derivative."""
    free_state_derivative = np.asarray(state_derivative, dtype=float)
    contact_offset_world_m = ground_force_contact_offset(
        state, free_state_derivative, vehicle
    )
    contact_x_m = float(contact_offset_world_m[0])
    derivative = np.asarray(state_derivative, dtype=float).copy()
    derivative[3] += normal_force_n / vehicle.mass_kg
    derivative[5] += (
        contact_x_m * normal_force_n / vehicle.moment_of_inertia_kg_m2
    )
    return derivative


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
