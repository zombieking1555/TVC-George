"""Six-degree-of-freedom dynamics for a single two-axis thrust-vectoring propeller."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from attitude import quaternion_derivative, quaternion_to_rotation_matrix
from parameters import VehicleParameters3D

StateVector3D = NDArray[np.float64]
ControlVector3D = NDArray[np.float64]
STATE_DIMENSION_3D = 13
CONTROL_DIMENSION_3D = 3


@dataclass(frozen=True)
class DynamicsEvaluation3D:
    """Force, moment, and derivative for one 3D state and actuator output."""

    state_derivative: StateVector3D
    thrust_body_n: NDArray[np.float64]
    thrust_world_n: NDArray[np.float64]
    net_force_world_n: NDArray[np.float64]
    specific_force_body_m_s2: NDArray[np.float64]
    net_torque_body_nm: NDArray[np.float64]


def gimbal_rotation_matrix(
    gimbal_angles_rad: ArrayLike,
) -> NDArray[np.float64]:
    """Return nested gimbal rotation Ry(alpha) Rx(beta).

    The first angle is about body +y and preserves the existing 2D convention:
    positive alpha redirects nominal +z thrust toward body +x. The second angle
    is about the inner gimbal's local +x axis and redirects +z toward body -y.
    """
    angles = np.asarray(gimbal_angles_rad, dtype=float)
    if angles.shape != (2,) or not np.all(np.isfinite(angles)):
        raise ValueError("gimbal_angles_rad must contain two finite values.")
    alpha, beta = angles
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    cos_beta, sin_beta = np.cos(beta), np.sin(beta)
    rotation_y = np.array(
        [
            [cos_alpha, 0.0, sin_alpha],
            [0.0, 1.0, 0.0],
            [-sin_alpha, 0.0, cos_alpha],
        ],
        dtype=float,
    )
    rotation_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_beta, -sin_beta],
            [0.0, sin_beta, cos_beta],
        ],
        dtype=float,
    )
    return rotation_y @ rotation_x


def thrust_force_body_3d(
    thrust_magnitude_n: float,
    gimbal_angles_rad: ArrayLike,
) -> NDArray[np.float64]:
    """Return the single propeller's force in body coordinates."""
    if not np.isfinite(thrust_magnitude_n) or thrust_magnitude_n < 0.0:
        raise ValueError("thrust_magnitude_n must be finite and non-negative.")
    return thrust_magnitude_n * (
        gimbal_rotation_matrix(gimbal_angles_rad) @ np.array([0.0, 0.0, 1.0])
    )


def thrust_torque_about_com_body_3d(
    vehicle: VehicleParameters3D,
    thrust_body_n: ArrayLike,
) -> NDArray[np.float64]:
    """Compute the actual r × F moment using the configured mount and COM."""
    force = np.asarray(thrust_body_n, dtype=float)
    if force.shape != (3,) or not np.all(np.isfinite(force)):
        raise ValueError("thrust_body_n must contain three finite values.")
    arm = (
        np.asarray(vehicle.propulsion_point_body_m, dtype=float)
        - np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    )
    return np.cross(arm, force)


def evaluate_dynamics_3d(
    state: ArrayLike,
    control: ArrayLike,
    vehicle: VehicleParameters3D,
    gravity_m_s2: float = 9.81,
    *,
    external_force_world_n: ArrayLike | None = None,
    external_torque_body_nm: ArrayLike | None = None,
    rotational_damping_nm_s_rad: float = 0.0,
) -> DynamicsEvaluation3D:
    """Evaluate the 13-state body-to-world rigid-body model.

    State order is [position_world(3), velocity_world(3), quaternion_wxyz,
    angular_velocity_body(3)]. Control order is [thrust, gimbal-about-body-y,
    gimbal-about-inner-x]. Propeller reaction torque is omitted, matching the
    existing model; moments arise from the configured force application point.
    """
    value = np.asarray(state, dtype=float)
    command = np.asarray(control, dtype=float)
    if value.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(value)):
        raise ValueError("state must contain thirteen finite values.")
    if command.shape != (CONTROL_DIMENSION_3D,) or not np.all(np.isfinite(command)):
        raise ValueError("control must contain finite [thrust, gimbal_1, gimbal_2].")
    if command[0] < 0.0:
        raise ValueError("Thrust magnitude must be non-negative.")
    if not np.isfinite(gravity_m_s2) or gravity_m_s2 < 0.0:
        raise ValueError("gravity_m_s2 must be finite and non-negative.")
    if (
        not np.isfinite(rotational_damping_nm_s_rad)
        or rotational_damping_nm_s_rad < 0.0
    ):
        raise ValueError(
            "rotational_damping_nm_s_rad must be finite and non-negative."
        )
    if external_force_world_n is None:
        external_force = np.zeros(3, dtype=float)
    else:
        external_force = np.asarray(external_force_world_n, dtype=float)
        if external_force.shape != (3,) or not np.all(np.isfinite(external_force)):
            raise ValueError("external_force_world_n must contain three finite values.")
    if external_torque_body_nm is None:
        external_torque = np.zeros(3, dtype=float)
    else:
        external_torque = np.asarray(external_torque_body_nm, dtype=float)
        if external_torque.shape != (3,) or not np.all(np.isfinite(external_torque)):
            raise ValueError("external_torque_body_nm must contain three finite values.")

    velocity = value[3:6]
    quaternion = value[6:10]
    angular_velocity = value[10:13]
    rotation_body_to_world = quaternion_to_rotation_matrix(quaternion)

    thrust_body = thrust_force_body_3d(command[0], command[1:3])
    thrust_world = rotation_body_to_world @ thrust_body
    gravity_force = np.array([0.0, 0.0, -vehicle.mass_kg * gravity_m_s2])
    net_force_world = thrust_world + gravity_force + external_force
    acceleration_world = net_force_world / vehicle.mass_kg
    specific_force_body = rotation_body_to_world.T @ (
        acceleration_world - np.array([0.0, 0.0, -gravity_m_s2])
    )

    torque_body = (
        thrust_torque_about_com_body_3d(vehicle, thrust_body)
        + external_torque
        - rotational_damping_nm_s_rad * angular_velocity
    )
    inertia = np.asarray(vehicle.inertia_tensor_body_kg_m2, dtype=float)
    angular_momentum_body = inertia @ angular_velocity
    angular_acceleration_body = np.linalg.solve(
        inertia,
        torque_body - np.cross(angular_velocity, angular_momentum_body),
    )

    derivative = np.concatenate(
        (
            velocity,
            acceleration_world,
            quaternion_derivative(quaternion, angular_velocity),
            angular_acceleration_body,
        )
    )
    return DynamicsEvaluation3D(
        state_derivative=derivative,
        thrust_body_n=thrust_body,
        thrust_world_n=thrust_world,
        net_force_world_n=net_force_world,
        specific_force_body_m_s2=specific_force_body,
        net_torque_body_nm=torque_body,
    )
