"""Six-degree-of-freedom dynamics for a single two-axis thrust-vectoring propeller."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_derivative,
    quaternion_to_rotation_matrix,
)

StateVector3D = NDArray[np.float64]
ControlVector3D = NDArray[np.float64]
STATE_DIMENSION_3D = 13
CONTROL_DIMENSION_3D = 3


def _vector3(value: tuple[float, float, float], name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    return vector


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


def ground_contact_geometry_3d(
    state: ArrayLike,
    vehicle: VehicleParameters3D,
    gimbal_angles_rad: ArrayLike = (0.0, 0.0),
) -> tuple[float, NDArray[np.float64]]:
    """Return lowest ground clearance and its body-frame COM offset.

    The world ground is the plane z=0. Contact geometry includes the cuboid body
    and the gimbaled propeller disk.
    """
    value = np.asarray(state, dtype=float)
    if value.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(value)):
        raise ValueError("state must contain thirteen finite values.")
    rotation = quaternion_to_rotation_matrix(value[6:10])
    center_of_mass = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    half_dimensions = 0.5 * np.asarray(
        vehicle.body_dimensions_body_m, dtype=float
    )
    corners = np.array(
        [
            [x, y, z]
            for x in (-half_dimensions[0], half_dimensions[0])
            for y in (-half_dimensions[1], half_dimensions[1])
            for z in (-half_dimensions[2], half_dimensions[2])
        ],
        dtype=float,
    )
    corner_offsets = corners - center_of_mass
    body_index = int(np.argmin(corner_offsets @ rotation[2]))
    body_offset = corner_offsets[body_index]
    body_clearance = float(value[2] + rotation[2] @ body_offset)

    gimbal = gimbal_rotation_matrix(gimbal_angles_rad)
    pivot_offset = (
        np.asarray(vehicle.propulsion_point_body_m, dtype=float) - center_of_mass
    )
    disk_axes_world = rotation @ gimbal[:, :2]
    vertical_components = disk_axes_world[2]
    radial_projection = float(np.linalg.norm(vertical_components))
    disk_offset = pivot_offset.copy()
    if radial_projection > 1e-12:
        disk_offset += (
            -vehicle.propeller_radius_m
            * (gimbal[:, :2] @ vertical_components)
            / radial_projection
        )
    disk_clearance = float(value[2] + rotation[2] @ disk_offset)
    if body_clearance <= disk_clearance:
        return body_clearance, body_offset.copy()
    return disk_clearance, disk_offset


def resolve_ground_contact_3d(
    state: ArrayLike,
    vehicle: VehicleParameters3D,
    gimbal_angles_rad: ArrayLike = (0.0, 0.0),
    *,
    contact_tolerance_m: float = 1e-9,
) -> NDArray[np.float64]:
    """Project penetration out of the z=0 plane and apply an inelastic impulse."""
    resolved = np.asarray(state, dtype=float).copy()
    if resolved.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(resolved)):
        raise ValueError("state must contain thirteen finite values.")
    if not np.isfinite(contact_tolerance_m) or contact_tolerance_m < 0.0:
        raise ValueError("contact_tolerance_m must be finite and non-negative.")
    resolved[6:10] = normalize_quaternion(resolved[6:10])
    clearance, contact_offset_body = ground_contact_geometry_3d(
        resolved, vehicle, gimbal_angles_rad
    )
    if clearance < 0.0:
        resolved[2] -= clearance
        clearance, contact_offset_body = ground_contact_geometry_3d(
            resolved, vehicle, gimbal_angles_rad
        )
    if clearance > contact_tolerance_m:
        return resolved

    rotation = quaternion_to_rotation_matrix(resolved[6:10])
    contact_offset_world = rotation @ contact_offset_body
    contact_velocity_world = resolved[3:6] + rotation @ np.cross(
        resolved[10:13], contact_offset_body
    )
    normal_velocity = float(contact_velocity_world[2])
    if normal_velocity >= 0.0:
        return resolved

    normal = np.array([0.0, 0.0, 1.0], dtype=float)
    inertia_body = np.asarray(vehicle.inertia_tensor_body_kg_m2, dtype=float)
    inverse_inertia_world = rotation @ np.linalg.inv(inertia_body) @ rotation.T
    angular_impulse_axis_world = np.cross(contact_offset_world, normal)
    effective_inverse_mass = (
        1.0 / vehicle.mass_kg
        + angular_impulse_axis_world
        @ inverse_inertia_world
        @ angular_impulse_axis_world
    )
    impulse_ns = -normal_velocity / effective_inverse_mass
    resolved[3:6] += normal * impulse_ns / vehicle.mass_kg
    resolved[10:13] += np.linalg.solve(
        inertia_body,
        np.cross(
            contact_offset_body,
            rotation.T @ (normal * impulse_ns),
        ),
    )
    return resolved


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
