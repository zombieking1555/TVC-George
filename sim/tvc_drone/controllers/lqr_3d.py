"""Actuator-aware local LQR design for the 3D single-propeller vehicle."""

from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_continuous_are

from tvc_drone.physics.actuators import (
    ActuatorParameters3D,
    evaluate_actuator_dynamics_3d,
    normalize_actuator_state_3d,
)
from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_error_rotation_vector,
    quaternion_multiply,
)
from tvc_drone.controllers.control_analysis import (
    LinearizationResult,
    OperatingPointAnalysis,
    controllability_analysis,
    linearize_system,
)
from tvc_drone.physics.physics_3d import VehicleParameters3D, evaluate_dynamics_3d
from tvc_drone.sim.references_3d import ReferenceState3D

LOCAL_STATE_DIMENSION_3D = 17
LOCAL_STATE_NAMES_3D = (
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "attitude_error_x",
    "attitude_error_y",
    "attitude_error_z",
    "omega_x",
    "omega_y",
    "omega_z",
    "thrust",
    "gimbal_1",
    "gimbal_2",
    "gimbal_rate_1",
    "gimbal_rate_2",
)

_STATE_SCALE_3D = np.array(
    [1.0] * 6 + [0.1] * 3 + [1.0] * 4 + [0.1] * 4, dtype=float
)
_INPUT_SCALE_3D = np.array([1.0, 0.1, 0.1], dtype=float)


@dataclass(frozen=True)
class LQRConfig3D:
    """Default Q/R diagonal weights and numerical design tolerances for 3D LQR."""

    q_diagonal: tuple[float, ...] = (
        10.0, 10.0, 20.0,
        8.0, 8.0, 12.0,
        30.0, 30.0, 0.0,
        5.0, 5.0, 0.0,
        0.3, 1.0, 1.0,
        1.0, 1.0,
    )
    r_diagonal: tuple[float, float, float] = (2.0, 0.5, 0.5)
    equilibrium_tolerance: float = 1e-8
    rank_tolerance: float | None = None

    def __post_init__(self) -> None:
        q = np.asarray(self.q_diagonal, dtype=float)
        r = np.asarray(self.r_diagonal, dtype=float)
        if q.shape not in ((15,), (17,)) or not np.all(np.isfinite(q)) or np.any(q < 0.0):
            raise ValueError("q_diagonal must contain 15 or 17 finite non-negative values.")
        if r.shape != (3,) or not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("r_diagonal must contain three finite positive values.")
        if not np.isfinite(self.equilibrium_tolerance) or self.equilibrium_tolerance <= 0.0:
            raise ValueError("equilibrium_tolerance must be finite and positive.")

    @property
    def q_matrix(self) -> NDArray[np.float64]:
        return np.diag(self.q_diagonal)

    @property
    def r_matrix(self) -> NDArray[np.float64]:
        return np.diag(self.r_diagonal)


def _rotation_vector_to_quaternion(rotation_vector: NDArray[np.float64]) -> NDArray[np.float64]:
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        return normalize_quaternion(
            np.concatenate(([1.0], 0.5 * rotation_vector))
        )
    return np.array(
        [
            np.cos(0.5 * angle),
            *(rotation_vector * (np.sin(0.5 * angle) / angle)),
        ],
        dtype=float,
    )


def _rotation_vector_rate(
    rotation_vector: NDArray[np.float64], angular_velocity_body: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map body angular velocity to the derivative of a right attitude error."""
    angle = float(np.linalg.norm(rotation_vector))
    skew = np.array(
        [
            [0.0, -rotation_vector[2], rotation_vector[1]],
            [rotation_vector[2], 0.0, -rotation_vector[0]],
            [-rotation_vector[1], rotation_vector[0], 0.0],
        ],
        dtype=float,
    )
    if angle < 1e-5:
        coefficient = 1.0 / 12.0 + angle**2 / 720.0
    else:
        coefficient = (
            1.0 - 0.5 * angle / np.tan(0.5 * angle)
        ) / angle**2
    inverse_right_jacobian = (
        np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)
    )
    return inverse_right_jacobian @ angular_velocity_body


def _local_dynamics_3d(
    local_state: NDArray[np.float64],
    command: NDArray[np.float64],
    vehicle: VehicleParameters3D,
    actuator_parameters: ActuatorParameters3D,
    equilibrium_quaternion: NDArray[np.float64],
    gravity_m_s2: float,
) -> NDArray[np.float64]:
    rotation_error = local_state[6:9]
    attitude_delta = _rotation_vector_to_quaternion(rotation_error)
    physical_state = np.empty(13, dtype=float)
    physical_state[:6] = local_state[:6]
    physical_state[6:10] = quaternion_multiply(
        equilibrium_quaternion, attitude_delta
    )
    physical_state[10:13] = local_state[9:12]

    actuator = evaluate_actuator_dynamics_3d(
        local_state[12:17],
        command,
        actuator_parameters,
        apply_command_imperfections=False,
    )
    physical = evaluate_dynamics_3d(
        physical_state, actuator.actual_control, vehicle, gravity_m_s2
    )
    return np.concatenate(
        (
            physical.state_derivative[:6],
            _rotation_vector_rate(rotation_error, local_state[9:12]),
            physical.state_derivative[10:13],
            actuator.state_derivative,
        )
    )


@dataclass(frozen=True)
class LQRController3D:
    """Local hover feedback over 3D rigid-body and actuator states.

    Callers provide the physical state and actual actuator measurements (or
    estimates); the controller does not access simulator ground truth.
    """

    gain: NDArray[np.float64]
    equilibrium_state: NDArray[np.float64]
    equilibrium_local_state: NDArray[np.float64]
    equilibrium_actuator_state: NDArray[np.float64]
    equilibrium_command: NDArray[np.float64]
    equilibrium_quaternion: NDArray[np.float64]
    analysis: OperatingPointAnalysis
    linearization: LinearizationResult
    actuator_parameters: ActuatorParameters3D
    gravity_m_s2: float
    state_scale: NDArray[np.float64]
    input_scale: NDArray[np.float64]
    controllability_time_scale_s: float
    closed_loop_eigenvalues: NDArray[np.complex128]
    controllable_closed_loop_eigenvalues: NDArray[np.complex128]
    uncontrollable_eigenvalues: NDArray[np.complex128]
    vehicle_parameters: VehicleParameters3D

    def command(
        self,
        physical_state: ArrayLike,
        actuator_state: ArrayLike,
        reference_position_world_m: ArrayLike | None = None,
        *,
        reference_state: ArrayLike | ReferenceState3D | None = None,
    ) -> NDArray[np.float64]:
        """Return bounded feedback to a 3D physical-state reference.

        ``reference_position_world_m`` remains supported for existing callers.
        Supply ``reference_state`` to track the complete 13-state target.
        """
        state = np.asarray(physical_state, dtype=float)
        actuator = np.asarray(actuator_state, dtype=float)
        if state.shape != (13,) or not np.all(np.isfinite(state)):
            raise ValueError("physical_state must contain thirteen finite values.")
        actuator = normalize_actuator_state_3d(actuator_state)
        if reference_position_world_m is not None and reference_state is not None:
            raise ValueError(
                "Specify reference_position_world_m or reference_state, not both."
            )

        local_state = np.concatenate(
            (
                state[:6],
                quaternion_error_rotation_vector(
                    state[6:10], self.equilibrium_quaternion
                ),
                state[10:13],
                actuator,
            )
        )
        target = self.equilibrium_local_state.copy()
        if reference_state is not None:
            reference = (
                reference_state.as_array()
                if isinstance(reference_state, ReferenceState3D)
                else np.asarray(reference_state, dtype=float)
            )
            if reference.shape != (13,) or not np.all(np.isfinite(reference)):
                raise ValueError("reference_state must contain thirteen finite values.")
            reference = reference.copy()
            reference[6:10] = normalize_quaternion(reference[6:10])
            target[:6] = reference[:6]
            target[6:9] = quaternion_error_rotation_vector(
                reference[6:10], self.equilibrium_quaternion
            )
            target[9:12] = reference[10:13]
        elif reference_position_world_m is not None:
            reference = np.asarray(reference_position_world_m, dtype=float)
            if reference.shape != (3,) or not np.all(np.isfinite(reference)):
                raise ValueError(
                    "reference_position_world_m must contain three finite values."
                )
            target[:3] = reference

        result = self.equilibrium_command - self.gain @ (local_state - target)
        lower = np.array(
            [
                self.actuator_parameters.minimum_thrust_n,
                *self.actuator_parameters.minimum_gimbal_angle_rad,
            ],
            dtype=float,
        )
        upper = np.array(
            [
                self.actuator_parameters.maximum_thrust_n,
                *self.actuator_parameters.maximum_gimbal_angle_rad,
            ],
            dtype=float,
        )
        return np.clip(result, lower, upper)


def design_lqr_3d(
    vehicle: VehicleParameters3D,
    equilibrium_state: ArrayLike,
    actuator_equilibrium_state: ArrayLike,
    equilibrium_command: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    actuator_parameters: ActuatorParameters3D = ActuatorParameters3D(),
    gravity_m_s2: float = 9.81,
    equilibrium_tolerance: float = 1e-8,
    rank_tolerance: float | None = None,
) -> LQRController3D:
    """Design LQR at a checked equilibrium, handling uncontrollable modes.

    The linearized coordinates are [position, velocity, right attitude-error
    rotation vector, body angular velocity, thrust, gimbal angles, gimbal rates].
    The default vertical-mount model has uncontrollable yaw angle and yaw rate;
    those neutral modes are excluded from the Riccati design and remain reported.
    """
    state_eq = np.asarray(equilibrium_state, dtype=float)
    actuator_eq = normalize_actuator_state_3d(actuator_equilibrium_state)
    command_eq = np.asarray(equilibrium_command, dtype=float)
    q_cost = np.asarray(Q, dtype=float)
    r_cost = np.asarray(R, dtype=float)
    if state_eq.shape != (13,) or not np.all(np.isfinite(state_eq)):
        raise ValueError("equilibrium_state must contain thirteen finite values.")
    if command_eq.shape != (3,) or not np.all(np.isfinite(command_eq)):
        raise ValueError("equilibrium_command must contain three finite values.")
    if not np.isfinite(gravity_m_s2) or gravity_m_s2 < 0.0:
        raise ValueError("gravity_m_s2 must be finite and non-negative.")
    if (
        not np.isfinite(equilibrium_tolerance)
        or equilibrium_tolerance <= 0.0
    ):
        raise ValueError("equilibrium_tolerance must be finite and positive.")
    if q_cost.shape == (15, 15):
        expanded_q = np.zeros((LOCAL_STATE_DIMENSION_3D, LOCAL_STATE_DIMENSION_3D))
        expanded_q[:15, :15] = q_cost
        # Preserve legacy 15-state weight callers while damping the newly
        # represented actuator rates in the 3D plant model.
        expanded_q[15, 15] = 1.0
        expanded_q[16, 16] = 1.0
        q_cost = expanded_q
    if q_cost.shape != (LOCAL_STATE_DIMENSION_3D, LOCAL_STATE_DIMENSION_3D) or r_cost.shape != (3, 3):
        raise ValueError("Q must be 15x15 or 17x17 and R must be 3x3.")
    if (
        not np.all(np.isfinite(q_cost))
        or not np.all(np.isfinite(r_cost))
        or not np.allclose(q_cost, q_cost.T, atol=1e-12)
        or not np.allclose(r_cost, r_cost.T, atol=1e-12)
    ):
        raise ValueError("Q and R must be finite and symmetric.")
    if np.min(np.linalg.eigvalsh(q_cost)) < -1e-10:
        raise ValueError("Q must be positive-semidefinite.")
    if np.min(np.linalg.eigvalsh(r_cost)) <= 0.0:
        raise ValueError("R must be positive-definite.")
    if not np.allclose(
        actuator_eq[:3], command_eq, atol=equilibrium_tolerance
    ) or not np.allclose(actuator_eq[3:], 0.0, atol=equilibrium_tolerance):
        raise ValueError(
            "Equilibrium actuator states must match the equilibrium command."
        )

    equilibrium_quaternion = normalize_quaternion(state_eq[6:10])
    state_eq = state_eq.copy()
    state_eq[6:10] = equilibrium_quaternion
    equilibrium_local_state = np.concatenate(
        (state_eq[:6], np.zeros(3), state_eq[10:13], actuator_eq)
    )
    command_lower = np.array(
        [
            actuator_parameters.minimum_thrust_n,
            *actuator_parameters.minimum_gimbal_angle_rad,
        ],
        dtype=float,
    )
    command_upper = np.array(
        [
            actuator_parameters.maximum_thrust_n,
            *actuator_parameters.maximum_gimbal_angle_rad,
        ],
        dtype=float,
    )
    if np.any(command_eq < command_lower) or np.any(command_eq > command_upper):
        raise ValueError("Equilibrium command must lie within actuator limits.")

    linearization = linearize_system(
        lambda value, control: _local_dynamics_3d(
            value,
            control,
            vehicle,
            actuator_parameters,
            equilibrium_quaternion,
            gravity_m_s2,
        ),
        equilibrium_local_state,
        command_eq,
        input_bounds=(command_lower, command_upper),
        equilibrium_tolerance=equilibrium_tolerance,
    )
    if not linearization.is_equilibrium:
        raise ValueError(
            "3D LQR operating point is not an equilibrium: "
            f"||f(x_eq,u_eq)||inf={linearization.equilibrium_residual_norm:.6g} "
            f"exceeds {equilibrium_tolerance:.6g}."
        )

    state_scale = _STATE_SCALE_3D.copy()
    input_scale = _INPUT_SCALE_3D.copy()
    A_scaled = (
        linearization.A
        * state_scale[np.newaxis, :]
        / state_scale[:, np.newaxis]
    )
    B_scaled = (
        linearization.B
        * input_scale[np.newaxis, :]
        / state_scale[:, np.newaxis]
    )
    controllability_time_scale = 1.0 / max(
        1.0, float(np.linalg.norm(A_scaled, ord=2))
    )
    controllability = controllability_analysis(
        A_scaled * controllability_time_scale,
        B_scaled,
        rank_tolerance=rank_tolerance,
    )
    analysis = OperatingPointAnalysis(linearization, controllability)
    controllability_matrix = controllability.matrix
    basis, _, _ = np.linalg.svd(controllability_matrix, full_matrices=True)
    reachable_basis = basis[:, : controllability.rank]
    uncontrollable_basis = basis[:, controllability.rank :]

    A_reachable = reachable_basis.T @ A_scaled @ reachable_basis
    B_reachable = reachable_basis.T @ B_scaled
    if uncontrollable_basis.shape[1]:
        A_uncontrollable = uncontrollable_basis.T @ A_scaled @ uncontrollable_basis
        uncontrollable_eigenvalues = np.asarray(
            np.linalg.eigvals(A_uncontrollable), dtype=np.complex128
        )
        instability_tolerance = 1e-7 * max(
            1.0, float(np.linalg.norm(A_scaled, ord=2))
        )
        if np.any(np.real(uncontrollable_eigenvalues) > instability_tolerance):
            raise ValueError(
                "The 3D operating point has uncontrollable unstable modes and "
                "cannot be stabilized by LQR."
            )
    else:
        uncontrollable_eigenvalues = np.empty(0, dtype=np.complex128)

    q_scaled = (
        state_scale[:, np.newaxis] * q_cost * state_scale[np.newaxis, :]
    )
    r_scaled = input_scale[:, np.newaxis] * r_cost * input_scale[np.newaxis, :]
    if uncontrollable_basis.shape[1] and np.linalg.norm(
        q_scaled @ uncontrollable_basis
    ) > 1e-9 * max(1.0, float(np.linalg.norm(q_scaled))):
        raise ValueError(
            "Q penalizes uncontrollable 3D modes; remove those weights or change "
            "the vehicle geometry to provide yaw authority."
        )
    q_reachable = reachable_basis.T @ q_scaled @ reachable_basis
    try:
        riccati_solution = solve_continuous_are(
            A_reachable, B_reachable, q_reachable, r_scaled
        )
        reduced_gain = np.linalg.solve(
            r_scaled, B_reachable.T @ riccati_solution
        )
    except (np.linalg.LinAlgError, ValueError) as error:
        raise ValueError(f"3D LQR Riccati design failed: {error}") from error
    if not np.all(np.isfinite(reduced_gain)):
        raise ValueError("3D LQR produced a non-finite gain.")

    scaled_gain = reduced_gain @ reachable_basis.T
    gain = (
        input_scale[:, np.newaxis]
        * scaled_gain
        / state_scale[np.newaxis, :]
    )
    controllable_closed_loop_eigenvalues = np.linalg.eigvals(
        A_reachable - B_reachable @ reduced_gain
    )
    if not np.all(np.real(controllable_closed_loop_eigenvalues) < -1e-8):
        raise ValueError(
            "The controllable 3D modes are not locally asymptotically stabilized."
        )
    closed_loop_eigenvalues = np.linalg.eigvals(
        linearization.A - linearization.B @ gain
    )
    if (
        controllability.conditioning_warning is not None
        and controllability.fully_controllable
    ):
        warnings.warn(
            controllability.conditioning_warning,
            RuntimeWarning,
            stacklevel=2,
        )

    return LQRController3D(
        gain=gain,
        equilibrium_state=state_eq,
        equilibrium_local_state=equilibrium_local_state,
        equilibrium_actuator_state=actuator_eq.copy(),
        equilibrium_command=command_eq.copy(),
        equilibrium_quaternion=equilibrium_quaternion,
        analysis=analysis,
        linearization=linearization,
        actuator_parameters=actuator_parameters,
        gravity_m_s2=float(gravity_m_s2),
        state_scale=state_scale,
        input_scale=input_scale,
        controllability_time_scale_s=controllability_time_scale,
        closed_loop_eigenvalues=closed_loop_eigenvalues,
        controllable_closed_loop_eigenvalues=controllable_closed_loop_eigenvalues,
        uncontrollable_eigenvalues=uncontrollable_eigenvalues,
        vehicle_parameters=vehicle,
    )
