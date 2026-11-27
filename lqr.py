"""Continuous-time LQR design around a user-specified equilibrium."""

from dataclasses import dataclass, replace
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_continuous_are

from actuators import actuator_state_names, build_augmented_state
from augmented_dynamics import linearize_augmented_dynamics
from controller import wrapped_angle_error
from control_analysis import (
    OperatingPointAnalysis,
    analyze_operating_point,
    controllability_analysis,
)
from parameters import SimulationConfig, VehicleParameters


@dataclass(frozen=True)
class LQRController:
    """Linear state feedback with equilibrium input offset and optional limits."""

    gain: NDArray[np.float64]
    equilibrium_state: NDArray[np.float64]
    equilibrium_input: NDArray[np.float64]
    analysis: OperatingPointAnalysis
    vehicle_parameters: VehicleParameters
    gravity_m_s2: float
    lower_input: NDArray[np.float64] | None = None
    upper_input: NDArray[np.float64] | None = None

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return u_eq-K(x-x_ref); at equilibrium reference this is standard LQR."""
        state = np.asarray(state, dtype=float)
        reference = np.asarray(reference_state, dtype=float)
        if state.shape != (6,) or reference.shape != (6,):
            raise ValueError("LQR state and reference must each contain six values.")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(reference)):
            raise ValueError("LQR state and reference must be finite.")
        error = state - reference
        error[4] = -wrapped_angle_error(reference[4], state[4])
        control = self.equilibrium_input - self.gain @ error
        if self.lower_input is not None and self.upper_input is not None:
            control = np.clip(control, self.lower_input, self.upper_input)
        return np.asarray(control, dtype=float)


@dataclass(frozen=True)
class AugmentedLQRController:
    """LQR feedback over physical and dynamic actuator states."""

    gain: NDArray[np.float64]
    equilibrium_state: NDArray[np.float64]
    equilibrium_augmented_state: NDArray[np.float64]
    actuator_equilibrium_state: NDArray[np.float64]
    equilibrium_input: NDArray[np.float64]
    analysis: OperatingPointAnalysis
    vehicle_parameters: VehicleParameters
    gravity_m_s2: float
    actuator_config: SimulationConfig
    lower_input: NDArray[np.float64] | None = None
    upper_input: NDArray[np.float64] | None = None

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return equilibrium command minus feedback from augmented deviation."""
        state = np.asarray(state, dtype=float)
        reference = np.asarray(reference_state, dtype=float)
        if state.shape != self.equilibrium_augmented_state.shape:
            raise ValueError(
                "Actuator-aware LQR state must match its augmented equilibrium dimension."
            )
        if reference.shape != (6,):
            raise ValueError("LQR reference must contain six physical-state values.")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(reference)):
            raise ValueError("LQR state and reference must be finite.")
        target = self.equilibrium_augmented_state.copy()
        target[:6] = reference
        error = state - target
        error[4] = -wrapped_angle_error(reference[4], state[4])
        command = self.equilibrium_input - self.gain @ error
        if self.lower_input is not None and self.upper_input is not None:
            command = np.clip(command, self.lower_input, self.upper_input)
        return np.asarray(command, dtype=float)


def design_lqr(
    vehicle: VehicleParameters,
    equilibrium_state: ArrayLike,
    equilibrium_input: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    gravity_m_s2: float = 9.81,
    equilibrium_tolerance: float = 1e-8,
    input_limits: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> LQRController:
    """Design continuous-time LQR around an explicitly checked equilibrium.

    Q must be symmetric positive-semidefinite and R symmetric positive-definite.
    Input limits, when provided, are ((T_min,T_max),(alpha_min,alpha_max));
    clipping is a practical constraint and is not included in the Riccati design.
    """
    x_eq = np.asarray(equilibrium_state, dtype=float)
    u_eq = np.asarray(equilibrium_input, dtype=float)
    q = np.asarray(Q, dtype=float)
    r = np.asarray(R, dtype=float)
    if x_eq.shape != (6,) or not np.all(np.isfinite(x_eq)):
        raise ValueError("equilibrium_state must contain six finite values.")
    if u_eq.shape != (2,) or not np.all(np.isfinite(u_eq)):
        raise ValueError("equilibrium_input must contain finite [thrust, gimbal] values.")
    if u_eq[0] < 0:
        raise ValueError("Equilibrium thrust must be non-negative.")
    if q.shape != (6, 6) or r.shape != (2, 2):
        raise ValueError("Q must be 6x6 and R must be 2x2.")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(r)):
        raise ValueError("Q and R must contain only finite values.")
    if not np.allclose(q, q.T, atol=1e-12) or not np.allclose(r, r.T, atol=1e-12):
        raise ValueError("Q and R must be symmetric.")
    if np.min(np.linalg.eigvalsh(q)) < -1e-10:
        raise ValueError("Q must be positive-semidefinite.")
    if np.min(np.linalg.eigvalsh(r)) <= 0.0:
        raise ValueError("R must be positive-definite.")

    analysis = analyze_operating_point(
        vehicle,
        x_eq,
        u_eq,
        gravity_m_s2=gravity_m_s2,
        equilibrium_tolerance=equilibrium_tolerance,
    )
    if not analysis.linearization.is_equilibrium:
        raise ValueError(
            "LQR operating point is not an equilibrium: "
            f"||f(x_eq,u_eq)||inf="
            f"{analysis.linearization.equilibrium_residual_norm:.6g} exceeds "
            f"{equilibrium_tolerance:.6g}."
        )

    try:
        riccati_solution = solve_continuous_are(
            analysis.linearization.A, analysis.linearization.B, q, r
        )
        gain = np.linalg.solve(
            r, analysis.linearization.B.T @ riccati_solution
        )
    except (np.linalg.LinAlgError, ValueError) as error:
        raise ValueError(f"LQR Riccati design failed: {error}") from error

    if not np.all(np.real(np.linalg.eigvals(
        analysis.linearization.A - analysis.linearization.B @ gain
    )) < 0.0):
        raise ValueError(
            "The linearized equilibrium is not stabilized by the computed LQR gain."
        )

    lower = upper = None
    if input_limits is not None:
        limits = np.asarray(input_limits, dtype=float)
        if limits.shape != (2, 2) or not np.all(np.isfinite(limits)):
            raise ValueError("input_limits must contain finite T and gimbal min/max pairs.")
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Each input minimum must be no greater than its maximum.")
        if limits[0, 0] < 0.0:
            raise ValueError("Thrust lower limit must be non-negative.")
        lower = limits[:, 0]
        upper = limits[:, 1]
        if np.any(u_eq < lower) or np.any(u_eq > upper):
            raise ValueError("Equilibrium input must lie within input_limits.")

    return LQRController(
        gain=gain,
        equilibrium_state=x_eq.copy(),
        equilibrium_input=u_eq.copy(),
        analysis=analysis,
        vehicle_parameters=vehicle,
        gravity_m_s2=gravity_m_s2,
        lower_input=lower,
        upper_input=upper,
    )


def design_augmented_lqr(
    vehicle: VehicleParameters,
    equilibrium_state: ArrayLike,
    actuator_equilibrium_state: ArrayLike,
    equilibrium_command: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    actuator_config: SimulationConfig,
    gravity_m_s2: float | None = None,
    equilibrium_tolerance: float = 1e-8,
    input_limits: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> AugmentedLQRController:
    """Linearize and design continuous-time LQR including configured actuator states.

    actuator_equilibrium_state is [actual thrust, actual gimbal, gimbal rate].
    Instantaneous channels are algebraic and are not added as artificial states.
    """
    x_eq = np.asarray(equilibrium_state, dtype=float)
    actuator_eq = np.asarray(actuator_equilibrium_state, dtype=float)
    u_eq = np.asarray(equilibrium_command, dtype=float)
    q = np.asarray(Q, dtype=float)
    r = np.asarray(R, dtype=float)
    gravity = (
        actuator_config.gravity_m_s2
        if gravity_m_s2 is None
        else gravity_m_s2
    )
    if not np.isfinite(equilibrium_tolerance) or equilibrium_tolerance <= 0.0:
        raise ValueError("equilibrium_tolerance must be finite and greater than zero.")
    if x_eq.shape != (6,) or not np.all(np.isfinite(x_eq)):
        raise ValueError("equilibrium_state must contain six finite values.")
    if actuator_eq.shape != (3,) or not np.all(np.isfinite(actuator_eq)):
        raise ValueError(
            "actuator_equilibrium_state must contain finite "
            "[thrust, gimbal, gimbal_rate] values."
        )
    if u_eq.shape != (2,) or not np.all(np.isfinite(u_eq)):
        raise ValueError("equilibrium_command must contain finite [thrust, gimbal].")
    if u_eq[0] < 0.0:
        raise ValueError("Equilibrium thrust command must be non-negative.")
    if not np.isfinite(gravity) or gravity < 0.0:
        raise ValueError("gravity_m_s2 must be finite and non-negative.")
    model_config = replace(actuator_config, gravity_m_s2=float(gravity))

    expected_dimension = 6 + len(actuator_state_names(actuator_config))
    augmented_eq = build_augmented_state(x_eq, actuator_eq, actuator_config)
    if augmented_eq.shape != (expected_dimension,):
        raise ValueError("Could not construct the augmented equilibrium state.")
    q_dimension = expected_dimension
    if q.shape != (q_dimension, q_dimension) or r.shape != (2, 2):
        raise ValueError(
            f"Q must be {q_dimension}x{q_dimension} and R must be 2x2."
        )
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(r)):
        raise ValueError("Q and R must contain only finite values.")
    if not np.allclose(q, q.T, atol=1e-12) or not np.allclose(r, r.T, atol=1e-12):
        raise ValueError("Q and R must be symmetric.")
    if np.min(np.linalg.eigvalsh(q)) < -1e-10:
        raise ValueError("Q must be positive-semidefinite.")
    if np.min(np.linalg.eigvalsh(r)) <= 0.0:
        raise ValueError("R must be positive-definite.")
    lower = upper = None
    if input_limits is not None:
        limits = np.asarray(input_limits, dtype=float)
        if limits.shape != (2, 2) or not np.all(np.isfinite(limits)):
            raise ValueError("input_limits must contain finite thrust and gimbal pairs.")
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Each input minimum must be no greater than its maximum.")
        if limits[0, 0] < 0.0:
            raise ValueError("Thrust lower limit must be non-negative.")
        lower = limits[:, 0]
        upper = limits[:, 1]
        if np.any(u_eq < lower) or np.any(u_eq > upper):
            raise ValueError("Equilibrium command must lie within input_limits.")
    if (
        actuator_config.gimbal_actuator_lag_s == 0.0
        and (
            np.isfinite(actuator_config.maximum_gimbal_angular_velocity_rad_s)
            or np.isfinite(
                actuator_config.maximum_gimbal_angular_acceleration_rad_s2
            )
        )
    ):
        raise ValueError(
            "A zero-lag gimbal with finite rate or acceleration limits is "
            "nonsmooth at equilibrium and unsuitable for local LQR design."
        )
    if not np.isclose(actuator_eq[0], u_eq[0], atol=equilibrium_tolerance):
        raise ValueError(
            "Equilibrium actual thrust must equal the equilibrium thrust command."
        )
    if not np.isclose(actuator_eq[1], u_eq[1], atol=equilibrium_tolerance):
        raise ValueError(
            "Equilibrium actual gimbal angle must equal the equilibrium command."
        )
    if abs(actuator_eq[2]) > equilibrium_tolerance:
        raise ValueError("Equilibrium gimbal angular velocity must be zero.")
    if not (
        actuator_config.minimum_thrust_n
        <= u_eq[0]
        <= actuator_config.maximum_thrust_n
    ):
        raise ValueError(
            "Equilibrium thrust command must lie within actuator thrust limits."
        )

    linearization_input_bounds = (
        (lower, upper) if lower is not None and upper is not None else None
    )
    linearization = linearize_augmented_dynamics(
        vehicle,
        augmented_eq,
        u_eq,
        model_config,
        equilibrium_tolerance=equilibrium_tolerance,
        input_bounds=linearization_input_bounds,
    )
    if not linearization.is_equilibrium:
        raise ValueError(
            "Actuator-aware LQR operating point is not an equilibrium: "
            f"||f(x_eq,u_eq)||inf={linearization.equilibrium_residual_norm:.6g} "
            f"exceeds {equilibrium_tolerance:.6g}."
        )
    controllability = controllability_analysis(linearization.A, linearization.B)
    analysis = OperatingPointAnalysis(linearization, controllability)
    if not controllability.fully_controllable:
        raise ValueError(
            "Actuator-aware LQR system is uncontrollable: controllability rank "
            f"{controllability.rank}/{controllability.state_dimension}."
        )
    if controllability.conditioning_warning is not None:
        warnings.warn(
            controllability.conditioning_warning,
            RuntimeWarning,
            stacklevel=2,
        )
    try:
        riccati_solution = solve_continuous_are(
            linearization.A, linearization.B, q, r
        )
        gain = np.linalg.solve(
            r, linearization.B.T @ riccati_solution
        )
    except (np.linalg.LinAlgError, ValueError) as error:
        raise ValueError(f"Actuator-aware LQR Riccati design failed: {error}") from error
    if not np.all(np.isfinite(gain)):
        raise ValueError("Actuator-aware LQR produced a non-finite gain.")
    closed_loop_eigenvalues = np.linalg.eigvals(
        linearization.A - linearization.B @ gain
    )
    if not np.all(np.real(closed_loop_eigenvalues) < 0.0):
        raise ValueError(
            "The actuator-aware linearized equilibrium is not stabilized by the "
            "computed LQR gain."
        )

    return AugmentedLQRController(
        gain=gain,
        equilibrium_state=x_eq.copy(),
        equilibrium_augmented_state=augmented_eq.copy(),
        actuator_equilibrium_state=actuator_eq.copy(),
        equilibrium_input=u_eq.copy(),
        analysis=analysis,
        vehicle_parameters=vehicle,
        gravity_m_s2=float(gravity),
        actuator_config=model_config,
        lower_input=lower,
        upper_input=upper,
    )
