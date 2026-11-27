"""Numerical equilibrium, linearization, and controllability analysis."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from parameters import VehicleParameters
from physics import evaluate_dynamics

StateArray = NDArray[np.float64]
ControlArray = NDArray[np.float64]


@dataclass(frozen=True)
class LinearizationResult:
    operating_state: StateArray
    operating_input: ControlArray
    derivative: StateArray
    A: NDArray[np.float64]
    B: NDArray[np.float64]
    equilibrium_residual_norm: float
    is_equilibrium: bool
    equilibrium_tolerance: float


@dataclass(frozen=True)
class ControllabilityResult:
    matrix: NDArray[np.float64]
    rank: int
    state_dimension: int
    fully_controllable: bool
    rank_tolerance: float
    condition_number: float
    conditioning_warning: str | None


@dataclass(frozen=True)
class OperatingPointAnalysis:
    linearization: LinearizationResult
    controllability: ControllabilityResult


def linearize_dynamics(
    vehicle: VehicleParameters,
    operating_state: StateArray,
    operating_input: ControlArray,
    gravity_m_s2: float = 9.81,
    equilibrium_tolerance: float = 1e-8,
) -> LinearizationResult:
    """Central-difference A=dF/dx and B=dF/du for xdot=f(x,u).

    Each perturbation is eps**(1/3)*max(1, abs(value)), the usual scale for
    central differences in double precision. An equilibrium is reported only
    if the infinity norm of f(x,u) is within equilibrium_tolerance.
    """
    state = np.asarray(operating_state, dtype=float)
    control = np.asarray(operating_input, dtype=float)
    if state.shape != (6,):
        raise ValueError("operating_state must contain six values.")
    if control.shape != (2,):
        raise ValueError("operating_input must contain [thrust, gimbal] values.")
    return linearize_system(
        lambda state_value, input_value: evaluate_dynamics(
            state_value, input_value, vehicle, gravity_m_s2
        ).state_derivative,
        state,
        control,
        input_bounds=(
            np.array([0.0, -np.inf]),
            np.array([np.inf, np.inf]),
        ),
        equilibrium_tolerance=equilibrium_tolerance,
    )


def linearize_system(
    dynamics: Callable[[StateArray, ControlArray], ArrayLike],
    operating_state: ArrayLike,
    operating_input: ArrayLike,
    state_bounds: tuple[ArrayLike, ArrayLike] | None = None,
    input_bounds: tuple[ArrayLike, ArrayLike] | None = None,
    equilibrium_tolerance: float = 1e-8,
) -> LinearizationResult:
    """Central finite-difference a general xdot=f(x,u), with bounded one-sided steps."""
    state = np.asarray(operating_state, dtype=float)
    control = np.asarray(operating_input, dtype=float)
    if state.ndim != 1 or state.size == 0 or not np.all(np.isfinite(state)):
        raise ValueError("operating_state must be a non-empty finite vector.")
    if control.ndim != 1 or control.size == 0 or not np.all(np.isfinite(control)):
        raise ValueError("operating_input must be a non-empty finite vector.")
    if not np.isfinite(equilibrium_tolerance) or equilibrium_tolerance <= 0.0:
        raise ValueError("equilibrium_tolerance must be finite and greater than zero.")

    def checked_bounds(bounds, values, name):
        if bounds is None:
            return np.full(values.shape, -np.inf), np.full(values.shape, np.inf)
        lower = np.asarray(bounds[0], dtype=float)
        upper = np.asarray(bounds[1], dtype=float)
        if (
            lower.shape != values.shape
            or upper.shape != values.shape
            or np.any(np.isnan(lower))
            or np.any(np.isnan(upper))
            or np.any(lower > upper)
            or np.any(values < lower)
            or np.any(values > upper)
        ):
            raise ValueError(f"{name} must be ordered bounds matching its vector.")
        return lower, upper

    state_lower, state_upper = checked_bounds(state_bounds, state, "state_bounds")
    input_lower, input_upper = checked_bounds(input_bounds, control, "input_bounds")

    def evaluate(state_value, input_value):
        result = np.asarray(dynamics(state_value, input_value), dtype=float)
        if result.shape != state.shape or not np.all(np.isfinite(result)):
            raise ValueError(
                "dynamics must return a finite derivative matching the state dimension."
            )
        return result

    derivative = evaluate(state, control)
    A = np.empty((state.size, state.size), dtype=float)
    B = np.empty((state.size, control.size), dtype=float)
    epsilon = np.finfo(float).eps ** (1.0 / 3.0)

    def difference_column(values, index, lower, upper, evaluator):
        value = values[index]
        desired_step = epsilon * max(1.0, abs(value))
        plus_distance = upper[index] - value
        minus_distance = value - lower[index]
        if plus_distance > 0.0 and minus_distance > 0.0:
            step = min(desired_step, plus_distance, minus_distance)
            plus = values.copy()
            minus = values.copy()
            plus[index] += step
            minus[index] -= step
            return (evaluator(plus) - evaluator(minus)) / (2.0 * step)
        if plus_distance > 0.0:
            step = min(desired_step, plus_distance)
            plus = values.copy()
            plus[index] += step
            return (evaluator(plus) - derivative) / step
        if minus_distance > 0.0:
            step = min(desired_step, minus_distance)
            minus = values.copy()
            minus[index] -= step
            return (derivative - evaluator(minus)) / step
        return np.zeros_like(derivative)

    for column in range(state.size):
        A[:, column] = difference_column(
            state,
            column,
            state_lower,
            state_upper,
            lambda value: evaluate(value, control),
        )
    for column in range(control.size):
        B[:, column] = difference_column(
            control,
            column,
            input_lower,
            input_upper,
            lambda value: evaluate(state, value),
        )

    residual_norm = float(np.linalg.norm(derivative, ord=np.inf))
    return LinearizationResult(
        operating_state=state.copy(),
        operating_input=control.copy(),
        derivative=derivative,
        A=A,
        B=B,
        equilibrium_residual_norm=residual_norm,
        is_equilibrium=residual_norm <= equilibrium_tolerance,
        equilibrium_tolerance=equilibrium_tolerance,
    )


def controllability_analysis(
    A: ArrayLike,
    B: ArrayLike,
    rank_tolerance: float | None = None,
    conditioning_threshold: float = 1e10,
) -> ControllabilityResult:
    """Build [B, AB, ..., A^(n-1)B] and rank it using an SVD tolerance."""
    matrix_a = np.asarray(A, dtype=float)
    matrix_b = np.asarray(B, dtype=float)
    if matrix_a.ndim != 2 or matrix_a.shape[0] != matrix_a.shape[1]:
        raise ValueError("A must be a square matrix.")
    n = matrix_a.shape[0]
    if matrix_b.ndim != 2 or matrix_b.shape[0] != n or matrix_b.shape[1] == 0:
        raise ValueError("B must have one row per state and at least one input.")
    if not np.all(np.isfinite(matrix_a)) or not np.all(np.isfinite(matrix_b)):
        raise ValueError("A and B must contain only finite values.")

    blocks = []
    current = matrix_b.copy()
    for _ in range(n):
        blocks.append(current)
        current = matrix_a @ current
    controllability = np.concatenate(blocks, axis=1)
    singular_values = np.linalg.svd(controllability, compute_uv=False)
    tolerance = rank_tolerance
    if tolerance is None:
        tolerance = (
            max(controllability.shape)
            * np.finfo(float).eps
            * (singular_values[0] if singular_values.size else 0.0)
        )
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("rank_tolerance must be finite and non-negative.")
    rank = int(np.count_nonzero(singular_values > tolerance))
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > 0.0
        else float("inf")
    )
    warning = None
    if rank < n:
        warning = "Rank deficient: at least one local state direction is uncontrollable."
    elif condition_number > conditioning_threshold:
        warning = (
            "Full rank but ill-conditioned: controllability conclusions are "
            "sensitive to numerical precision and scaling."
        )

    return ControllabilityResult(
        matrix=controllability,
        rank=rank,
        state_dimension=n,
        fully_controllable=rank == n,
        rank_tolerance=float(tolerance),
        condition_number=condition_number,
        conditioning_warning=warning,
    )


def analyze_operating_point(
    vehicle: VehicleParameters,
    operating_state: StateArray,
    operating_input: ControlArray,
    gravity_m_s2: float = 9.81,
    equilibrium_tolerance: float = 1e-8,
    rank_tolerance: float | None = None,
) -> OperatingPointAnalysis:
    """Linearize an operating point and report local controllability."""
    linearization = linearize_dynamics(
        vehicle,
        operating_state,
        operating_input,
        gravity_m_s2,
        equilibrium_tolerance,
    )
    controllability = controllability_analysis(
        linearization.A, linearization.B, rank_tolerance
    )
    return OperatingPointAnalysis(linearization, controllability)
