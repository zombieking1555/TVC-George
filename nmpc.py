"""Nonlinear model-predictive control using the simulator's augmented plant."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from actuators import actuator_state_names, build_augmented_state
from augmented_dynamics import evaluate_augmented_dynamics, linearize_augmented_dynamics
from control_analysis import OperatingPointAnalysis, controllability_analysis
from controller import wrapped_angle_error
from parameters import SimulationConfig, VehicleParameters


class NonlinearMPCController:
    """Receding-horizon feedback over physical and dynamic actuator states.

    Controls are optimized over a finite horizon with bounded thrust and
    gimbal commands. Prediction uses the same nonlinear force, torque, thrust
    lag, gimbal lag, rate, and acceleration equations as the simulator.
    """

    display_name = "NMPC"

    def __init__(
        self,
        vehicle: VehicleParameters,
        actuator_config: SimulationConfig,
        equilibrium_state: ArrayLike,
        actuator_equilibrium_state: ArrayLike,
        equilibrium_input: ArrayLike,
        *,
        input_limits: tuple[tuple[float, float], tuple[float, float]],
        control_period_s: float = 0.05,
        horizon_steps: int = 16,
        max_iterations: int = 12,
    ) -> None:
        self.vehicle_parameters = vehicle
        self.actuator_config = actuator_config
        self.gravity_m_s2 = float(actuator_config.gravity_m_s2)
        self.equilibrium_state = np.asarray(equilibrium_state, dtype=float).copy()
        self.actuator_equilibrium_state = np.asarray(
            actuator_equilibrium_state, dtype=float
        ).copy()
        self.equilibrium_input = np.asarray(equilibrium_input, dtype=float).copy()
        limits = np.asarray(input_limits, dtype=float)
        if self.equilibrium_state.shape != (6,) or not np.all(np.isfinite(self.equilibrium_state)):
            raise ValueError("equilibrium_state must contain six finite values.")
        if self.actuator_equilibrium_state.shape != (3,) or not np.all(
            np.isfinite(self.actuator_equilibrium_state)
        ):
            raise ValueError("actuator_equilibrium_state must contain [thrust, gimbal, rate].")
        if self.equilibrium_input.shape != (2,) or not np.all(
            np.isfinite(self.equilibrium_input)
        ):
            raise ValueError("equilibrium_input must contain finite [thrust, gimbal].")
        if limits.shape != (2, 2) or not np.all(np.isfinite(limits)):
            raise ValueError("input_limits must contain finite thrust and gimbal bounds.")
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Input lower limits must not exceed upper limits.")
        if not np.isfinite(control_period_s) or control_period_s <= 0.0:
            raise ValueError("control_period_s must be finite and greater than zero.")
        if horizon_steps < 2:
            raise ValueError("horizon_steps must be at least two.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if not np.all((self.equilibrium_input >= limits[:, 0]) & (self.equilibrium_input <= limits[:, 1])):
            raise ValueError("equilibrium_input must lie within input_limits.")

        self.lower_input = limits[:, 0].copy()
        self.upper_input = limits[:, 1].copy()
        self.control_period_s = float(control_period_s)
        self.horizon_steps = int(horizon_steps)
        self.max_iterations = int(max_iterations)
        self._actuator_names = actuator_state_names(actuator_config)
        self._augmented_equilibrium = build_augmented_state(
            self.equilibrium_state,
            self.actuator_equilibrium_state,
            actuator_config,
        )
        if self._augmented_equilibrium.size != 9:
            raise ValueError("NMPC currently requires all three dynamic actuator states.")
        self._state_scales = np.array([1.0, 1.0, 1.0, 1.0, 0.20, 0.50])
        self._state_weights = np.array([8.0, 10.0, 3.0, 4.0, 8.0, 3.0])
        self._actuator_scales = np.array([5.0, max(abs(limits[1, 0]), abs(limits[1, 1]), 0.1), 2.6])
        self._actuator_weights = np.array([0.15, 0.7, 0.35])
        self._input_scales = np.array(
            [max(1.0, 0.5 * (limits[0, 1] - limits[0, 0])), max(abs(limits[1, 0]), abs(limits[1, 1]), 0.1)]
        )
        self._input_weights = np.array([0.25, 0.8])
        self._delta_input_weights = np.array([0.5, 4.0])
        self._previous_command = self.equilibrium_input.copy()
        self._warm_start = np.tile(self.equilibrium_input, (self.horizon_steps, 1))
        self.optimization_calls = 0
        self.optimization_successes = 0
        self.last_optimization_success = False
        self.last_optimization_message = "not run"
        self.last_optimization_iterations = 0

        linearization = linearize_augmented_dynamics(
            vehicle,
            self._augmented_equilibrium,
            self.equilibrium_input,
            actuator_config,
            input_bounds=(self.lower_input, self.upper_input),
        )
        if not linearization.is_equilibrium:
            raise ValueError("NMPC equilibrium is not an equilibrium of the augmented plant.")
        controllability = controllability_analysis(linearization.A, linearization.B)
        self.analysis = OperatingPointAnalysis(linearization, controllability)
        if controllability.conditioning_warning:
            warnings.warn(controllability.conditioning_warning, RuntimeWarning, stacklevel=2)

    def _rk4_step(
        self, state: NDArray[np.float64], command: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        step = self.control_period_s
        dynamics = lambda value: evaluate_augmented_dynamics(
            value, command, self.vehicle_parameters, self.actuator_config
        )
        k1 = dynamics(state)
        k2 = dynamics(state + 0.5 * step * k1)
        k3 = dynamics(state + 0.5 * step * k2)
        k4 = dynamics(state + step * k3)
        return state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    def _cost(self, sequence: NDArray[np.float64], state: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
        predicted = state.copy()
        total = 0.0
        prior_input = self._previous_command.copy()
        for command in sequence:
            predicted = self._rk4_step(predicted, command)
            error = predicted[:6] - reference
            error[4] = -wrapped_angle_error(reference[4], predicted[4])
            normalized_error = error / self._state_scales
            actuator_error = (predicted[6:9] - self.actuator_equilibrium_state) / self._actuator_scales
            normalized_input = (command - self.equilibrium_input) / self._input_scales
            normalized_delta = (command - prior_input) / self._input_scales
            total += float(np.dot(self._state_weights, normalized_error**2))
            total += float(np.dot(self._actuator_weights, actuator_error**2))
            total += float(np.dot(self._input_weights, normalized_input**2))
            total += float(np.dot(self._delta_input_weights, normalized_delta**2))
            prior_input = command
        terminal_error = predicted[:6] - reference
        terminal_error[4] = -wrapped_angle_error(reference[4], predicted[4])
        total += 5.0 * float(
            np.dot(self._state_weights, (terminal_error / self._state_scales) ** 2)
        )
        return total

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        state = np.asarray(state, dtype=float)
        reference = np.asarray(reference_state, dtype=float)
        if state.shape != self._augmented_equilibrium.shape:
            raise ValueError("NMPC state must contain six physical and three actuator values.")
        if reference.shape != (6,):
            raise ValueError("NMPC reference must contain six physical-state values.")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(reference)):
            raise ValueError("NMPC state and reference must be finite.")

        initial = self._warm_start.ravel().copy()
        bounds = list(zip(np.tile(self.lower_input, self.horizon_steps), np.tile(self.upper_input, self.horizon_steps)))

        def objective(flat: NDArray[np.float64]) -> float:
            return self._cost(flat.reshape(self.horizon_steps, 2), state, reference)

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iterations, "ftol": 2e-3, "maxls": 8},
        )
        self.optimization_calls += 1
        self.last_optimization_success = bool(result.success)
        self.last_optimization_message = str(result.message)
        self.last_optimization_iterations = int(result.nit)
        self.optimization_successes += int(result.success)
        if result.x.shape != initial.shape or not np.all(np.isfinite(result.x)):
            optimized = self._warm_start
        else:
            optimized = result.x.reshape(self.horizon_steps, 2)
        optimized = np.clip(optimized, self.lower_input, self.upper_input)
        output = optimized[0].copy()
        self._warm_start[:-1] = optimized[1:]
        self._warm_start[-1] = optimized[-1]
        self._previous_command = output.copy()
        return output

