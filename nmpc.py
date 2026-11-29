"""Nonlinear model-predictive control using the simulator's augmented plant.

The controller optimizes a finite sequence of thrust and gimbal commands.
Each candidate command sequence is applied to the nonlinear, actuator-aware
plant over a fixed prediction horizon, and the first command is then returned
as feedback.  This is the standard receding-horizon pattern: a new sequence is
optimized on every call, with the previous solution reused as a warm start.

The physical state is [x, z, vx, vz, theta, omega].  The NMPC prediction state
is augmented with dynamic actuator states in the order selected by the shared
actuator model: [thrust, gimbal_angle, gimbal_rate], omitting states that are
not enabled by the actuator configuration.  Commands remain [thrust, gimbal].
"""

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

    The optimization has one two-dimensional command per horizon step.  It
    minimizes tracked-state error while also penalizing actuator motion,
    command offsets from equilibrium, and command changes between consecutive
    steps.  Prediction uses exactly the same nonlinear force, torque, thrust
    lag, gimbal lag, rate, and acceleration equations as the simulator.

    The controller does not propagate uncertainty or enforce a terminal
    constraint; at each call it solves a finite-horizon nonlinear program,
    clips the returned sequence to the command bounds, and moves only the first
    command to the plant.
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
        # Keep copies of operating-point arrays because all subsequent
        # normalization and equilibrium-error calculations depend on them.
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

        # The actuator-aware plant is slightly slower to evaluate than the
        # reduced physical model, so the horizon and iteration budget are
        # intentionally configured by the caller.
        self.lower_input = limits[:, 0].copy()
        self.upper_input = limits[:, 1].copy()
        self.control_period_s = float(control_period_s)
        self.horizon_steps = int(horizon_steps)
        self.max_iterations = int(max_iterations)
        self._actuator_names = actuator_state_names(actuator_config)
        # Cache scalar plant constants used by the prediction loop.  The
        # optimizer evaluates this model thousands of times per simulation;
        # constructing validation objects and temporary arrays at each RK4
        # stage is needlessly expensive there.
        self._mass = float(vehicle.mass_kg)
        self._inertia = float(vehicle.moment_of_inertia_kg_m2)
        self._gravity = float(actuator_config.gravity_m_s2)
        self._rx, self._rz = vehicle.propulsion_offset_from_com_body_m
        self._thrust_lag = float(actuator_config.thrust_response_lag_s)
        self._gimbal_lag = float(actuator_config.gimbal_actuator_lag_s)
        self._max_gimbal_rate = float(actuator_config.maximum_gimbal_angular_velocity_rad_s)
        self._max_gimbal_accel = float(actuator_config.maximum_gimbal_angular_acceleration_rad_s2)
        self._min_gimbal_angle = float(actuator_config.minimum_gimbal_angle_rad)
        self._max_gimbal_angle = float(actuator_config.maximum_gimbal_angle_rad)
        self._min_thrust = float(actuator_config.minimum_thrust_n)
        self._max_thrust = float(actuator_config.maximum_thrust_n)
        self._fast_prediction = (
            self._thrust_lag > 0.0
            and self._gimbal_lag > 0.0
            and self._max_gimbal_rate > 0.0
            and np.isfinite(self._max_gimbal_rate)
            and self._max_gimbal_accel > 0.0
            and np.isfinite(self._max_gimbal_accel)
            and actuator_config.gimbal_position_resolution_rad == 0.0
            and actuator_config.gimbal_deadband_rad == 0.0
        )
        self._augmented_equilibrium = build_augmented_state(
            self.equilibrium_state,
            self.actuator_equilibrium_state,
            actuator_config,
        )
        if self._augmented_equilibrium.size != 9:
            raise ValueError("NMPC currently requires all three dynamic actuator states.")

        # State scales are all one, so the state weights below absorb the
        # previous scale-squared factors. This preserves each cost coefficient:
        # weight / scale**2 is unchanged from the prior tuning.
        # State order: [x, z, vx, vz, theta, omega]
        self._state_scales = np.ones(6)
        self._state_weights = np.array([100.0, 100.0, 5.0, 10 , 40.0, 12]) # prev x 25, theta 150
        
        self._actuator_scales = np.array([5.0, max(abs(limits[1, 0]), abs(limits[1, 1]), 0.1), 2.6])
        self._actuator_weights = np.array([0.15, 0.35, 0.35])
        self._input_scales = np.array(
            [max(1.0, 0.5 * (limits[0, 1] - limits[0, 0])), max(abs(limits[1, 0]), abs(limits[1, 1]), 0.1)]
        )
        self._input_weights = np.array([0.25, 0.25])  # prev: 0.25, 0.8
        # Penalizing consecutive-command differences produces smoother
        # actuation and discourages the optimizer from changing the gimbal
        # rapidly; the first delta is measured from the last applied command.
        self._delta_input_weights = np.array([0.5, 4.0])

        # Receding-horizon optimization is warm-started at equilibrium and
        # shifted toward the beginning of the horizon after each applied step.
        self._previous_command = self.equilibrium_input.copy()
        self._warm_start = np.tile(self.equilibrium_input, (self.horizon_steps, 1))

        # These counters expose optimizer health to diagnostics without adding
        # it to the control path or requiring exception handling around scipy.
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
        # The linearization and controllability analysis are design-time checks.
        # They verify the operating point and identify whether the NMPC plant
        # is numerically controllable, but prediction itself remains nonlinear.
        controllability = controllability_analysis(linearization.A, linearization.B)
        self.analysis = OperatingPointAnalysis(linearization, controllability)
        if controllability.conditioning_warning:
            warnings.warn(controllability.conditioning_warning, RuntimeWarning, stacklevel=2)

    def _rk4_step(
        self, state: NDArray[np.float64], command: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Advance the augmented plant by one control interval with RK4.

        Each stage evaluates the shared nonlinear dynamics at the same frozen
        command.  This represents actuator lag and limits internally rather
        than assuming that the desired command equals the actual actuator state.
        """
        step = self.control_period_s
        if not self._fast_prediction:
            dynamics = lambda value: evaluate_augmented_dynamics(
                value, command, self.vehicle_parameters, self.actuator_config
            )
            k1 = dynamics(state)
            k2 = dynamics(state + 0.5 * step * k1)
            k3 = dynamics(state + 0.5 * step * k2)
            k4 = dynamics(state + step * k3)
            return state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        # Inline the already-validated, fixed nine-state prediction model.
        # This is algebraically the same augmented dynamics as
        # evaluate_augmented_dynamics for the three actuator states required
        # by NMPC, while avoiding repeated validation, dataclass, dictionary,
        # and small-array allocation costs in every objective evaluation.
        thrust_command = float(np.clip(command[0], self._min_thrust, self._max_thrust))
        gimbal_command = float(
            np.clip(
                command[1], self._min_gimbal_angle, self._max_gimbal_angle
            )
        )

        def derivative(value: NDArray[np.float64]) -> NDArray[np.float64]:
            thrust_state = float(np.clip(value[6], self._min_thrust, self._max_thrust))
            thrust_rate = (thrust_command - thrust_state) / self._thrust_lag
            gimbal = float(
                np.clip(
                    value[7], self._min_gimbal_angle, self._max_gimbal_angle
                )
            )
            rate_state = float(value[8])
            gimbal_error = gimbal_command - gimbal
            requested = float(np.clip(gimbal_error / self._gimbal_lag,
                                      -self._max_gimbal_rate, self._max_gimbal_rate))
            gimbal_rate = float(np.clip(rate_state, -self._max_gimbal_rate,
                                        self._max_gimbal_rate))
            if (
                gimbal <= self._min_gimbal_angle and gimbal_rate < 0.0
            ) or (
                gimbal >= self._max_gimbal_angle and gimbal_rate > 0.0
            ):
                gimbal_rate = 0.0
            stopping = np.sqrt(
                2.0 * self._max_gimbal_accel * abs(gimbal_error)
            )
            braking_threshold = (
                np.sqrt(
                    (self._max_gimbal_accel * self._gimbal_lag) ** 2
                    + 2.0 * self._max_gimbal_accel * abs(gimbal_error)
                )
                - self._max_gimbal_accel * self._gimbal_lag
            )
            if abs(requested) > stopping:
                requested = float(np.sign(gimbal_error) * stopping)
            tracking_accel = np.clip(
                (requested - gimbal_rate) / self._gimbal_lag,
                -self._max_gimbal_accel,
                self._max_gimbal_accel,
            )
            brake_blend = np.clip(
                (gimbal_rate * np.sign(gimbal_error) - braking_threshold)
                / (0.25 * self._max_gimbal_accel * self._gimbal_lag),
                0.0,
                1.0,
            )
            gimbal_accel = (
                (1.0 - brake_blend) * tracking_accel
                - brake_blend
                * np.sign(gimbal_error)
                * self._max_gimbal_accel
            )

            theta = float(value[4])
            # R(theta) [T sin(gamma), T cos(gamma)] simplifies to
            # [T sin(gamma-theta), T cos(theta-gamma)].
            thrust = thrust_state
            delta = gimbal - theta
            ax = thrust * np.sin(delta) / self._mass
            az = thrust * np.cos(delta) / self._mass - self._gravity
            torque = self._rx * thrust * np.cos(gimbal) - self._rz * thrust * np.sin(gimbal)
            return np.array((value[2], value[3], ax, az, value[5],
                             torque / self._inertia, thrust_rate, gimbal_rate,
                             gimbal_accel), dtype=float)

        k1 = derivative(state)
        k2 = derivative(state + 0.5 * step * k1)
        k3 = derivative(state + 0.5 * step * k2)
        k4 = derivative(state + step * k3)
        return state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    def _cost(self, sequence: NDArray[np.float64], state: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
        """Score a complete horizon of [thrust, gimbal] commands.

        The sequence is simulated from the current measured augmented state.
        At every step, normalized physical error, actuator-error, command
        offset, and command-rate penalties are accumulated.  Reference tracking
        is strongest near the end through a separate terminal term.
        """
        predicted = state.copy()
        total = 0.0
        prior_input = self._previous_command.copy()
        for command in sequence:
            predicted = self._rk4_step(predicted, command)
            error = predicted[:6] - reference
            # Pitch is periodic.  Replace ordinary subtraction with the shortest
            # signed wrap-around error so predictions near +/-pi do not imply
            # a large jump in the cost.
            error[4] = -wrapped_angle_error(reference[4], predicted[4])
            normalized_error = error / self._state_scales
            actuator_error = (predicted[6:9] - self.actuator_equilibrium_state) / self._actuator_scales
            normalized_input = (command - self.equilibrium_input) / self._input_scales
            normalized_delta = (command - prior_input) / self._input_scales

            # State and actuator terms prevent drift in both the rigid body and
            # its internal actuator dynamics.  Input terms bias the solution
            # toward equilibrium and limit abrupt changes in consecutive inputs.
            total += float(np.dot(self._state_weights, normalized_error**2))
            total += float(np.dot(self._actuator_weights, actuator_error**2))
            total += float(np.dot(self._input_weights, normalized_input**2))
            total += float(np.dot(self._delta_input_weights, normalized_delta**2))
            prior_input = command

        # A stronger terminal weight approximates the benefit of settling at
        # the reference rather than merely minimizing the sampled horizon.
        terminal_error = predicted[:6] - reference
        terminal_error[4] = -wrapped_angle_error(reference[4], predicted[4])
        total += 5.0 * float(
            np.dot(self._state_weights, (terminal_error / self._state_scales) ** 2)
        )
        return total

    def _cost_batch(
        self, sequences: NDArray[np.float64], state: NDArray[np.float64],
        reference: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate a batch of horizon sequences with shared Python loops."""
        batch_size = sequences.shape[0]
        predicted = np.broadcast_to(state, (batch_size, state.size)).copy()
        totals = np.zeros(batch_size)
        prior = np.broadcast_to(self._previous_command, (batch_size, 2))

        def rk4(states: NDArray[np.float64], commands: NDArray[np.float64]) -> NDArray[np.float64]:
            step = self.control_period_s
            thrust_command = np.clip(commands[:, 0], self._min_thrust, self._max_thrust)
            gimbal_command = np.clip(
                commands[:, 1], self._min_gimbal_angle, self._max_gimbal_angle
            )

            def derivative(values: NDArray[np.float64]) -> NDArray[np.float64]:
                thrust = np.clip(values[:, 6], self._min_thrust, self._max_thrust)
                thrust_rate = (thrust_command - thrust) / self._thrust_lag
                gimbal = np.clip(
                    values[:, 7], self._min_gimbal_angle, self._max_gimbal_angle
                )
                error = gimbal_command - gimbal
                requested = np.clip(error / self._gimbal_lag,
                                    -self._max_gimbal_rate, self._max_gimbal_rate)
                rate = np.clip(values[:, 8], -self._max_gimbal_rate,
                               self._max_gimbal_rate)
                rate = np.where(
                    ((gimbal <= self._min_gimbal_angle) & (rate < 0.0))
                    | ((gimbal >= self._max_gimbal_angle) & (rate > 0.0)),
                    0.0,
                    rate,
                )
                stopping = np.sqrt(
                    2.0 * self._max_gimbal_accel * np.abs(error)
                )
                braking_threshold = (
                    np.sqrt(
                        (self._max_gimbal_accel * self._gimbal_lag) ** 2
                        + 2.0 * self._max_gimbal_accel * np.abs(error)
                    )
                    - self._max_gimbal_accel * self._gimbal_lag
                )
                requested = np.where(
                    np.abs(requested) > stopping,
                    np.sign(error) * stopping,
                    requested,
                )
                tracking_accel = np.clip(
                    (requested - rate) / self._gimbal_lag,
                    -self._max_gimbal_accel,
                    self._max_gimbal_accel,
                )
                brake_blend = np.clip(
                    (rate * np.sign(error) - braking_threshold)
                    / (0.25 * self._max_gimbal_accel * self._gimbal_lag),
                    0.0,
                    1.0,
                )
                accel = (
                    (1.0 - brake_blend) * tracking_accel
                    - brake_blend * np.sign(error) * self._max_gimbal_accel
                )
                delta = gimbal - values[:, 4]
                return np.column_stack((
                    values[:, 2], values[:, 3],
                    thrust * np.sin(delta) / self._mass,
                    thrust * np.cos(delta) / self._mass - self._gravity,
                    values[:, 5],
                    (self._rx * thrust * np.cos(gimbal)
                     - self._rz * thrust * np.sin(gimbal)) / self._inertia,
                    thrust_rate, rate, accel,
                ))

            k1 = derivative(states)
            k2 = derivative(states + 0.5 * step * k1)
            k3 = derivative(states + 0.5 * step * k2)
            k4 = derivative(states + step * k3)
            return states + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

        for step_index in range(self.horizon_steps):
            command = sequences[:, step_index, :]
            predicted = rk4(predicted, command)
            error = predicted[:, :6] - reference
            error[:, 4] = (predicted[:, 4] - reference[4] + np.pi) % (2.0 * np.pi) - np.pi
            actuator_error = (predicted[:, 6:9] - self.actuator_equilibrium_state) / self._actuator_scales
            input_error = (command - self.equilibrium_input) / self._input_scales
            delta_error = (command - prior) / self._input_scales
            totals += (np.sum(self._state_weights * (error / self._state_scales) ** 2, axis=1)
                       + np.sum(self._actuator_weights * actuator_error ** 2, axis=1)
                       + np.sum(self._input_weights * input_error ** 2, axis=1)
                       + np.sum(self._delta_input_weights * delta_error ** 2, axis=1))
            prior = command
        terminal_error = predicted[:, :6] - reference
        terminal_error[:, 4] = (predicted[:, 4] - reference[4] + np.pi) % (2.0 * np.pi) - np.pi
        totals += 5.0 * np.sum(
            self._state_weights * (terminal_error / self._state_scales) ** 2,
            axis=1,
        )
        return totals

    def command(
        self,
        state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the first command of an optimized feasible horizon.

        The measured state includes dynamic actuators, while the reference
        remains a six-state physical trajectory value.  scipy is given a flat
        horizon vector and bounds, and the objective reshapes it into one
        [thrust, gimbal] command per prediction step.
        """
        state = np.asarray(state, dtype=float)
        reference = np.asarray(reference_state, dtype=float)
        if state.shape != self._augmented_equilibrium.shape:
            raise ValueError("NMPC state must contain six physical and three actuator values.")
        if reference.shape != (6,):
            raise ValueError("NMPC reference must contain six physical-state values.")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(reference)):
            raise ValueError("NMPC state and reference must be finite.")

        # Warm-starting with the shifted previous horizon avoids starting every
        # solve from equilibrium and is especially useful under tight iteration
        # budgets.  Repeated flat bounds encode the same thrust/gimbal limits
        # on every horizon coordinate.
        initial = self._warm_start.ravel().copy()
        bounds = list(zip(np.tile(self.lower_input, self.horizon_steps), np.tile(self.upper_input, self.horizon_steps)))

        def objective(flat: NDArray[np.float64]) -> float:
            return self._cost(flat.reshape(self.horizon_steps, 2), state, reference)

        vectorized_gradient = self._fast_prediction
        if vectorized_gradient:
            coordinate_count = initial.size
            candidate_inputs = np.repeat(initial[None, :], coordinate_count + 1, axis=0)
            # Match L-BFGS-B's default absolute finite-difference step for
            # forward differences; at an upper bound, step inward instead.
            finite_difference_step = 1e-8
            lower = np.tile(self.lower_input, self.horizon_steps)
            upper = np.tile(self.upper_input, self.horizon_steps)

            def objective_with_gradient(flat: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
                candidate_inputs[:] = flat
                directions = np.where(
                    flat + finite_difference_step <= upper,
                    finite_difference_step,
                    -finite_difference_step,
                )
                coordinates = np.arange(coordinate_count)
                candidate_inputs[1 + coordinates, coordinates] += directions
                costs = self._cost_batch(
                    candidate_inputs.reshape(coordinate_count + 1, self.horizon_steps, 2),
                    state, reference,
                )
                gradient = (costs[1:] - costs[0]) / directions
                return float(costs[0]), gradient

        # The fast model supplies all one-sided finite differences in a single
        # batched objective call. Other actuator configurations retain SciPy's
        # original numerical differentiation. Existing convergence and
        # line-search limits remain unchanged.
        result = minimize(
            objective_with_gradient if vectorized_gradient else objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            jac=True if vectorized_gradient else None,
            options={"maxiter": self.max_iterations, "ftol": 2e-3, "maxls": 8},
        )
        self.optimization_calls += 1
        self.last_optimization_success = bool(result.success)
        self.last_optimization_message = str(result.message)
        self.last_optimization_iterations = int(result.nit)
        self.optimization_successes += int(result.success)
        if result.x.shape != initial.shape or not np.all(np.isfinite(result.x)):
            # A malformed or nonfinite result cannot be sent to the plant.
            # Retaining the warm start is safer than introducing an optimizer
            # implementation detail as a control action.
            optimized = self._warm_start
        else:
            optimized = result.x.reshape(self.horizon_steps, 2)
        optimized = np.clip(optimized, self.lower_input, self.upper_input)

        # Receding-horizon update: apply only index zero now, then shift the
        # remaining commands forward and duplicate the final command as a
        # conservative warm start for the next solve.
        output = optimized[0].copy()
        self._warm_start[:-1] = optimized[1:]
        self._warm_start[-1] = optimized[-1]
        self._previous_command = output.copy()
        return output

