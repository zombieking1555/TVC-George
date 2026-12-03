"""Receding-horizon nonlinear control for the 3D single-propeller vehicle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from tvc_drone.physics.actuators import (
    ActuatorParameters3D,
    constrain_actuator_state_3d,
    evaluate_actuator_dynamics_3d,
    normalize_actuator_state_3d,
)
from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_error_rotation_vector,
    quaternion_to_rotation_matrix,
)
from tvc_drone.physics.physics_3d import VehicleParameters3D, evaluate_dynamics_3d
from tvc_drone.sim.references_3d import ReferenceState3D

_PHYSICAL_STATE_DIMENSION_3D = 13
_AUGMENTED_STATE_DIMENSION_3D = 18


@dataclass(frozen=True)
class NMPCWeights3D:
    """Non-negative weights for tracking and regularizing a 3D control horizon."""

    position: tuple[float, float, float] = (300.0, 300.0, 300.0)
    velocity: tuple[float, float, float] = (50.0, 50.0, 70.0)
    attitude: tuple[float, float, float] = (8.0, 8.0, 0.0)
    angular_velocity: tuple[float, float, float] = (4.0, 4.0, 0.0)
    actuator: tuple[float, float, float] = (0.2, 0.5, 0.5)
    actuator_rate: tuple[float, float] = (0.1, 0.1)
    command: tuple[float, float, float] = (0.05, 0.1, 0.1)
    command_delta: tuple[float, float, float] = (0.1, 0.5, 0.5)
    terminal_multiplier: float = 8.0

    def __post_init__(self) -> None:
        for name, value in (
            ("position", self.position),
            ("velocity", self.velocity),
            ("attitude", self.attitude),
            ("angular_velocity", self.angular_velocity),
            ("actuator", self.actuator),
            ("command", self.command),
            ("command_delta", self.command_delta),
        ):
            vector = np.asarray(value, dtype=float)
            if (
                vector.shape != (3,)
                or not np.all(np.isfinite(vector))
                or np.any(vector < 0.0)
            ):
                raise ValueError(f"{name} weights must be three finite non-negative values.")
            object.__setattr__(self, name, tuple(float(component) for component in vector))
        actuator_rate = np.asarray(self.actuator_rate, dtype=float)
        if (
            actuator_rate.shape != (2,)
            or not np.all(np.isfinite(actuator_rate))
            or np.any(actuator_rate < 0.0)
        ):
            raise ValueError(
                "actuator_rate weights must be two finite non-negative values."
            )
        object.__setattr__(
            self,
            "actuator_rate",
            tuple(float(component) for component in actuator_rate),
        )
        if (
            not np.isfinite(self.terminal_multiplier)
            or self.terminal_multiplier <= 0.0
        ):
            raise ValueError("terminal_multiplier must be finite and positive.")
        object.__setattr__(
            self, "terminal_multiplier", float(self.terminal_multiplier)
        )


@dataclass(frozen=True)
class NMPCConfig3D:
    """Horizon, solver, and weight settings for 3D NMPC."""

    control_period_s: float = 0.05
    horizon_steps: int = 12
    control_hold_steps: int = 2
    max_iterations: int = 20
    solver_ftol: float = 1e-5
    solver_maxls: int = 15
    integral_position_gain: tuple[float, float, float] = (0.3, 0.3, 0.3)
    integral_position_limit_m_s: tuple[float, float, float] = (1.0, 1.0, 1.0)
    weights: NMPCWeights3D = NMPCWeights3D()

    def __post_init__(self) -> None:
        if not np.isfinite(self.control_period_s) or self.control_period_s <= 0.0:
            raise ValueError("control_period_s must be finite and positive.")
        if self.horizon_steps < 2:
            raise ValueError("horizon_steps must be at least two.")
        if self.control_hold_steps < 1:
            raise ValueError("control_hold_steps must be positive.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if not np.isfinite(self.solver_ftol) or self.solver_ftol <= 0.0:
            raise ValueError("solver_ftol must be finite and positive.")
        if self.solver_maxls < 1:
            raise ValueError("solver_maxls must be positive.")
        for name, value, allow_zero in (
            ("integral_position_gain", self.integral_position_gain, True),
            ("integral_position_limit_m_s", self.integral_position_limit_m_s, False),
        ):
            vector = np.asarray(value, dtype=float)
            if (
                vector.shape != (3,)
                or not np.all(np.isfinite(vector))
                or np.any(vector < 0.0 if allow_zero else vector <= 0.0)
            ):
                qualification = "non-negative" if allow_zero else "positive"
                raise ValueError(
                    f"{name} must contain three finite {qualification} values."
                )
            object.__setattr__(
                self, name, tuple(float(component) for component in vector)
            )
        if not isinstance(self.weights, NMPCWeights3D):
            raise ValueError("weights must be an NMPCWeights3D.")


class NonlinearMPCController3D:
    """Optimize bounded thrust and two gimbal targets over a nonlinear horizon.

    State inputs are the measured or estimated 13-state plant state and actual
    actuator state [thrust, gimbal_1, gimbal_2, rate_1, rate_2]. Commands
    contain one thrust and two gimbal targets; there is no motor mixer or rotor
    allocation.
    """

    display_name = "3D NMPC"

    def __init__(
        self,
        vehicle: VehicleParameters3D,
        actuator_parameters: ActuatorParameters3D,
        equilibrium_state: ArrayLike,
        actuator_equilibrium_state: ArrayLike,
        equilibrium_command: ArrayLike,
        *,
        config: NMPCConfig3D | None = None,
        control_period_s: float | None = None,
        horizon_steps: int | None = None,
        control_hold_steps: int | None = None,
        max_iterations: int | None = None,
        weights: NMPCWeights3D | None = None,
        gravity_m_s2: float = 9.81,
    ) -> None:
        config = NMPCConfig3D() if config is None else config
        if not isinstance(config, NMPCConfig3D):
            raise ValueError("config must be an NMPCConfig3D.")
        control_period_s = (
            config.control_period_s if control_period_s is None else control_period_s
        )
        horizon_steps = config.horizon_steps if horizon_steps is None else horizon_steps
        control_hold_steps = (
            config.control_hold_steps
            if control_hold_steps is None
            else control_hold_steps
        )
        max_iterations = (
            config.max_iterations if max_iterations is None else max_iterations
        )
        weights = config.weights if weights is None else weights
        if not isinstance(weights, NMPCWeights3D):
            raise ValueError("weights must be an NMPCWeights3D.")

        self.vehicle_parameters = vehicle
        self.actuator_parameters = actuator_parameters
        self.equilibrium_state = np.asarray(equilibrium_state, dtype=float).copy()
        self.actuator_equilibrium_state = normalize_actuator_state_3d(
            actuator_equilibrium_state
        )
        self.equilibrium_command = np.asarray(equilibrium_command, dtype=float).copy()
        if self.equilibrium_state.shape != (_PHYSICAL_STATE_DIMENSION_3D,) or not np.all(
            np.isfinite(self.equilibrium_state)
        ):
            raise ValueError("equilibrium_state must contain thirteen finite values.")
        if self.equilibrium_command.shape != (3,) or not np.all(
            np.isfinite(self.equilibrium_command)
        ):
            raise ValueError("equilibrium_command must contain three finite values.")
        if not np.isfinite(control_period_s) or control_period_s <= 0.0:
            raise ValueError("control_period_s must be finite and positive.")
        if horizon_steps < 2:
            raise ValueError("horizon_steps must be at least two.")
        if control_hold_steps < 1:
            raise ValueError("control_hold_steps must be positive.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if not np.isfinite(gravity_m_s2) or gravity_m_s2 < 0.0:
            raise ValueError("gravity_m_s2 must be finite and non-negative.")
        if not np.allclose(self.actuator_equilibrium_state[:3], self.equilibrium_command, atol=1e-8) or not np.allclose(
            self.actuator_equilibrium_state[3:], 0.0, atol=1e-8
        ):
            raise ValueError(
                "Equilibrium actuator states must match the equilibrium command."
            )

        self.equilibrium_state[6:10] = normalize_quaternion(
            self.equilibrium_state[6:10]
        )
        self.gravity_m_s2 = float(gravity_m_s2)
        self.control_period_s = float(control_period_s)
        self.horizon_steps = int(horizon_steps)
        self.control_hold_steps = int(control_hold_steps)
        self._control_phase = 0
        self._set_control_grid(0)
        self.max_iterations = int(max_iterations)
        self.weights = weights
        self._solver_ftol = config.solver_ftol
        self._solver_maxls = config.solver_maxls
        self.lower_input = np.array(
            [
                actuator_parameters.minimum_thrust_n,
                *actuator_parameters.minimum_gimbal_angle_rad,
            ],
            dtype=float,
        )
        self.upper_input = np.array(
            [
                actuator_parameters.maximum_thrust_n,
                *actuator_parameters.maximum_gimbal_angle_rad,
            ],
            dtype=float,
        )
        if np.any(self.equilibrium_command < self.lower_input) or np.any(
            self.equilibrium_command > self.upper_input
        ):
            raise ValueError("Equilibrium command must lie within actuator limits.")

        plant_at_equilibrium = evaluate_dynamics_3d(
            self.equilibrium_state,
            self.actuator_equilibrium_state[:3],
            vehicle,
            self.gravity_m_s2,
        )
        actuator_at_equilibrium = evaluate_actuator_dynamics_3d(
            self.actuator_equilibrium_state,
            self.equilibrium_command,
            actuator_parameters,
            apply_command_imperfections=False,
        )
        if (
            np.linalg.norm(plant_at_equilibrium.state_derivative, ord=np.inf) > 1e-8
            or np.linalg.norm(
                actuator_at_equilibrium.state_derivative, ord=np.inf
            ) > 1e-8
        ):
            raise ValueError("NMPC operating point must be an equilibrium.")

        minimum_gimbal = np.asarray(
            actuator_parameters.minimum_gimbal_angle_rad, dtype=float
        )
        maximum_gimbal = np.asarray(
            actuator_parameters.maximum_gimbal_angle_rad, dtype=float
        )
        gimbal_scale = np.maximum.reduce(
            (np.abs(minimum_gimbal), np.abs(maximum_gimbal), np.full(2, 0.1))
        )
        self._position_scale = np.ones(3)
        self._velocity_scale = np.ones(3)
        self._attitude_scale = np.full(3, 0.25)
        self._angular_velocity_scale = np.ones(3)
        self._actuator_scale = np.array(
            [
                max(1.0, abs(self.actuator_equilibrium_state[0])),
                *gimbal_scale,
                *np.maximum(
                    np.asarray(
                        actuator_parameters.maximum_gimbal_angular_velocity_rad_s,
                        dtype=float,
                    ),
                    1.0,
                ),
            ],
            dtype=float,
        )
        self._input_scale = np.array(
            [
                max(
                    1.0,
                    actuator_parameters.maximum_thrust_n
                    - actuator_parameters.minimum_thrust_n,
                ),
                *gimbal_scale,
            ],
            dtype=float,
        )
        self._minimum_gimbal = np.asarray(
            actuator_parameters.minimum_gimbal_angle_rad, dtype=float
        )
        self._maximum_gimbal = np.asarray(
            actuator_parameters.maximum_gimbal_angle_rad, dtype=float
        )
        self._propulsion_arm = (
            np.asarray(vehicle.propulsion_point_body_m, dtype=float)
            - np.asarray(vehicle.center_of_mass_body_m, dtype=float)
        )
        self._inertia_tensor = np.asarray(
            vehicle.inertia_tensor_body_kg_m2, dtype=float
        )
        self._inverse_inertia = np.linalg.inv(self._inertia_tensor)
        self._previous_command = self.equilibrium_command.copy()
        self._integral_position_error = np.zeros(3, dtype=float)
        self._integral_position_gain = np.asarray(
            config.integral_position_gain, dtype=float
        )
        self._integral_position_limit = np.asarray(
            config.integral_position_limit_m_s, dtype=float
        )
        self._warm_start = np.tile(
            self.equilibrium_command, (self.control_knots, 1)
        )

        self.optimization_calls = 0
        self.optimization_successes = 0
        self.last_optimization_success = False
        self.last_optimization_message = "not run"
        self.last_optimization_iterations = 0
        self.last_optimization_function_evaluations = 0
        self.last_optimization_objective = float("nan")

    @property
    def previous_command(self) -> NDArray[np.float64]:
        """Return the last issued target command for actuator-rate estimation."""
        return self._previous_command.copy()

    def apply_integral_trim(
        self,
        command: ArrayLike,
        physical_state: ArrayLike,
        reference_state: ArrayLike | ReferenceState3D,
        elapsed_s: float,
    ) -> NDArray[np.float64]:
        """Accumulate position error and compensate it as a bounded force trim."""
        target = np.asarray(command, dtype=float)
        state = np.asarray(physical_state, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("command must contain three finite values.")
        if state.shape != (_PHYSICAL_STATE_DIMENSION_3D,) or not np.all(
            np.isfinite(state)
        ):
            raise ValueError("physical_state must contain thirteen finite values.")
        if not np.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise ValueError("elapsed_s must be finite and non-negative.")
        state = state.copy()
        state[6:10] = normalize_quaternion(state[6:10])
        reference = self._prepare_reference(reference_state)[0]
        position_error = state[:3] - reference[:3]
        self._integral_position_error = np.clip(
            self._integral_position_error + position_error * elapsed_s,
            -self._integral_position_limit,
            self._integral_position_limit,
        )
        correction_world_m_s2 = (
            -self._integral_position_gain * self._integral_position_error
        )
        correction_body_n = (
            self.vehicle_parameters.mass_kg
            * quaternion_to_rotation_matrix(state[6:10]).T
            @ correction_world_m_s2
        )

        thrust, alpha, beta = target
        force_body_n = np.array(
            [
                thrust * np.sin(alpha) * np.cos(beta),
                -thrust * np.sin(beta),
                thrust * np.cos(alpha) * np.cos(beta),
            ]
        )
        trimmed_force = force_body_n + correction_body_n
        trimmed_thrust = float(np.linalg.norm(trimmed_force))
        if trimmed_thrust <= 1e-12:
            return np.clip(target, self.lower_input, self.upper_input)
        trimmed = np.array(
            [
                trimmed_thrust,
                np.arctan2(trimmed_force[0], trimmed_force[2]),
                np.arcsin(np.clip(-trimmed_force[1] / trimmed_thrust, -1.0, 1.0)),
            ],
            dtype=float,
        )
        return np.clip(trimmed, self.lower_input, self.upper_input)

    def _dynamics(
        self, augmented_state: NDArray[np.float64], command: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        physical_state = augmented_state[:_PHYSICAL_STATE_DIMENSION_3D]
        actuator_state = augmented_state[_PHYSICAL_STATE_DIMENSION_3D:]
        actuator = evaluate_actuator_dynamics_3d(
            actuator_state,
            command,
            self.actuator_parameters,
            apply_command_imperfections=False,
        )
        physical = evaluate_dynamics_3d(
            physical_state,
            actuator.actual_control,
            self.vehicle_parameters,
            self.gravity_m_s2,
        )
        return np.concatenate(
            (physical.state_derivative, actuator.state_derivative)
        )

    def _rk4_step(
        self,
        augmented_state: ArrayLike,
        command: ArrayLike,
    ) -> NDArray[np.float64]:
        """Integrate one nonlinear prediction interval with quaternion normalization."""
        state = np.asarray(augmented_state, dtype=float)
        desired = np.asarray(command, dtype=float)
        if state.shape != (_AUGMENTED_STATE_DIMENSION_3D,) or not np.all(
            np.isfinite(state)
        ):
            raise ValueError("augmented_state must contain eighteen finite values.")
        if desired.shape != (3,) or not np.all(np.isfinite(desired)):
            raise ValueError("command must contain three finite values.")
        desired = np.clip(desired, self.lower_input, self.upper_input)
        step = self.control_period_s
        k1 = self._dynamics(state, desired)
        stage = state + 0.5 * step * k1
        stage[13:] = constrain_actuator_state_3d(
            stage[13:], self.actuator_parameters
        )
        k2 = self._dynamics(stage, desired)
        stage = state + 0.5 * step * k2
        stage[13:] = constrain_actuator_state_3d(
            stage[13:], self.actuator_parameters
        )
        k3 = self._dynamics(stage, desired)
        stage = state + step * k3
        stage[13:] = constrain_actuator_state_3d(
            stage[13:], self.actuator_parameters
        )
        k4 = self._dynamics(stage, desired)
        result = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        result[6:10] = normalize_quaternion(result[6:10])
        result[13:] = constrain_actuator_state_3d(
            result[13:], self.actuator_parameters
        )
        return result

    def _dynamics_batch(
        self,
        augmented_states: NDArray[np.float64],
        commands: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate the same 3D plant and actuator equations for a batch."""
        physical = augmented_states[:, :_PHYSICAL_STATE_DIMENSION_3D]
        actuator_state = augmented_states[:, _PHYSICAL_STATE_DIMENSION_3D:]
        projected = self._constrain_actuator_batch(actuator_state)
        actual, actuator_derivative = self._actuator_dynamics_batch(
            projected, commands
        )

        quaternion = physical[:, 6:10]
        quaternion = quaternion / np.linalg.norm(
            quaternion, axis=1, keepdims=True
        )
        qw, qx, qy, qz = quaternion.T
        rotation = np.empty((physical.shape[0], 3, 3), dtype=float)
        rotation[:, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        rotation[:, 0, 1] = 2.0 * (qx * qy - qz * qw)
        rotation[:, 0, 2] = 2.0 * (qx * qz + qy * qw)
        rotation[:, 1, 0] = 2.0 * (qx * qy + qz * qw)
        rotation[:, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
        rotation[:, 1, 2] = 2.0 * (qy * qz - qx * qw)
        rotation[:, 2, 0] = 2.0 * (qx * qz - qy * qw)
        rotation[:, 2, 1] = 2.0 * (qy * qz + qx * qw)
        rotation[:, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)

        thrust = actual[:, 0]
        alpha, beta = actual[:, 1:3].T
        thrust_body = np.column_stack(
            (
                thrust * np.sin(alpha) * np.cos(beta),
                -thrust * np.sin(beta),
                thrust * np.cos(alpha) * np.cos(beta),
            )
        )
        thrust_world = np.einsum("bij,bj->bi", rotation, thrust_body)
        gravity_force = np.array(
            [0.0, 0.0, -self.vehicle_parameters.mass_kg * self.gravity_m_s2]
        )
        acceleration = (
            thrust_world + gravity_force
        ) / self.vehicle_parameters.mass_kg

        angular_velocity = physical[:, 10:13]
        angular_momentum = np.einsum(
            "ij,bj->bi", self._inertia_tensor, angular_velocity
        )
        torque = np.cross(self._propulsion_arm, thrust_body) - np.cross(
            angular_velocity, angular_momentum
        )
        angular_acceleration = np.einsum(
            "ij,bj->bi", self._inverse_inertia, torque
        )
        quaternion_derivative = 0.5 * np.column_stack(
            (
                -np.sum(quaternion[:, 1:4] * angular_velocity, axis=1),
                quaternion[:, 0, None] * angular_velocity
                + np.cross(quaternion[:, 1:4], angular_velocity),
            )
        )
        return np.column_stack(
            (
                physical[:, 3:6],
                acceleration,
                quaternion_derivative,
                angular_acceleration,
                actuator_derivative,
            )
        )

    def _constrain_actuator_batch(
        self, actuator_states: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        config = self.actuator_parameters
        projected = actuator_states.copy()
        projected[:, 0] = np.clip(
            projected[:, 0], config.minimum_thrust_n, config.maximum_thrust_n
        )
        lower = np.asarray(config.minimum_gimbal_angle_rad, dtype=float)
        upper = np.asarray(config.maximum_gimbal_angle_rad, dtype=float)
        maximum_rates = np.asarray(
            config.maximum_gimbal_angular_velocity_rad_s, dtype=float
        )
        projected[:, 1:3] = np.clip(projected[:, 1:3], lower, upper)
        projected[:, 3:5] = np.clip(
            projected[:, 3:5], -maximum_rates, maximum_rates
        )
        at_stop = (
            ((projected[:, 1:3] <= lower) & (projected[:, 3:5] < 0.0))
            | ((projected[:, 1:3] >= upper) & (projected[:, 3:5] > 0.0))
        )
        projected[:, 3:5] = np.where(at_stop, 0.0, projected[:, 3:5])
        return projected

    def _actuator_dynamics_batch(
        self,
        actuator_states: NDArray[np.float64],
        commands: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        config = self.actuator_parameters
        lower = np.asarray(config.minimum_gimbal_angle_rad, dtype=float)
        upper = np.asarray(config.maximum_gimbal_angle_rad, dtype=float)
        maximum_rates = np.asarray(
            config.maximum_gimbal_angular_velocity_rad_s, dtype=float
        )
        target = commands.copy()
        target[:, 0] = np.clip(
            target[:, 0], config.minimum_thrust_n, config.maximum_thrust_n
        )
        target[:, 1:3] = np.clip(target[:, 1:3], lower, upper)

        actual = actuator_states[:, :3].copy()
        rates = np.clip(
            actuator_states[:, 3:5], -maximum_rates, maximum_rates
        )
        at_stop = (
            ((actual[:, 1:3] <= lower) & (rates < 0.0))
            | ((actual[:, 1:3] >= upper) & (rates > 0.0))
        )
        rates = np.where(at_stop, 0.0, rates)

        errors = target[:, 1:3] - actual[:, 1:3]
        lags = np.asarray(config.gimbal_response_lag_s, dtype=float)
        acceleration_limits = np.asarray(
            config.maximum_gimbal_angular_acceleration_rad_s2, dtype=float
        )
        direction = np.sign(errors)
        requested_rates = np.clip(
            errors / lags, -maximum_rates, maximum_rates
        )
        finite_limits = np.isfinite(acceleration_limits)
        stopping_speed = np.sqrt(
            2.0 * np.where(finite_limits, acceleration_limits, 0.0)
            * np.abs(errors)
        )
        requested_rates = np.where(
            finite_limits,
            np.clip(requested_rates, -stopping_speed, stopping_speed),
            requested_rates,
        )
        tracking_acceleration = (requested_rates - rates) / lags
        safe_acceleration_limits = np.where(
            finite_limits, acceleration_limits, 1.0
        )
        lag_stopping_speed = (
            np.sqrt(
                (safe_acceleration_limits * lags) ** 2
                + 2.0 * safe_acceleration_limits * np.abs(errors)
            )
            - safe_acceleration_limits * lags
        )
        velocity_toward_target = rates * direction
        brake_blend = np.clip(
            (
                velocity_toward_target - lag_stopping_speed
            )
            / np.maximum(0.25 * safe_acceleration_limits * lags, 1e-12),
            0.0,
            1.0,
        )
        finite_acceleration = (
            (1.0 - brake_blend) * tracking_acceleration
            - brake_blend * direction * safe_acceleration_limits
        )
        acceleration = np.where(
            finite_limits, finite_acceleration, tracking_acceleration
        )
        acceleration = np.clip(
            acceleration, -acceleration_limits, acceleration_limits
        )
        at_travel_stop = (
            ((actual[:, 1:3] <= lower) & (acceleration < 0.0))
            | ((actual[:, 1:3] >= upper) & (acceleration > 0.0))
        )
        acceleration = np.where(at_travel_stop, 0.0, acceleration)
        at_rate_limit = np.abs(rates) >= maximum_rates
        acceleration = np.where(
            at_rate_limit & (rates * acceleration > 0.0), 0.0, acceleration
        )

        derivative = np.column_stack(
            (
                (target[:, 0] - actual[:, 0]) / config.thrust_response_lag_s,
                rates,
                acceleration,
            )
        )
        return actual, derivative

    def _rk4_step_batch(
        self,
        augmented_states: NDArray[np.float64],
        commands: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        step = self.control_period_s
        k1 = self._dynamics_batch(augmented_states, commands)
        stage = augmented_states + 0.5 * step * k1
        stage[:, 13:] = self._constrain_actuator_batch(stage[:, 13:])
        k2 = self._dynamics_batch(stage, commands)
        stage = augmented_states + 0.5 * step * k2
        stage[:, 13:] = self._constrain_actuator_batch(stage[:, 13:])
        k3 = self._dynamics_batch(stage, commands)
        stage = augmented_states + step * k3
        stage[:, 13:] = self._constrain_actuator_batch(stage[:, 13:])
        k4 = self._dynamics_batch(stage, commands)
        result = augmented_states + step * (
            k1 + 2.0 * k2 + 2.0 * k3 + k4
        ) / 6.0
        result[:, 6:10] /= np.linalg.norm(
            result[:, 6:10], axis=1, keepdims=True
        )
        result[:, 13:] = self._constrain_actuator_batch(result[:, 13:])
        return result

    @staticmethod
    def _rotation_error_batch(
        quaternion: NDArray[np.float64],
        reference_quaternion: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        normalized = quaternion / np.linalg.norm(
            quaternion, axis=1, keepdims=True
        )
        reference = normalize_quaternion(reference_quaternion)
        relative_scalar = (
            reference[0] * normalized[:, 0]
            + np.sum(reference[1:] * normalized[:, 1:], axis=1)
        )
        reference_vector = reference[1:].copy()
        reference_vector *= -1.0
        relative_vector = (
            reference[0] * normalized[:, 1:]
            + normalized[:, 0, None] * reference_vector
            + np.cross(reference_vector, normalized[:, 1:])
        )
        flip = relative_scalar < 0.0
        relative_scalar = np.where(flip, -relative_scalar, relative_scalar)
        relative_vector = np.where(flip[:, None], -relative_vector, relative_vector)
        vector_norm = np.linalg.norm(relative_vector, axis=1)
        angle = 2.0 * np.arctan2(vector_norm, relative_scalar)
        scale = np.divide(
            angle,
            vector_norm,
            out=np.full_like(angle, 2.0),
            where=vector_norm >= 1e-12,
        )
        return relative_vector * scale[:, None]

    def _cost_batch(
        self,
        sequences: NDArray[np.float64],
        initial_state: NDArray[np.float64],
        reference_sequence: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate finite-difference candidates in a vectorized plant batch."""
        batch_size = sequences.shape[0]
        predicted = np.broadcast_to(initial_state, (batch_size, initial_state.size)).copy()
        previous_command = np.broadcast_to(
            self._previous_command, (batch_size, 3)
        ).copy()
        total = np.zeros(batch_size, dtype=float)
        weights = self.weights
        for index in range(self.horizon_steps):
            command = sequences[:, index, :]
            predicted = self._rk4_step_batch(predicted, command)
            physical = predicted[:, :_PHYSICAL_STATE_DIMENSION_3D]
            reference = reference_sequence[index]
            position_error = physical[:, :3] - reference[:3]
            velocity_error = physical[:, 3:6] - reference[3:6]
            attitude_error = self._rotation_error_batch(
                physical[:, 6:10],
                reference[6:10],
            )
            angular_velocity_error = physical[:, 10:13] - reference[10:13]
            actuator_error = (
                predicted[:, _PHYSICAL_STATE_DIMENSION_3D:]
                - self.actuator_equilibrium_state
            ) / self._actuator_scale
            command_error = (
                command - self.equilibrium_command
            ) / self._input_scale
            command_delta = (command - previous_command) / self._input_scale
            total += (
                np.sum(
                    np.asarray(weights.position)
                    * (position_error / self._position_scale) ** 2,
                    axis=1,
                )
                + np.sum(
                    np.asarray(weights.velocity)
                    * (velocity_error / self._velocity_scale) ** 2,
                    axis=1,
                )
                + np.sum(
                    np.asarray(weights.attitude)
                    * (attitude_error / self._attitude_scale) ** 2,
                    axis=1,
                )
                + np.sum(
                    np.asarray(weights.angular_velocity)
                    * (angular_velocity_error / self._angular_velocity_scale) ** 2,
                    axis=1,
                )
                + np.sum(
                    np.asarray(weights.actuator) * actuator_error[:, :3] ** 2,
                    axis=1,
                )
                + np.sum(
                    np.asarray(weights.actuator_rate)
                    * actuator_error[:, 3:5] ** 2,
                    axis=1,
                )
                + np.sum(np.asarray(weights.command) * command_error**2, axis=1)
                + np.sum(
                    np.asarray(weights.command_delta) * command_delta**2, axis=1
                )
            )
            previous_command = command

        physical = predicted[:, :_PHYSICAL_STATE_DIMENSION_3D]
        reference = reference_sequence[-1]
        position_error = physical[:, :3] - reference[:3]
        velocity_error = physical[:, 3:6] - reference[3:6]
        attitude_error = self._rotation_error_batch(
            physical[:, 6:10], reference[6:10]
        )
        angular_velocity_error = physical[:, 10:13] - reference[10:13]
        total += weights.terminal_multiplier * (
            np.sum(
                np.asarray(weights.position)
                * (position_error / self._position_scale) ** 2,
                axis=1,
            )
            + np.sum(
                np.asarray(weights.velocity)
                * (velocity_error / self._velocity_scale) ** 2,
                axis=1,
            )
            + np.sum(
                np.asarray(weights.attitude)
                * (attitude_error / self._attitude_scale) ** 2,
                axis=1,
            )
            + np.sum(
                np.asarray(weights.angular_velocity)
                * (angular_velocity_error / self._angular_velocity_scale) ** 2,
                axis=1,
            )
        )
        return total

    def _expand_control_knots(
        self, control_knots: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if control_knots.shape != (self.control_knots, 3):
            raise ValueError(
                f"control_knots must have shape ({self.control_knots}, 3)."
            )
        return control_knots[self._control_knot_by_step]

    def _set_control_grid(self, phase: int) -> None:
        self._control_knot_by_step = (
            phase + np.arange(self.horizon_steps)
        ) // self.control_hold_steps
        self.control_knots = int(self._control_knot_by_step[-1]) + 1

    def _tracking_error(
        self,
        physical_state: NDArray[np.float64],
        reference_state: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], ...]:
        return (
            physical_state[:3] - reference_state[:3],
            physical_state[3:6] - reference_state[3:6],
            quaternion_error_rotation_vector(
                physical_state[6:10], reference_state[6:10]
            ),
            physical_state[10:13] - reference_state[10:13],
        )

    def _cost(
        self,
        sequence: NDArray[np.float64],
        initial_state: NDArray[np.float64],
        reference_sequence: NDArray[np.float64],
    ) -> float:
        predicted = initial_state.copy()
        previous_command = self._previous_command.copy()
        weights = self.weights
        total = 0.0
        for index, command in enumerate(sequence):
            predicted = self._rk4_step(predicted, command)
            physical = predicted[:_PHYSICAL_STATE_DIMENSION_3D]
            reference = reference_sequence[index]
            position, velocity, attitude, angular_velocity = self._tracking_error(
                physical, reference
            )
            total += float(
                np.dot(
                    weights.position,
                    (position / self._position_scale) ** 2,
                )
                + np.dot(weights.velocity, (velocity / self._velocity_scale) ** 2)
                + np.dot(weights.attitude, (attitude / self._attitude_scale) ** 2)
                + np.dot(
                    weights.angular_velocity,
                    (angular_velocity / self._angular_velocity_scale) ** 2,
                )
            )
            actuator_error = (
                predicted[_PHYSICAL_STATE_DIMENSION_3D:]
                - self.actuator_equilibrium_state
            ) / self._actuator_scale
            command_error = (
                command - self.equilibrium_command
            ) / self._input_scale
            command_delta = (command - previous_command) / self._input_scale
            total += float(
                np.dot(weights.actuator, actuator_error[:3] ** 2)
                + np.dot(weights.actuator_rate, actuator_error[3:5] ** 2)
                + np.dot(weights.command, command_error**2)
                + np.dot(weights.command_delta, command_delta**2)
            )
            previous_command = command

        terminal = predicted[:_PHYSICAL_STATE_DIMENSION_3D]
        position, velocity, attitude, angular_velocity = self._tracking_error(
            terminal, reference_sequence[-1]
        )
        total += weights.terminal_multiplier * float(
            np.dot(weights.position, (position / self._position_scale) ** 2)
            + np.dot(weights.velocity, (velocity / self._velocity_scale) ** 2)
            + np.dot(weights.attitude, (attitude / self._attitude_scale) ** 2)
            + np.dot(
                weights.angular_velocity,
                (angular_velocity / self._angular_velocity_scale) ** 2,
            )
        )
        return total

    def _prepare_reference(
        self, reference_state: ArrayLike | ReferenceState3D
    ) -> NDArray[np.float64]:
        if isinstance(reference_state, ReferenceState3D):
            reference = reference_state.as_array()
        else:
            reference = np.asarray(reference_state, dtype=float)
        if reference.shape == (_PHYSICAL_STATE_DIMENSION_3D,):
            references = np.tile(reference, (self.horizon_steps, 1))
        elif reference.shape == (self.horizon_steps, _PHYSICAL_STATE_DIMENSION_3D):
            references = reference.copy()
        else:
            raise ValueError(
                "reference_state must contain thirteen values or one 13-state "
                "reference per prediction step."
            )
        if not np.all(np.isfinite(references)):
            raise ValueError("reference_state values must be finite.")
        references[:, 6:10] = np.vstack(
            [normalize_quaternion(value) for value in references[:, 6:10]]
        )
        return references

    def command(
        self,
        physical_state: ArrayLike,
        actuator_state: ArrayLike,
        reference_state: ArrayLike | ReferenceState3D | None = None,
    ) -> NDArray[np.float64]:
        """Optimize a horizon and return its first bounded actuator target."""
        state = np.asarray(physical_state, dtype=float)
        actuator = normalize_actuator_state_3d(actuator_state)
        if state.shape != (_PHYSICAL_STATE_DIMENSION_3D,) or not np.all(
            np.isfinite(state)
        ):
            raise ValueError("physical_state must contain thirteen finite values.")
        state = state.copy()
        state[6:10] = normalize_quaternion(state[6:10])
        reference = (
            self.equilibrium_state
            if reference_state is None
            else reference_state
        )
        reference_sequence = self._prepare_reference(reference)
        augmented_state = np.concatenate((state, actuator))

        initial = self._warm_start.ravel().copy()
        bounds = list(
            zip(
                np.tile(self.lower_input, self.control_knots),
                np.tile(self.upper_input, self.control_knots),
            )
        )

        def objective(flat: NDArray[np.float64]) -> float:
            return self._cost(
                self._expand_control_knots(
                    flat.reshape(self.control_knots, 3)
                ),
                augmented_state,
                reference_sequence,
            )

        initial_objective = objective(initial)
        if not np.isfinite(initial_objective):
            raise FloatingPointError("NMPC initial-horizon objective is not finite.")
        if initial_objective <= 1e-12:
            optimized = self._warm_start.copy()
            optimization_success = True
            optimization_message = "warm start is already optimal within tolerance"
            optimization_iterations = 0
            optimization_evaluations = 1
            optimization_objective = initial_objective
        else:
            coordinate_count = initial.size
            candidate_inputs = np.repeat(
                initial[np.newaxis, :], coordinate_count + 1, axis=0
            )
            flat_lower = np.tile(self.lower_input, self.control_knots)
            flat_upper = np.tile(self.upper_input, self.control_knots)

            def objective_with_gradient(
                flat: NDArray[np.float64],
            ) -> tuple[float, NDArray[np.float64]]:
                candidate_inputs[:] = flat
                steps = 1e-6 * np.maximum(1.0, np.abs(flat))
                forward_steps = np.minimum(steps, flat_upper - flat)
                backward_steps = np.minimum(steps, flat - flat_lower)
                use_forward = forward_steps >= backward_steps
                directions = np.where(
                    use_forward, forward_steps, -backward_steps
                )
                coordinates = np.arange(coordinate_count)
                candidate_inputs[1 + coordinates, coordinates] += directions
                candidate_knots = candidate_inputs.reshape(
                    coordinate_count + 1, self.control_knots, 3
                )
                costs = self._cost_batch(
                    candidate_knots[:, self._control_knot_by_step, :],
                    augmented_state,
                    reference_sequence,
                )
                gradient = (costs[1:] - costs[0]) / directions
                return float(costs[0]), gradient

            result = minimize(
                objective_with_gradient,
                initial,
                method="L-BFGS-B",
                bounds=bounds,
                jac=True,
                options={
                    "maxiter": self.max_iterations,
                    "ftol": self._solver_ftol,
                    "maxls": self._solver_maxls,
                },
            )
            optimization_success = bool(result.success)
            optimization_message = str(result.message)
            optimization_iterations = int(result.nit)
            optimization_evaluations = int(result.nfev) * (coordinate_count + 1)
            optimization_objective = float(result.fun)
            if result.x.shape != initial.shape or not np.all(np.isfinite(result.x)):
                optimized = self._warm_start.copy()
                optimization_success = False
                optimization_message = (
                    f"{optimization_message}; invalid optimizer sequence, "
                    "retained the previous warm start"
                )
            else:
                optimized = result.x.reshape(self.control_knots, 3)
            if not np.isfinite(optimization_objective):
                optimized = self._warm_start.copy()
                optimization_success = False
                optimization_message = (
                    f"{optimization_message}; non-finite objective, "
                    "retained the previous warm start"
                )

        self.optimization_calls += 1
        self.last_optimization_success = optimization_success
        self.last_optimization_message = optimization_message
        self.last_optimization_iterations = optimization_iterations
        self.last_optimization_function_evaluations = optimization_evaluations
        self.last_optimization_objective = optimization_objective
        self.optimization_successes += int(optimization_success)

        optimized = np.clip(optimized, self.lower_input, self.upper_input)
        output = self.apply_integral_trim(
            optimized[0],
            state,
            reference,
            self.control_period_s,
        )
        expanded = self._expand_control_knots(optimized)
        shifted = np.concatenate((expanded[1:], expanded[-1:]), axis=0)
        next_phase = (self._control_phase + 1) % self.control_hold_steps
        next_mapping = (next_phase + np.arange(self.horizon_steps)) // (
            self.control_hold_steps
        )
        next_knot_count = int(next_mapping[-1]) + 1
        next_knot_starts = np.array(
            [
                np.flatnonzero(next_mapping == index)[0]
                for index in range(next_knot_count)
            ],
            dtype=int,
        )
        self._warm_start = shifted[next_knot_starts].copy()
        self._control_phase = next_phase
        self._set_control_grid(next_phase)
        self._previous_command = output.copy()
        return output
