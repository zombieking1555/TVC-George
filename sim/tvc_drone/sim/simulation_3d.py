"""Collision-aware integration for the 3D single-propeller vehicle model."""

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tvc_drone.physics.actuators import (
    ActuatorParameters3D,
    constrain_actuator_state_3d,
    evaluate_actuator_dynamics_3d,
    normalize_actuator_state_3d,
)
from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_from_euler,
    quaternion_to_euler,
)
from tvc_drone.physics.disturbances import (
    DisturbanceConfig,
    DisturbanceProfile,
    DisturbanceSample,
)
from tvc_drone.controllers.hybrid_controller_3d import (
    HybridHandoffConfig3D,
    HybridNMPCController3D,
)
from tvc_drone.controllers.lqr_3d import LQRController3D
from tvc_drone.controllers.nmpc_3d import NMPCConfig3D, NonlinearMPCController3D
from tvc_drone.physics.physics_3d import (
    STATE_DIMENSION_3D,
    VehicleParameters3D,
    evaluate_dynamics_3d,
    resolve_ground_contact_3d,
)
from tvc_drone.sim.references_3d import ReferenceState3D
from tvc_drone.sensors_estimation.estimator import (
    EstimatorConfig,
    ExtendedKalmanFilter,
)
from tvc_drone.sensors_estimation.sensors import SensorConfig3D, SensorSuite3D


@dataclass(frozen=True)
class SimulationConfig3D:
    """3D initial/reference states and sampled-simulation settings."""

    duration_s: float = 8.0
    control_period_s: float = 0.05
    integration_step_s: float = 0.005
    gravity_m_s2: float = 9.81
    nmpc_config: NMPCConfig3D = field(default_factory=NMPCConfig3D)
    hybrid_handoff_config: HybridHandoffConfig3D = field(
        default_factory=lambda: HybridHandoffConfig3D(lqr_control_period_s=0.01)
    )
    initial_state: ReferenceState3D = field(
        default_factory=lambda: ReferenceState3D(
            position_world_m=(0.04, -0.03, 0.0),
            velocity_world_m_s=(0.00, 0.00, 0.00),
            attitude_quaternion_wxyz=tuple(
                quaternion_from_euler(0.0, 0.00, 0.05)
            ),
            angular_velocity_body_rad_s=(0.01, -0.01, 0.005),
        )
    )
    reference_state: ReferenceState3D = field(
        default_factory=lambda: ReferenceState3D(
            position_world_m=(0.0, 0.0, 0.5)
        )
    )
    initial_actuator_state: tuple[float, float, float, float, float] = (
        9.81,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    sensor_config: SensorConfig3D = field(default_factory=SensorConfig3D)
    actuator_parameters: ActuatorParameters3D = field(
        default_factory=ActuatorParameters3D
    )
    disturbance_config: DisturbanceConfig = field(
        default_factory=DisturbanceConfig
    )
    estimator_config: EstimatorConfig = field(default_factory=EstimatorConfig)
    profile_name: str = "ideal"

    def __post_init__(self) -> None:
        for name, value in (
            ("duration_s", self.duration_s),
            ("control_period_s", self.control_period_s),
            ("integration_step_s", self.integration_step_s),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero.")
        if not np.isfinite(self.gravity_m_s2) or self.gravity_m_s2 < 0.0:
            raise ValueError("gravity_m_s2 must be finite and non-negative.")
        if not isinstance(self.initial_state, ReferenceState3D):
            raise ValueError("initial_state must be a ReferenceState3D.")
        if not isinstance(self.reference_state, ReferenceState3D):
            raise ValueError("reference_state must be a ReferenceState3D.")
        actuator_state = np.asarray(self.initial_actuator_state, dtype=float)
        if actuator_state.shape not in ((3,), (5,)) or not np.all(
            np.isfinite(actuator_state)
        ):
            raise ValueError(
                "initial_actuator_state must contain finite thrust, two gimbal "
                "angles, and optionally two gimbal rates."
            )
        if actuator_state.shape == (3,):
            actuator_state = np.concatenate((actuator_state, np.zeros(2)))
        object.__setattr__(
            self,
            "initial_actuator_state",
            tuple(float(value) for value in actuator_state),
        )
        if not isinstance(self.sensor_config, SensorConfig3D):
            raise ValueError("sensor_config must be a SensorConfig3D.")
        if not isinstance(self.actuator_parameters, ActuatorParameters3D):
            raise ValueError("actuator_parameters must be an ActuatorParameters3D.")
        if not isinstance(self.disturbance_config, DisturbanceConfig):
            raise ValueError("disturbance_config must be a DisturbanceConfig.")
        if not isinstance(self.estimator_config, EstimatorConfig):
            raise ValueError("estimator_config must be an EstimatorConfig.")
        if not isinstance(self.nmpc_config, NMPCConfig3D):
            raise ValueError("nmpc_config must be an NMPCConfig3D.")
        if not isinstance(self.hybrid_handoff_config, HybridHandoffConfig3D):
            raise ValueError(
                "hybrid_handoff_config must be a HybridHandoffConfig3D."
            )
        object.__setattr__(
            self,
            "nmpc_config",
            replace(self.nmpc_config, control_period_s=self.control_period_s),
        )
        if not isinstance(self.profile_name, str) or not self.profile_name:
            raise ValueError("profile_name must be a non-empty string.")


def simulation_profile_3d(name: str, **overrides: object) -> SimulationConfig3D:
    """Create ideal or mild 3D settings."""
    if name == "ideal":
        profile: dict[str, object] = {}
    elif name == "mild":
        profile = {
            "sensor_config": SensorConfig3D(
                position_noise_std_m=(0.01, 0.01, 0.01),
                position_update_frequency_hz=25.0,
                position_latency_s=0.025,
                velocity_noise_std_m_s=(0.02, 0.02, 0.02),
                velocity_update_frequency_hz=25.0,
                velocity_latency_s=0.025,
                attitude_noise_std_rad=(np.deg2rad(0.3),) * 3,
                attitude_update_frequency_hz=50.0,
                attitude_latency_s=0.01,
                gyro_noise_std_rad_s=(0.01, 0.01, 0.01),
                gyro_bias_rad_s=(0.005, 0.005, 0.005),
                gyro_bias_drift_std_rad_s_sqrt_s=(0.0005, 0.0005, 0.0005),
                gyro_update_frequency_hz=100.0,
                gyro_latency_s=0.005,
                thrust_encoder_noise_std_n=0.03,
                gimbal_encoder_noise_std_rad=(np.deg2rad(0.08),) * 2,
                gimbal_encoder_update_frequency_hz=100.0,
                gimbal_encoder_latency_s=0.005,
                gimbal_rate_encoder_noise_std_rad_s=(0.02, 0.02),
                gimbal_rate_encoder_update_frequency_hz=100.0,
                gimbal_rate_encoder_latency_s=0.005,
                random_seed=81,
            ),
            "actuator_parameters": ActuatorParameters3D(
                gimbal_deadband_rad=(np.deg2rad(0.05),) * 2,
                gimbal_position_resolution_rad=(np.deg2rad(0.1),) * 2,
            ),
            "estimator_config": EstimatorConfig(enabled=True),
            "disturbance_config": DisturbanceConfig(
                enabled=True,
                constant_force_world_n=(0.01, 0.01, -0.01),
                periodic_force_amplitude_world_n=(0.08, 0.08, 0.08),
                periodic_force_period_s=8.0,
                constant_torque_body_nm=(0.005, 0.005, 0.0),
                periodic_torque_amplitude_body_nm=(0.01, 0.01, 0.0),
                periodic_torque_period_s=6.0,
                stochastic_force_std_n=(0.02, 0.02, 0.02),
                stochastic_torque_std_body_nm=(0.003, 0.003, 0.0),
                stochastic_update_frequency_hz=20.0,
                random_seed=314,
            ),
        }
    else:
        raise ValueError("3D profile must be either 'ideal' or 'mild'.")
    profile["profile_name"] = name
    return SimulationConfig3D(**(profile | overrides))


@dataclass(frozen=True)
class FreeFlightResult3D:
    """Integrated 3D state history with derived visualization Euler angles."""

    time_s: NDArray[np.float64]
    state: NDArray[np.float64]

    @property
    def position_world_m(self) -> NDArray[np.float64]:
        return self.state[:, 0:3]

    @property
    def velocity_world_m_s(self) -> NDArray[np.float64]:
        return self.state[:, 3:6]

    @property
    def euler_angles_rad(self) -> NDArray[np.float64]:
        return np.vstack([quaternion_to_euler(value[6:10]) for value in self.state])


@dataclass(frozen=True)
class SimulationResult3D:
    """True, measured, reference, actuator, and controller histories for 3D."""

    time_s: NDArray[np.float64]
    state: NDArray[np.float64]
    reference_state: NDArray[np.float64]
    actuator_state: NDArray[np.float64]
    control_input: NDArray[np.float64]
    control_command: NDArray[np.float64]
    controller_mode: NDArray[np.str_]
    measured_state: NDArray[np.float64]
    measured_actuator_state: NDArray[np.float64]
    net_force_world_n: NDArray[np.float64]
    net_torque_body_nm: NDArray[np.float64]
    controller_updated: NDArray[np.bool_] | None = None
    delivered_command: NDArray[np.float64] | None = None
    actual_gimbal_rate_rad_s: NDArray[np.float64] | None = None
    estimated_state: NDArray[np.float64] | None = None
    estimated_actuator_state: NDArray[np.float64] | None = None
    disturbance_force_world_n: NDArray[np.float64] | None = None
    disturbance_torque_body_nm: NDArray[np.float64] | None = None

    @property
    def position_world_m(self) -> NDArray[np.float64]:
        return self.state[:, 0:3]

    @property
    def velocity_world_m_s(self) -> NDArray[np.float64]:
        return self.state[:, 3:6]

    @property
    def euler_angles_rad(self) -> NDArray[np.float64]:
        return np.vstack([quaternion_to_euler(value[6:10]) for value in self.state])


def integrate_free_flight_3d(
    vehicle: VehicleParameters3D,
    initial_state: ArrayLike,
    control: ArrayLike,
    duration_s: float,
    output_step_s: float,
    *,
    gravity_m_s2: float = 9.81,
    relative_tolerance: float = 1e-8,
    absolute_tolerance: float = 1e-10,
) -> FreeFlightResult3D:
    """Integrate constant [thrust, gimbal_1, gimbal_2] with ground contact."""
    state = np.asarray(initial_state, dtype=float).copy()
    command = np.asarray(control, dtype=float)
    if state.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain thirteen finite values.")
    if command.shape != (3,) or not np.all(np.isfinite(command)):
        raise ValueError("control must contain three finite values.")
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero.")
    if not np.isfinite(output_step_s) or output_step_s <= 0.0:
        raise ValueError("output_step_s must be finite and greater than zero.")
    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance <= 0.0
        or not np.isfinite(absolute_tolerance)
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("Integration tolerances must be finite and positive.")

    state[6:10] = normalize_quaternion(state[6:10])
    sample_count = int(np.floor(duration_s / output_step_s))
    sample_times = output_step_s * np.arange(sample_count + 1, dtype=float)
    if sample_times[-1] < duration_s:
        sample_times = np.append(sample_times, duration_s)
    else:
        sample_times[-1] = duration_s

    state = resolve_ground_contact_3d(state, vehicle, command[1:3])
    states = np.empty((sample_times.size, STATE_DIMENSION_3D), dtype=float)
    states[0] = state
    for index in range(sample_times.size - 1):
        remaining_s = float(sample_times[index + 1] - sample_times[index])
        proposed_step_s = min(output_step_s, remaining_s)
        while remaining_s > 1e-12:
            step_s = _collision_limited_step_s(
                state, vehicle, min(proposed_step_s, remaining_s)
            )
            full_step = _rk4_step_3d(
                state, command, vehicle, gravity_m_s2, step_s
            )
            half_step = _rk4_step_3d(
                state, command, vehicle, gravity_m_s2, 0.5 * step_s
            )
            half_step = _rk4_step_3d(
                half_step, command, vehicle, gravity_m_s2, 0.5 * step_s
            )
            error = float(np.linalg.norm((half_step - full_step) / 15.0, ord=np.inf))
            tolerance = absolute_tolerance + relative_tolerance * max(
                float(np.linalg.norm(state, ord=np.inf)),
                float(np.linalg.norm(half_step, ord=np.inf)),
            )
            if error <= tolerance or step_s <= np.finfo(float).eps * max(
                1.0, duration_s
            ):
                state = half_step
                state[6:10] = normalize_quaternion(state[6:10])
                state = resolve_ground_contact_3d(state, vehicle, command[1:3])
                remaining_s -= step_s
                if error <= 1e-30:
                    proposed_step_s = 2.0 * step_s
                else:
                    proposed_step_s = step_s * float(
                        np.clip(0.9 * (tolerance / error) ** 0.2, 0.2, 2.0)
                    )
            else:
                proposed_step_s = step_s * float(
                    np.clip(0.9 * (tolerance / error) ** 0.2, 0.1, 0.5)
                )
        states[index + 1] = state
    if not np.all(np.isfinite(states)):
        raise RuntimeError("3D integration returned non-finite states.")
    return FreeFlightResult3D(time_s=sample_times, state=states)


def _collision_limited_step_s(
    state: NDArray[np.float64],
    vehicle: VehicleParameters3D,
    maximum_step_s: float,
) -> float:
    """Substep quickly enough that rigid-body features cannot skip the ground."""
    dimensions = np.asarray(vehicle.body_dimensions_body_m, dtype=float)
    feature_size_m = min(float(np.min(dimensions)), vehicle.propeller_radius_m)
    center_of_mass = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    propulsion_offset = (
        np.asarray(vehicle.propulsion_point_body_m, dtype=float) - center_of_mass
    )
    lever_arm_m = (
        0.5 * float(np.linalg.norm(dimensions))
        + float(np.linalg.norm(propulsion_offset))
        + vehicle.propeller_radius_m
    )
    speed_bound_m_s = float(np.linalg.norm(state[3:6])) + (
        float(np.linalg.norm(state[10:13])) * lever_arm_m
    )
    if speed_bound_m_s <= 1e-12:
        return maximum_step_s
    return min(maximum_step_s, 0.25 * feature_size_m / speed_bound_m_s)


def _rk4_step_3d(
    state: NDArray[np.float64],
    command: NDArray[np.float64],
    vehicle: VehicleParameters3D,
    gravity_m_s2: float,
    step_s: float,
) -> NDArray[np.float64]:
    derivative = lambda value: evaluate_dynamics_3d(
        value, command, vehicle, gravity_m_s2
    ).state_derivative
    k1 = derivative(state)
    k2 = derivative(state + 0.5 * step_s * k1)
    k3 = derivative(state + 0.5 * step_s * k2)
    k4 = derivative(state + step_s * k3)
    return state + (step_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_simulation_3d(
    vehicle: VehicleParameters3D,
    actuator_parameters: ActuatorParameters3D,
    initial_state: ArrayLike,
    reference_state: ArrayLike | ReferenceState3D,
    controller: LQRController3D | NonlinearMPCController3D | HybridNMPCController3D,
    duration_s: float,
    control_period_s: float,
    *,
    initial_actuator_state: ArrayLike | None = None,
    gravity_m_s2: float = 9.81,
    sensor_config: SensorConfig3D = SensorConfig3D(),
    integration_step_s: float = 0.005,
    disturbance_config: DisturbanceConfig = DisturbanceConfig(),
    estimator_config: EstimatorConfig = EstimatorConfig(),
) -> SimulationResult3D:
    """Run sampled 3D feedback using sensor measurements and held commands.

    The plant and actuator positions/rates are advanced together with RK4.
    Commands are held between controller updates and integrated using smaller
    internal steps to resolve actuator response and rate constraints.
    Contact is resolved inelastically against the horizontal world z=0 plane.
    """
    state = np.asarray(initial_state, dtype=float).copy()
    if state.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain thirteen finite values.")
    state[6:10] = normalize_quaternion(state[6:10])
    reference = (
        reference_state.as_array()
        if isinstance(reference_state, ReferenceState3D)
        else np.asarray(reference_state, dtype=float)
    )
    if reference.shape != (STATE_DIMENSION_3D,) or not np.all(np.isfinite(reference)):
        raise ValueError("reference_state must contain thirteen finite values.")
    reference = reference.copy()
    reference[6:10] = normalize_quaternion(reference[6:10])
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero.")
    if not np.isfinite(control_period_s) or control_period_s <= 0.0:
        raise ValueError("control_period_s must be finite and greater than zero.")
    if not np.isfinite(integration_step_s) or integration_step_s <= 0.0:
        raise ValueError("integration_step_s must be finite and greater than zero.")
    if not np.isfinite(gravity_m_s2) or gravity_m_s2 < 0.0:
        raise ValueError("gravity_m_s2 must be finite and non-negative.")
    if isinstance(controller, (NonlinearMPCController3D, HybridNMPCController3D)):
        if not np.isclose(controller.control_period_s, control_period_s):
            raise ValueError(
                "control_period_s must match the controller's configured period."
            )
    if isinstance(controller, HybridNMPCController3D):
        controllers = (controller.nmpc, controller.lqr)
    else:
        controllers = (controller,)
    for selected_controller in controllers:
        if selected_controller.vehicle_parameters != vehicle:
            raise ValueError("Controller and simulation vehicle parameters must match.")
        if not np.isclose(selected_controller.gravity_m_s2, gravity_m_s2):
            raise ValueError("Controller and simulation gravity must match.")
        if selected_controller.actuator_parameters != actuator_parameters:
            raise ValueError("Controller and simulation actuator parameters must match.")

    simulation_period_s = control_period_s
    hybrid_lqr_steps = 1
    if isinstance(controller, HybridNMPCController3D):
        lqr_period_ratio = (
            controller.control_period_s / controller.lqr_control_period_s
        )
        rounded_lqr_period_ratio = int(round(lqr_period_ratio))
        if (
            rounded_lqr_period_ratio < 1
            or not np.isclose(lqr_period_ratio, rounded_lqr_period_ratio)
        ):
            raise ValueError(
                "The hybrid LQR period must be an integer subdivision of the "
                "NMPC control period."
            )
        hybrid_lqr_steps = rounded_lqr_period_ratio
        simulation_period_s = controller.lqr_control_period_s

    if initial_actuator_state is None:
        equilibrium_command = (
            controller.nmpc.equilibrium_command
            if isinstance(controller, HybridNMPCController3D)
            else controller.equilibrium_command
        )
        actuator = normalize_actuator_state_3d(equilibrium_command)
    else:
        actuator = normalize_actuator_state_3d(initial_actuator_state)
    actuator = constrain_actuator_state_3d(actuator, actuator_parameters)
    state = resolve_ground_contact_3d(state, vehicle, actuator[1:3])

    sample_count = int(np.floor(duration_s / simulation_period_s))
    sample_times = simulation_period_s * np.arange(sample_count + 1, dtype=float)
    if sample_times[-1] < duration_s:
        sample_times = np.append(sample_times, duration_s)
    else:
        sample_times[-1] = duration_s
    count = sample_times.size
    states = np.empty((count, STATE_DIMENSION_3D), dtype=float)
    actuator_history = np.empty((count, 3), dtype=float)
    actual_controls = np.empty((count, 3), dtype=float)
    commands = np.empty((count, 3), dtype=float)
    delivered_commands = np.empty((count, 3), dtype=float)
    actual_gimbal_rates = np.empty((count, 2), dtype=float)
    modes = np.empty(count, dtype="U4")
    measured_states = np.empty((count, STATE_DIMENSION_3D), dtype=float)
    measured_actuators = np.empty((count, 5), dtype=float)
    net_forces = np.empty((count, 3), dtype=float)
    net_torques = np.empty((count, 3), dtype=float)
    estimated_states = (
        np.empty((count, STATE_DIMENSION_3D), dtype=float)
        if estimator_config.enabled
        else None
    )
    estimated_actuators = (
        np.empty((count, 5), dtype=float)
        if estimator_config.enabled
        else None
    )
    disturbance_forces = (
        np.empty((count, 3), dtype=float)
        if disturbance_config.enabled
        else None
    )
    disturbance_torques = (
        np.empty((count, 3), dtype=float)
        if disturbance_config.enabled
        else None
    )
    references = np.broadcast_to(reference, (count, reference.size)).copy()
    sensor_suite = SensorSuite3D(sensor_config)
    disturbances = DisturbanceProfile(disturbance_config)
    estimator: ExtendedKalmanFilter | None = None
    applied_command = actuator[:3].copy()
    command = applied_command[:3].copy()
    mode = (
        controller.active_controller
        if isinstance(controller, HybridNMPCController3D)
        else "NMPC"
        if isinstance(controller, NonlinearMPCController3D)
        else "LQR"
    )
    controller_updated = np.zeros(count, dtype=bool)

    def derivative(
        eval_time_s: float,
        augmented_state: NDArray[np.float64],
        command: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        physical = augmented_state[:STATE_DIMENSION_3D]
        actuator_value = augmented_state[STATE_DIMENSION_3D:]
        actuator_eval = evaluate_actuator_dynamics_3d(
            actuator_value, command, actuator_parameters
        )
        disturbance = (
            disturbances.evaluate(eval_time_s)
            if disturbance_config.enabled
            else DisturbanceSample(np.zeros(3, dtype=float), np.zeros(3, dtype=float))
        )
        physical_eval = evaluate_dynamics_3d(
            physical,
            actuator_eval.actual_control,
            vehicle,
            gravity_m_s2,
            external_force_world_n=disturbance.force_world_n,
            external_torque_body_nm=disturbance.torque_body_nm,
        )
        return np.concatenate(
            (physical_eval.state_derivative, actuator_eval.state_derivative)
        )

    augmented = np.concatenate((state, actuator))
    for index, time_s in enumerate(sample_times):
        current_state = augmented[:STATE_DIMENSION_3D].copy()
        current_actuator = augmented[STATE_DIMENSION_3D:].copy()
        actuator_eval = evaluate_actuator_dynamics_3d(
            current_actuator, applied_command, actuator_parameters
        )
        disturbance = (
            disturbances.evaluate(float(time_s))
            if disturbance_config.enabled
            else DisturbanceSample(np.zeros(3, dtype=float), np.zeros(3, dtype=float))
        )
        plant_eval = evaluate_dynamics_3d(
            current_state,
            actuator_eval.actual_control,
            vehicle,
            gravity_m_s2,
            external_force_world_n=disturbance.force_world_n,
            external_torque_body_nm=disturbance.torque_body_nm,
        )
        sensor_actuator_state = np.concatenate(
            (actuator_eval.actual_control, current_actuator[3:5])
        )
        measurement = sensor_suite.measure(
            float(time_s),
            current_state,
            sensor_actuator_state,
            plant_eval.specific_force_body_m_s2,
        )
        measured_state = measurement.physical_state
        measured_actuator = measurement.actuator_state
        feedback_state = measured_state
        feedback_actuator = measured_actuator
        state_source = "sensor_measurement"
        if estimator_config.enabled:
            if estimator is None:
                estimator = ExtendedKalmanFilter(
                    vehicle,
                    actuator_parameters,
                    sensor_config,
                    estimator_config,
                    measurement,
                    gravity_m_s2=gravity_m_s2,
                    initial_time_s=float(time_s),
                )
                feedback_state = estimator.physical_state.copy()
                feedback_actuator = estimator.actuator_state.copy()
            else:
                feedback_state, feedback_actuator = estimator.update(
                    float(time_s), measurement, applied_command
                )
            assert estimated_states is not None
            assert estimated_actuators is not None
            estimated_states[index] = feedback_state
            estimated_actuators[index] = feedback_actuator
            state_source = "estimated_state"

        update_controller = (
            not isinstance(controller, HybridNMPCController3D)
            or controller.active_controller == "LQR"
            or index % hybrid_lqr_steps == 0
            or index + 1 == count
        )
        if update_controller:
            controller_updated[index] = True
            if isinstance(controller, HybridNMPCController3D):
                command, mode = controller.update(
                    float(time_s),
                    feedback_state,
                    feedback_actuator,
                    reference,
                    handoff_gimbal_rate_rad_s=feedback_actuator[3:5],
                    handoff_state_source=state_source,
                )
            elif isinstance(controller, NonlinearMPCController3D):
                command = controller.command(
                    feedback_state, feedback_actuator, reference
                )
                mode = "NMPC"
            else:
                command = controller.command(
                    feedback_state,
                    feedback_actuator,
                    reference_state=reference,
                )
                mode = "LQR"
            command = np.asarray(command, dtype=float)
            if command.shape != (3,) or not np.all(np.isfinite(command)):
                raise RuntimeError(
                    "3D controller returned an invalid three-channel command."
                )
        elif isinstance(controller, HybridNMPCController3D):
            mode = controller.active_controller

        states[index] = current_state
        actuator_history[index] = actuator_eval.actual_control
        actual_controls[index] = actuator_eval.actual_control
        commands[index] = command
        delivered_commands[index] = actuator_eval.delivered_command
        actual_gimbal_rates[index] = current_actuator[3:5]
        modes[index] = mode
        measured_states[index] = measured_state
        measured_actuators[index] = measured_actuator
        net_forces[index] = plant_eval.net_force_world_n
        net_torques[index] = plant_eval.net_torque_body_nm
        if disturbance_forces is not None and disturbance_torques is not None:
            disturbance_forces[index] = disturbance.force_world_n
            disturbance_torques[index] = disturbance.torque_body_nm

        if index + 1 == count:
            break
        interval_s = float(sample_times[index + 1] - time_s)
        elapsed_s = 0.0
        while elapsed_s < interval_s - 1e-12:
            step_s = _collision_limited_step_s(
                augmented[:STATE_DIMENSION_3D],
                vehicle,
                min(integration_step_s, interval_s - elapsed_s),
            )
            substep_time_s = float(time_s) + elapsed_s
            k1 = derivative(substep_time_s, augmented, command)
            stage = augmented + 0.5 * step_s * k1
            stage[STATE_DIMENSION_3D:] = constrain_actuator_state_3d(
                stage[STATE_DIMENSION_3D:], actuator_parameters
            )
            k2 = derivative(substep_time_s + 0.5 * step_s, stage, command)
            stage = augmented + 0.5 * step_s * k2
            stage[STATE_DIMENSION_3D:] = constrain_actuator_state_3d(
                stage[STATE_DIMENSION_3D:], actuator_parameters
            )
            k3 = derivative(substep_time_s + 0.5 * step_s, stage, command)
            stage = augmented + step_s * k3
            stage[STATE_DIMENSION_3D:] = constrain_actuator_state_3d(
                stage[STATE_DIMENSION_3D:], actuator_parameters
            )
            k4 = derivative(substep_time_s + step_s, stage, command)
            augmented = augmented + (step_s / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )
            augmented[6:10] = normalize_quaternion(augmented[6:10])
            augmented[STATE_DIMENSION_3D:] = constrain_actuator_state_3d(
                augmented[STATE_DIMENSION_3D:], actuator_parameters
            )
            augmented[:STATE_DIMENSION_3D] = resolve_ground_contact_3d(
                augmented[:STATE_DIMENSION_3D],
                vehicle,
                augmented[STATE_DIMENSION_3D + 1 : STATE_DIMENSION_3D + 3],
            )
            elapsed_s += step_s
        applied_command = command.copy()

    return SimulationResult3D(
        time_s=sample_times,
        state=states,
        reference_state=references,
        actuator_state=actuator_history,
        control_input=actual_controls,
        control_command=commands,
        controller_mode=modes,
        measured_state=measured_states,
        measured_actuator_state=measured_actuators,
        net_force_world_n=net_forces,
        net_torque_body_nm=net_torques,
        controller_updated=controller_updated,
        delivered_command=delivered_commands,
        actual_gimbal_rate_rad_s=actual_gimbal_rates,
        estimated_state=estimated_states,
        estimated_actuator_state=estimated_actuators,
        disturbance_force_world_n=disturbance_forces,
        disturbance_torque_body_nm=disturbance_torques,
    )
