"""Run the 3D single-propeller NMPC-to-LQR simulation, logging, plots, and replay."""

from time import perf_counter

import numpy as np
from matplotlib import pyplot as plt

from tvc_drone.logging_viz.analysis_3d import plot_results_3d, plot_trajectory_3d
from tvc_drone.logging_viz.csv_export import save_simulation_3d_csv
from tvc_drone.logging_viz.evaluation_3d import evaluate_simulation_3d
from tvc_drone.controllers.hybrid_controller_3d import HybridNMPCController3D
from tvc_drone.controllers.lqr_3d import LQRConfig3D, design_lqr_3d
from tvc_drone.controllers.nmpc_3d import NonlinearMPCController3D
from tvc_drone.physics.physics_3d import VehicleParameters3D
from tvc_drone.logging_viz.playback_3d import animate_simulation_3d
from tvc_drone.sim.simulation_3d import run_simulation_3d, simulation_profile_3d

SIMULATION_3D_CONFIG = simulation_profile_3d("mild")


def main() -> None:
    vehicle = VehicleParameters3D()
    simulation_config = SIMULATION_3D_CONFIG
    actuators = simulation_config.actuator_parameters
    print(f"3D simulation profile: {simulation_config.profile_name}")
    gravity_m_s2 = simulation_config.gravity_m_s2
    control_period_s = simulation_config.control_period_s
    duration_s = simulation_config.duration_s
    integration_step_s = simulation_config.integration_step_s
    reference = simulation_config.reference_state
    hover = np.zeros(13, dtype=float)
    hover[:3] = reference.position_world_m
    hover[6] = 1.0
    equilibrium_command = np.array(
        [vehicle.mass_kg * gravity_m_s2, 0.0, 0.0], dtype=float
    )
    nmpc = NonlinearMPCController3D(
        vehicle,
        actuators,
        hover,
        equilibrium_command,
        equilibrium_command,
        control_period_s=control_period_s,
        horizon_steps=simulation_config.nmpc_horizon_steps,
        control_hold_steps=simulation_config.nmpc_control_hold_steps,
        max_iterations=simulation_config.nmpc_max_iterations,
        gravity_m_s2=gravity_m_s2,
    )
    lqr_config = LQRConfig3D()
    lqr = design_lqr_3d(
        vehicle,
        hover,
        equilibrium_command,
        equilibrium_command,
        lqr_config.q_matrix,
        lqr_config.r_matrix,
        actuators,
        gravity_m_s2,
        equilibrium_tolerance=lqr_config.equilibrium_tolerance,
        rank_tolerance=lqr_config.rank_tolerance,
    )
    reference_quaternion = reference.as_array()[6:10]
    hybrid_compatible_reference = (
        np.linalg.norm(reference.velocity_world_m_s) <= 1e-8
        and np.linalg.norm(reference.angular_velocity_body_rad_s) <= 1e-8
        and np.linalg.norm(reference_quaternion[1:]) <= 1e-8
        and abs(abs(float(reference_quaternion[0])) - 1.0) <= 1e-8
    )
    controller = (
        HybridNMPCController3D(
            nmpc,
            lqr,
            lqr_control_period_s=simulation_config.lqr_control_period_s,
        )
        if hybrid_compatible_reference
        else nmpc
    )
    initial_state = simulation_config.initial_state.as_array()
    initial_actuator_state = np.asarray(
        simulation_config.initial_actuator_state, dtype=float
    )

    simulation_started_s = perf_counter()
    result = run_simulation_3d(
        vehicle,
        actuators,
        initial_state,
        reference,
        controller,
        duration_s=duration_s,
        control_period_s=control_period_s,
        initial_actuator_state=initial_actuator_state,
        gravity_m_s2=gravity_m_s2,
        integration_step_s=integration_step_s,
        sensor_config=simulation_config.sensor_config,
        disturbance_config=simulation_config.disturbance_config,
        estimator_config=simulation_config.estimator_config,
    )
    simulation_elapsed_s = perf_counter() - simulation_started_s
    csv_path = save_simulation_3d_csv(
        result,
        {
            "SIMULATION_MODE": (
                "3D single-propeller NMPC-to-LQR"
                if hybrid_compatible_reference
                else "3D single-propeller NMPC"
            ),
            "GRAVITY_M_S2": gravity_m_s2,
            "CONTROL_PERIOD_S": control_period_s,
            "DURATION_S": duration_s,
            "INITIAL_POSITION_WORLD_M": tuple(initial_state[:3]),
            "INITIAL_VELOCITY_WORLD_M_S": tuple(initial_state[3:6]),
            "INITIAL_ATTITUDE_QUATERNION_WXYZ": tuple(initial_state[6:10]),
            "INITIAL_ANGULAR_VELOCITY_BODY_RAD_S": tuple(initial_state[10:13]),
            "INITIAL_ACTUATOR_STATE": tuple(initial_actuator_state),
            "REFERENCE_STATE_13": tuple(reference.as_array()),
            "SIMULATION_3D_CONFIG": simulation_config,
            "SIMULATION_PROFILE": simulation_config.profile_name,
            "SENSOR_CONFIG_3D": simulation_config.sensor_config,
            "INTEGRATION_STEP_S": integration_step_s,
            "VEHICLE_PARAMETERS": vehicle,
            "ACTUATOR_PARAMETERS": actuators,
        },
    )
    metrics = evaluate_simulation_3d(result)
    print(f"3D simulation data saved to: {csv_path}")
    print(
        "3D tracking: "
        f"position RMSE={metrics.position_rmse_m:.4f} m "
        f"(xyz={metrics.position_rmse_world_m}); "
        f"velocity RMSE={metrics.velocity_rmse_m_s:.4f} m/s; "
        f"attitude RMSE={np.rad2deg(metrics.attitude_rmse_rad):.3f} deg"
    )
    print(
        f"3D NMPC optimizer: {nmpc.optimization_successes}/"
        f"{nmpc.optimization_calls} updates converged; "
        f"last status: {nmpc.last_optimization_message}"
    )
    print(
        f"3D controller updates: NMPC={metrics.nmpc_updates}, "
        f"LQR={metrics.lqr_updates}; "
        f"handoff={metrics.handoff_time_s if metrics.handoff_time_s is not None else 'not reached'}"
    )
    print(f"3D simulation wall time: {simulation_elapsed_s:.3f} s")
    response_figure = plot_results_3d(result, show=False)
    trajectory_figure = plot_trajectory_3d(result, show=False)
    replay_figure, animation = animate_simulation_3d(
        result, vehicle, show=False
    )
    _ = response_figure, trajectory_figure, replay_figure, animation
    plt.show()


if __name__ == "__main__":
    main()
