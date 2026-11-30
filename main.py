"""Run a hybrid NMPC takeoff and LQR hover maneuver."""

import argparse
import ctypes
import os
import sys
from dataclasses import replace
from time import perf_counter, process_time

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from analysis import (
    format_operating_point_report,
    plot_control_inputs,
    plot_results,
    plot_trajectory,
)
from analysis_3d import plot_results_3d, plot_trajectory_3d
from csv_export import save_simulation_3d_csv, save_simulation_csv
from evaluation_3d import evaluate_simulation_3d
from hybrid_controller import HybridNMPCController
from hybrid_controller_3d import HybridNMPCController3D
from lqr import design_augmented_lqr
from lqr_3d import design_lqr_3d
from nmpc import NonlinearMPCController
from nmpc_3d import NonlinearMPCController3D
from parameters import (
    ActuatorParameters3D,
    SimulationConfig,
    SimulationConfig3D,
    VehicleParameters,
    VehicleParameters3D,
    simulation_profile,
    simulation_profile_3d,
)
from playback import animate_simulation
from references import ReferenceState, constant_reference
from simulation import LiveSimulation, SimulationResult, run_simulation
from simulation_3d import run_simulation_3d
from playback_3d import animate_simulation_3d

GRAPH_END_TIME_S = 10.0

DESIRED_X_M = 0.0
DESIRED_Z_M = 1.0
DESIRED_VX_M_S = 0.0
DESIRED_VZ_M_S = 0.0
DESIRED_BODY_ANGLE_DEG = 0.0
DESIRED_ANGULAR_VELOCITY_DEG_S = 0.0
GIMBAL_HARD_STOP_DEG = 15.0
MINIMUM_THRUST_N = 0.0
MAXIMUM_THRUST_N = 20.0
MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S = 150.0
MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2 = 720.0
GIMBAL_ACTUATOR_LAG_S = 0.05
THRUST_RESPONSE_LAG_S = 0.1
INITIAL_X_M = 0.0
INITIAL_Z_M = 0.0
INITIAL_VX_M_S = 0.0
INITIAL_VZ_M_S = 0.0
INITIAL_BODY_ANGLE_DEG = 0.0
INITIAL_ANGULAR_VELOCITY_DEG_S = 0.0

SIMULATION_3D_CONFIG = simulation_profile_3d("mild")


def _handoff_succeeded(controller: HybridNMPCController) -> bool:
    return bool(
        controller.active_controller == "LQR"
        and controller.handoff_time_s is not None
        and controller.handoff_command_before is not None
        and controller.handoff_command_after is not None
    )


def _format_handoff_diagnostic(
    diagnostic: dict[str, object], *, label: str
) -> str:
    conditions = diagnostic["conditions"]
    assert isinstance(conditions, dict)
    condition_text = ", ".join(
        f"{name}={'PASS' if passed else 'FAIL'}"
        for name, passed in conditions.items()
    )
    return (
        f"{label} at t={float(diagnostic['time_s']):.3f} s "
        f"(state source={diagnostic['state_source']}): "
        f"actual x/y=({float(diagnostic['actual_x_m']):.4f}, "
        f"{float(diagnostic['actual_y_m']):.4f}) m; "
        f"target x/y=({float(diagnostic['target_x_m']):.4f}, "
        f"{float(diagnostic['target_y_m']):.4f}) m; "
        f"error x/y=({float(diagnostic['x_error_m']):+.4f}, "
        f"{float(diagnostic['y_error_m']):+.4f}) m "
        f"(limit ±{float(diagnostic['position_tolerance_m']):.3f} m); "
        f"velocity=({float(diagnostic['velocity_x_m_s']):+.4f}, "
        f"{float(diagnostic['velocity_y_m_s']):+.4f}) m/s; "
        f"attitude={np.rad2deg(float(diagnostic['attitude_rad'])):+.3f} deg; "
        f"angular velocity={float(diagnostic['angular_velocity_rad_s']):+.4f} rad/s; "
        f"clearance={float(diagnostic['ground_clearance_m']):.4f} m; "
        f"conditions: {condition_text}; "
        f"qualified updates={diagnostic['qualified_updates']}/"
        f"{diagnostic['required_updates']}"
    )


def _create_graphs(
    result: SimulationResult, config: SimulationConfig
) -> tuple[Figure, Figure, Figure]:
    return (
        plot_results(result, config, show=False),
        plot_trajectory(result, config, show=False),
        plot_control_inputs(result, label="Hybrid NMPC + LQR controls", show=False),
    )


def _run_3d_demo() -> None:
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
    q = np.diag(
        [
            10.0, 10.0, 20.0,
            8.0, 8.0, 12.0,
            30.0, 30.0, 0.0,
            5.0, 5.0, 0.0,
            0.3, 1.0, 1.0,
        ]
    )
    r = np.diag([2.0, 0.5, 0.5])
    lqr = design_lqr_3d(
        vehicle,
        hover,
        equilibrium_command,
        equilibrium_command,
        q,
        r,
        actuators,
        gravity_m_s2,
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


def _process_memory_usage_mb() -> tuple[str, float]:
    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        )
        get_process_memory_info.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_process_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return "working set", counters.WorkingSetSize / (1024.0**2)

    import resource

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    return "peak RSS", peak_rss_bytes / (1024.0**2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the planar or 3D simulator.")
    parser.add_argument(
        "--3d",
        action="store_true",
        dest="run_3d",
        help="run the configurable 3D single-propeller simulation",
    )
    arguments = parser.parse_args()
    if arguments.run_3d:
        _run_3d_demo()
        return
    application_started_s = perf_counter()
    application_cpu_started_s = process_time()
    vehicle = VehicleParameters(
        mass_kg=1.0,
        moment_of_inertia_kg_m2=0.025,
        center_of_mass_body_m=(0.0, 0.0),
        propulsion_point_body_m=(0.0, -0.20),
    )
    reference = ReferenceState(
        x_m=DESIRED_X_M,
        z_m=DESIRED_Z_M,
        vx_m_s=DESIRED_VX_M_S,
        vz_m_s=DESIRED_VZ_M_S,
        theta_rad=np.deg2rad(DESIRED_BODY_ANGLE_DEG),
        omega_rad_s=np.deg2rad(DESIRED_ANGULAR_VELOCITY_DEG_S),
    )
    config = replace(
        simulation_profile("mild"),
        duration_s=9.99,
        output_step_s=0.01,
        initial_position_world_m=(INITIAL_X_M, INITIAL_Z_M),
        initial_velocity_world_m_s=(INITIAL_VX_M_S, INITIAL_VZ_M_S),
        thrust_magnitude_n=10.0,
        initial_angle_rad=np.deg2rad(INITIAL_BODY_ANGLE_DEG),
        initial_angular_velocity_rad_s=np.deg2rad(
            INITIAL_ANGULAR_VELOCITY_DEG_S
        ),
        minimum_thrust_n=MINIMUM_THRUST_N,
        maximum_thrust_n=MAXIMUM_THRUST_N,
        maximum_gimbal_angular_velocity_rad_s=np.deg2rad(
            MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S
        ),
        maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(
            MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2
        ),
        gimbal_actuator_lag_s=GIMBAL_ACTUATOR_LAG_S,
        thrust_response_lag_s=THRUST_RESPONSE_LAG_S,
        reference_trajectory=constant_reference(reference),
    )

    equilibrium_state = reference.as_array()
    equilibrium_input = np.array(
        [vehicle.mass_kg * config.gravity_m_s2, 0.0]
    )
    actuator_equilibrium_state = np.array(
        [equilibrium_input[0], equilibrium_input[1], 0.0]
    )
    nmpc_controller = NonlinearMPCController(
        vehicle,
        config,
        equilibrium_state,
        actuator_equilibrium_state,
        equilibrium_input,
        input_limits=(
            (MINIMUM_THRUST_N, MAXIMUM_THRUST_N),
            (
                -np.deg2rad(GIMBAL_HARD_STOP_DEG),
                np.deg2rad(GIMBAL_HARD_STOP_DEG),
            ),
        ),
        control_period_s=0.05,
        horizon_steps=16,
        max_iterations=6,
    )
    lqr_controller = design_augmented_lqr(
        vehicle,
        equilibrium_state,
        actuator_equilibrium_state,
        equilibrium_input,
        # Mild-profile disturbance trials reduced 7–10 s position RMS error
        # with 4x translational state weights and no thrust saturation.
        np.diag([20.0, 40.0, 20.0, 40.0, 100.0, 10.0, 2.0, 20.0, 1.0]),
        np.diag([2.0, 20.0]),
        actuator_config=config,
        input_limits=(
            (MINIMUM_THRUST_N, MAXIMUM_THRUST_N),
            (
                -np.deg2rad(GIMBAL_HARD_STOP_DEG),
                np.deg2rad(GIMBAL_HARD_STOP_DEG),
            ),
        ),
    )
    controller = HybridNMPCController(
        nmpc_controller,
        lqr_controller,
        lqr_control_period_s=config.output_step_s,
    )
    controller_config = replace(config, controller=controller)
    simulation_started_s = perf_counter()
    result = run_simulation(vehicle, controller_config)
    simulation_elapsed_s = perf_counter() - simulation_started_s
    csv_path = save_simulation_csv(
        result,
        {
            "SIMULATION_PROFILE": "mild",
            "DESIRED_X_M": DESIRED_X_M,
            "DESIRED_Z_M": DESIRED_Z_M,
            "DESIRED_VX_M_S": DESIRED_VX_M_S,
            "DESIRED_VZ_M_S": DESIRED_VZ_M_S,
            "DESIRED_BODY_ANGLE_DEG": DESIRED_BODY_ANGLE_DEG,
            "DESIRED_ANGULAR_VELOCITY_DEG_S": (
                DESIRED_ANGULAR_VELOCITY_DEG_S
            ),
            "GIMBAL_HARD_STOP_DEG": GIMBAL_HARD_STOP_DEG,
            "MINIMUM_THRUST_N": MINIMUM_THRUST_N,
            "MAXIMUM_THRUST_N": MAXIMUM_THRUST_N,
            "MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S": (
                MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S
            ),
            "MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2": (
                MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2
            ),
            "GIMBAL_ACTUATOR_LAG_S": GIMBAL_ACTUATOR_LAG_S,
            "THRUST_RESPONSE_LAG_S": THRUST_RESPONSE_LAG_S,
            "INITIAL_X_M": INITIAL_X_M,
            "INITIAL_Z_M": INITIAL_Z_M,
            "INITIAL_VX_M_S": INITIAL_VX_M_S,
            "INITIAL_VZ_M_S": INITIAL_VZ_M_S,
            "INITIAL_BODY_ANGLE_DEG": INITIAL_BODY_ANGLE_DEG,
            "INITIAL_ANGULAR_VELOCITY_DEG_S": (
                INITIAL_ANGULAR_VELOCITY_DEG_S
            ),
        },
    )

    print(f"Simulation data saved to: {csv_path}")
    print(
        f"Final COM position with hybrid controller (m): "
        f"{result.position_world_m[-1]}"
    )
    print(
        f"Simulation wall time: {simulation_elapsed_s:.3f} s"
    )
    print(
        "NMPC optimizer: "
        f"{nmpc_controller.optimization_successes}/"
        f"{nmpc_controller.optimization_calls} "
        "updates converged; "
        f"last status: {nmpc_controller.last_optimization_message}"
    )
    print(
        f"NMPC compute: {controller.nmpc_computation_time_s:.3f} s total, "
        f"{controller.nmpc_computation_time_s / max(len(controller.nmpc_update_times_s), 1):.4f} s/update"
    )
    print(
        f"LQR compute: {controller.lqr_computation_time_s:.6f} s total, "
        f"{controller.mean_lqr_update_time_s:.6f} s/update mean, "
        f"{controller.maximum_lqr_update_time_s:.6f} s/update max "
        f"({controller.lqr_update_count} updates)"
    )
    if (
        controller.handoff_time_s is None
        or controller.hover_region_entry_time_s is None
        or controller.handoff_command_before is None
        or controller.handoff_command_after is None
    ):
        print("Hover handoff: not reached; LQR did not take over.")
        if controller.handoff_diagnostics:
            print(
                _format_handoff_diagnostic(
                    controller.handoff_diagnostics[-1],
                    label="Latest rejected handoff check",
                )
            )
    else:
        if controller.handoff_diagnostic is not None:
            print(
                _format_handoff_diagnostic(
                    controller.handoff_diagnostic,
                    label="Handoff accepted",
                )
            )
        handoff_index = int(
            np.searchsorted(result.time_s, controller.handoff_time_s)
        )
        hover_history = result.state[handoff_index:]
        hover_altitude_error = np.abs(
            hover_history[:, 1] - equilibrium_state[1]
        )
        hover_velocity = np.linalg.norm(hover_history[:, 2:4], axis=1)
        print(
            f"Hover region reached: "
            f"t={controller.hover_region_entry_time_s:.3f} s; "
            f"LQR handoff: t={controller.handoff_time_s:.3f} s after "
            f"{controller.consecutive_updates_required} stable updates"
        )
        print(
            f"Bumpless command delta: "
            f"{np.max(np.abs(controller.handoff_command_after - controller.handoff_command_before)):.6f}"
        )
        print(
            "Post-handoff stability: "
            f"max |altitude error|={np.max(hover_altitude_error):.4f} m, "
            f"max speed={np.max(hover_velocity):.4f} m/s, "
            f"max |attitude|={np.rad2deg(np.max(np.abs(hover_history[:, 4]))):.3f} deg, "
            f"max |angular rate|={np.max(np.abs(hover_history[:, 5])):.4f} rad/s"
        )
    print(format_operating_point_report(lqr_controller.analysis))

    live_simulation: LiveSimulation | None = None
    graph_figures: list[Figure] = []
    if not _handoff_succeeded(controller):
        print(
            "Controller transition failed by t=4.000 s. Continuous LQR was "
            "not started; replay and graphs use only the available 0-4 s data."
        )
        graph_figures.extend(_create_graphs(result, controller_config))
        figure, animation = animate_simulation(
            result, vehicle, controller_config
        )
    else:
        print(
            f"Controller handoff succeeded at t={controller.handoff_time_s:.3f} s; "
            "replaying the initial maneuver before starting real-time LQR."
        )
        live_simulation = LiveSimulation(
            vehicle,
            controller_config,
            controller,
            result,
            graph_end_time_s=GRAPH_END_TIME_S,
        )

        def display_frozen_graphs(graph_result: SimulationResult) -> None:
            graph_figures.extend(
                _create_graphs(graph_result, controller_config)
            )
            plt.show(block=False)

        figure, animation = animate_simulation(
            result,
            vehicle,
            controller_config,
            live_simulation=live_simulation,
            on_graphs_ready=display_frozen_graphs,
        )
        live_simulation.stop()
        graph_result = live_simulation.graph_result
        if graph_result is not None and not graph_figures:
            graph_figures.extend(
                _create_graphs(graph_result, controller_config)
            )
            plt.show()
        if live_simulation.error_message is not None:
            print(
                "Live simulation stopped after an unrecoverable error: "
                f"{live_simulation.error_message}"
            )
        if graph_result is not None:
            print(
                f"Final graph data covers t=0 through "
                f"{graph_result.time_s[-1]:.2f} s "
                f"({graph_result.time_s.size} samples)."
            )
        print(
            f"Live LQR updates: {live_simulation.worker_update_count}; "
            f"measured rate={live_simulation.measured_update_frequency_hz:.2f} Hz "
            f"(target={1.0 / live_simulation.step_s:.2f} Hz); "
            f"worker CPU={live_simulation.worker_cpu_percent:.1f}% of one core."
        )
        print(
            f"Maximum LQR step duration="
            f"{live_simulation.maximum_step_duration_s * 1000.0:.2f} ms; "
            f"maximum deadline lateness="
            f"{live_simulation.maximum_lateness_s * 1000.0:.2f} ms; "
            f"overruns={live_simulation.deadline_overrun_count}."
        )
        print(
            f"Retained graph/replay sample buffers: "
            f"{live_simulation.buffered_sample_bytes / (1024.0**2):.3f} MiB."
        )
    _ = figure, animation
    if live_simulation is None:
        print(
            f"Graphs and replay used t=0 through {result.time_s[-1]:.2f} s."
        )
    application_elapsed_s = perf_counter() - application_started_s
    application_cpu_s = process_time() - application_cpu_started_s
    memory_label, memory_mb = _process_memory_usage_mb()
    print(
        f"Application average CPU utilization: "
        f"{100.0 * application_cpu_s / max(application_elapsed_s, 1e-12):.1f}% "
        f"of one core."
    )
    print(f"Application {memory_label}: {memory_mb:.1f} MiB.")
    print(
        f"Total execution time: {application_elapsed_s:.3f} s"
    )


if __name__ == "__main__":
    main()
