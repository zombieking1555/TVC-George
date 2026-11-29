"""Real-time 2D visualization of the integrated planar vehicle state."""

from collections.abc import Callable
from itertools import count
from time import perf_counter

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from numpy.typing import NDArray

from analysis import _simulation_title
from parameters import SimulationConfig, VehicleParameters
from physics import rotation_matrix_body_to_world, thrust_force_body
from simulation import LiveSimulation, SimulationResult

PLAYBACK_FPS = 30
THRUST_ARROW_SCALE_M_PER_N = 0.05
VIEW_WIDTH_M = 4.0


def frame_times(time_end_s: float, fps: int = PLAYBACK_FPS) -> NDArray[np.float64]:
    """Return playback sample times from zero through the simulation endpoint."""
    if not np.isfinite(time_end_s) or time_end_s <= 0.0:
        raise ValueError("time_end_s must be finite and greater than zero.")
    if fps <= 0:
        raise ValueError("fps must be greater than zero.")
    step_s = 1.0 / fps
    times = np.arange(0.0, time_end_s, step_s, dtype=float)
    if times.size == 0 or not np.isclose(times[-1], time_end_s):
        times = np.append(times, time_end_s)
    else:
        times[-1] = time_end_s
    return times


def _point_in_world(
    point_body_m: NDArray[np.float64],
    position_com_world_m: NDArray[np.float64],
    angle_rad: float,
    vehicle: VehicleParameters,
) -> NDArray[np.float64]:
    """Transform a point from body-reference coordinates about the COM."""
    com_body_m = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    return (
        position_com_world_m
        + rotation_matrix_body_to_world(angle_rad) @ (point_body_m - com_body_m)
    )


def animate_simulation(
    result: SimulationResult,
    vehicle: VehicleParameters,
    config: SimulationConfig,
    show: bool = True,
    *,
    live_simulation: LiveSimulation | None = None,
    on_graphs_ready: Callable[[SimulationResult], None] | None = None,
) -> tuple[Figure, FuncAnimation]:
    """Animate a finite result or continue it with a real-time LQR worker."""
    times_s = frame_times(float(result.time_s[-1]))
    x_width_m, z_height_m = vehicle.body_dimensions_body_m
    if result.time_s.size < 2 or result.state.shape != (result.time_s.size, 6):
        raise ValueError("result must contain at least two samples of six state values.")
    if not np.all(np.isfinite(result.time_s)) or np.any(np.diff(result.time_s) <= 0):
        raise ValueError("result.time_s must be finite and strictly increasing.")
    if not np.all(np.isfinite(result.state)):
        raise ValueError("result.state must contain only finite values.")
    if result.control_input is not None and (
        result.control_input.shape != (result.time_s.size, 2)
        or not np.all(np.isfinite(result.control_input))
    ):
        raise ValueError("result.control_input must contain finite [thrust, gimbal] pairs.")
    if result.controller_mode is not None and (
        result.controller_mode.shape != (result.time_s.size,)
    ):
        raise ValueError("result.controller_mode must contain one mode per sample.")

    figure, axis = plt.subplots(figsize=(8, 7))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("World x (m)")
    axis.set_ylabel("World z (m)")
    axis.set_title(f"2D Playback — {_simulation_title(config)}")
    axis.grid(True, alpha=0.3)
    axis.axhline(
        0.0,
        color="saddlebrown",
        linewidth=2,
        label="Ground plane",
        zorder=0,
    )

    body = Polygon(
        np.zeros((4, 2)),
        closed=True,
        facecolor="lightgray",
        edgecolor="black",
        alpha=0.8,
    )
    axis.add_patch(body)
    center_of_mass, = axis.plot([], [], "ro", label="Center of mass")
    propulsion_point, = axis.plot([], [], "bo", label="Propulsion point")
    thrust_arrow = axis.quiver(
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="blue",
        width=0.008,
    )
    readout = axis.text(
        0.02,
        0.98,
        "",
        transform=axis.transAxes,
        verticalalignment="top",
        family="monospace",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
    )
    axis.legend(loc="lower right")

    half_x_m = x_width_m / 2.0
    half_z_m = z_height_m / 2.0
    rectangle_body_m = np.array(
        [
            [-half_x_m, -half_z_m],
            [half_x_m, -half_z_m],
            [half_x_m, half_z_m],
            [-half_x_m, half_z_m],
        ],
        dtype=float,
    )
    def state_at(time_s: float) -> NDArray[np.float64]:
        return np.array(
            [
                np.interp(time_s, result.time_s, result.state[:, column])
                for column in range(result.state.shape[1])
            ],
            dtype=float,
        )

    def gimbal_at(time_s: float) -> float:
        if result.control_input is not None:
            return float(np.interp(time_s, result.time_s, result.control_input[:, 1]))
        if result.gimbal_command_rad is not None:
            return float(np.interp(time_s, result.time_s, result.gimbal_command_rad))
        return config.gimbal_angle_rad

    def thrust_at(time_s: float) -> float:
        if result.thrust_magnitude_n is not None:
            return float(np.interp(time_s, result.time_s, result.thrust_magnitude_n))
        if result.control_input is not None:
            return float(np.interp(time_s, result.time_s, result.control_input[:, 0]))
        return config.thrust_magnitude_n

    def controller_at(time_s: float) -> str:
        if result.controller_mode is None:
            return controller_label
        index = int(np.searchsorted(result.time_s, time_s, side="right") - 1)
        mode = str(result.controller_mode[np.clip(index, 0, result.time_s.size - 1)])
        return "LQR hover" if mode == "LQR" else "NMPC takeoff"

    def target_altitude_at(time_s: float) -> float | None:
        if result.reference_state is not None:
            return float(np.interp(time_s, result.time_s, result.reference_state[:, 1]))
        if config.controller is not None:
            return float(config.controller.equilibrium_state[1])
        return None

    controller_label = (
        getattr(config.controller, "display_name", "LQR")
        if config.controller is not None
        else "Fixed input"
    )

    def frame_geometry(
        state: NDArray[np.float64],
        thrust_body_n: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        position_com_world_m = state[0:2]
        angle_rad = float(state[4])
        rotation = rotation_matrix_body_to_world(angle_rad)
        rectangle_world_m = np.array(
            [
                _point_in_world(point, position_com_world_m, angle_rad, vehicle)
                for point in rectangle_body_m
            ]
        )
        propulsion_world_m = _point_in_world(
            np.asarray(vehicle.propulsion_point_body_m, dtype=float),
            position_com_world_m,
            angle_rad,
            vehicle,
        )
        thrust_world_n = rotation @ thrust_body_n
        arrow_tip_world_m = (
            propulsion_world_m
            + thrust_world_n * THRUST_ARROW_SCALE_M_PER_N
        )
        return rectangle_world_m, propulsion_world_m, arrow_tip_world_m

    half_width_m = max(VIEW_WIDTH_M / 2.0, x_width_m, z_height_m)
    half_height_m = max(VIEW_WIDTH_M / 2.0, x_width_m, z_height_m)
    fixed_view = live_simulation is None
    if fixed_view:
        view_positions = result.state[:, :2]
        if result.reference_state is not None:
            view_positions = np.vstack(
                (view_positions, result.reference_state[:, :2])
            )
        view_center_m = np.mean(
            (np.min(view_positions, axis=0), np.max(view_positions, axis=0)),
            axis=0,
        )
        half_width_m = max(
            half_width_m,
            float(np.max(np.abs(view_positions[:, 0] - view_center_m[0])))
            + x_width_m,
        )
        half_height_m = max(
            half_height_m,
            float(np.max(np.abs(view_positions[:, 1] - view_center_m[1])))
            + z_height_m,
        )
        axis.set_xlim(
            view_center_m[0] - half_width_m,
            view_center_m[0] + half_width_m,
        )
        axis.set_ylim(
            min(view_center_m[1] - half_height_m, -0.05),
            max(view_center_m[1] + half_height_m, 0.05),
        )
    replay_started_s = perf_counter()
    live_started = False
    graphs_notified = False
    live_error_shown = False
    animation: FuncAnimation | None = None

    def update(frame_index: int) -> tuple:
        nonlocal live_started, graphs_notified, live_error_shown
        live_error_message: str | None = None
        if live_simulation is None:
            time_s = float(times_s[frame_index])
            state = state_at(time_s)
            gimbal_angle_rad = gimbal_at(time_s)
            thrust_magnitude_n = thrust_at(time_s)
            controller_name = controller_at(time_s)
            target_altitude_m = target_altitude_at(time_s)
        else:
            replay_elapsed_s = perf_counter() - replay_started_s
            if not live_started and replay_elapsed_s < float(times_s[-1]):
                time_s = max(0.0, replay_elapsed_s)
                state = state_at(time_s)
                gimbal_angle_rad = gimbal_at(time_s)
                thrust_magnitude_n = thrust_at(time_s)
                controller_name = controller_at(time_s)
                target_altitude_m = target_altitude_at(time_s)
            else:
                if not live_started:
                    live_simulation.start()
                    live_started = True
                sample = live_simulation.latest_sample
                time_s = sample.time_s
                state = sample.state
                gimbal_angle_rad = float(sample.control_input[1])
                thrust_magnitude_n = float(sample.control_input[0])
                controller_name = (
                    "LQR hover"
                    if sample.controller_mode == "LQR"
                    else "NMPC takeoff"
                )
                target_altitude_m = float(sample.reference_state[1])
                if (
                    not graphs_notified
                    and live_simulation.graph_collection_complete
                ):
                    graph_result = live_simulation.graph_result
                    if graph_result is not None and on_graphs_ready is not None:
                        on_graphs_ready(graph_result)
                    graphs_notified = True
                error_message = live_simulation.error_message
                if error_message is not None and not live_error_shown:
                    live_error_message = error_message
                    live_error_shown = True
                    if animation is not None:
                        animation.event_source.stop()

        position_com_world_m = state[0:2]
        angle_rad = float(state[4])
        rotation = rotation_matrix_body_to_world(angle_rad)
        target_altitude_text = (
            f"{target_altitude_m:.3f} m"
            if target_altitude_m is not None
            else "n/a"
        )
        thrust_body_n = thrust_force_body(
            thrust_magnitude_n, gimbal_angle_rad
        )
        rectangle_world_m, propulsion_world_m, _ = frame_geometry(state, thrust_body_n)
        thrust_world_n = rotation @ thrust_body_n
        body.set_xy(rectangle_world_m)
        center_of_mass.set_data([position_com_world_m[0]], [position_com_world_m[1]])
        propulsion_point.set_data([propulsion_world_m[0]], [propulsion_world_m[1]])
        thrust_arrow.set_offsets(propulsion_world_m.reshape(1, 2))
        thrust_arrow.set_UVC(
            [thrust_world_n[0] * THRUST_ARROW_SCALE_M_PER_N],
            [thrust_world_n[1] * THRUST_ARROW_SCALE_M_PER_N],
        )
        if not fixed_view:
            axis.set_xlim(
                position_com_world_m[0] - half_width_m,
                position_com_world_m[0] + half_width_m,
            )
            axis.set_ylim(
                min(position_com_world_m[1] - half_height_m, -0.05),
                max(position_com_world_m[1] + half_height_m, 0.05),
            )
        readout.set_text(
            f"Controller: {controller_name}\n"
            f"Time: {time_s:7.2f} s\n"
            f"x: {state[0]: .3f} m   z: {state[1]: .3f} m\n"
            f"Target altitude: {target_altitude_text}\n"
            f"vx: {state[2]: .3f} m/s  vz: {state[3]: .3f} m/s\n"
            f"Body angle: {np.rad2deg(angle_rad): .2f} deg"
            f" ({angle_rad: .3f} rad)\n"
            f"Angular velocity: {state[5]: .3f} rad/s\n"
            f"Thrust: {thrust_magnitude_n:.2f} N"
            f"  Gimbal: {np.rad2deg(gimbal_angle_rad):.2f} deg\n"
            f"World thrust: [{thrust_world_n[0]:.2f}, "
            f"{thrust_world_n[1]:.2f}] N\n"
            f"Arrow scale: {THRUST_ARROW_SCALE_M_PER_N:.2f} m/N"
        )
        if live_error_message is not None:
            readout.set_color("darkred")
            readout.set_text(
                f"{readout.get_text()}\nSimulation error: {live_error_message}"
            )
        return body, center_of_mass, propulsion_point, thrust_arrow, readout

    def close_live_simulation(_event: object) -> None:
        if live_simulation is not None:
            live_simulation.stop()

    if live_simulation is not None:
        figure.canvas.mpl_connect("close_event", close_live_simulation)
    animation = FuncAnimation(
        figure,
        update,
        frames=count() if live_simulation is not None else times_s.size,
        interval=1000.0 / PLAYBACK_FPS,
        repeat=False,
        blit=fixed_view,
        cache_frame_data=False,
    )
    if show:
        plt.show()
    return figure, animation
