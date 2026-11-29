"""Real-time 2D visualization of the integrated planar vehicle state."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from numpy.typing import NDArray

from analysis import _simulation_title
from parameters import SimulationConfig, VehicleParameters
from physics import rotation_matrix_body_to_world, thrust_force_body
from simulation import SimulationResult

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
) -> tuple[Figure, FuncAnimation]:
    """Animate the vehicle at 30 frames per second in an object-centric view."""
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

    def update(frame_index: int) -> tuple:
        time_s = float(times_s[frame_index])
        state = state_at(time_s)
        position_com_world_m = state[0:2]
        angle_rad = float(state[4])
        rotation = rotation_matrix_body_to_world(angle_rad)
        gimbal_angle_rad = gimbal_at(time_s)
        thrust_magnitude_n = thrust_at(time_s)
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
        axis.set_xlim(
            position_com_world_m[0] - half_width_m,
            position_com_world_m[0] + half_width_m,
        )
        axis.set_ylim(
            min(position_com_world_m[1] - half_height_m, -0.05),
            max(position_com_world_m[1] + half_height_m, 0.05),
        )
        readout.set_text(
            f"Controller: {controller_label}\n"
            f"Time: {time_s:7.2f} s\n"
            f"x: {state[0]: .3f} m   z: {state[1]: .3f} m\n"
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
        return body, center_of_mass, propulsion_point, thrust_arrow, readout

    animation = FuncAnimation(
        figure,
        update,
        frames=times_s.size,
        interval=1000.0 / PLAYBACK_FPS,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )
    if show:
        plt.show()
    return figure, animation
