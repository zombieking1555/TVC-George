"""Matplotlib 3D replay for the single-propeller thrust-vectoring vehicle."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection
from numpy.typing import NDArray

from tvc_drone.physics.attitude import (
    interpolate_quaternion,
    normalize_quaternion,
    quaternion_to_euler,
    quaternion_to_rotation_matrix,
)
from tvc_drone.physics.physics_3d import (
    VehicleParameters3D,
    gimbal_rotation_matrix,
    thrust_force_body_3d,
)
from tvc_drone.sim.simulation_3d import SimulationResult3D

PLAYBACK_FPS = 30
THRUST_ARROW_SCALE_M_PER_N_3D = 0.04


@dataclass(frozen=True)
class VisualizationConfig3D:
    """Display and replay settings for 3D playback."""

    playback_fps: int = PLAYBACK_FPS
    thrust_arrow_scale_m_per_n: float = THRUST_ARROW_SCALE_M_PER_N_3D

    def __post_init__(self) -> None:
        if self.playback_fps <= 0:
            raise ValueError("playback_fps must be greater than zero.")
        if (
            not np.isfinite(self.thrust_arrow_scale_m_per_n)
            or self.thrust_arrow_scale_m_per_n <= 0.0
        ):
            raise ValueError("thrust_arrow_scale_m_per_n must be finite and positive.")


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


def _line3d(axis, *args, **kwargs) -> Line3D:
    return cast(Line3D, axis.plot(*args, **kwargs)[0])


def _interpolated_quaternion(
    result: SimulationResult3D, time_s: float
) -> NDArray[np.float64]:
    return interpolate_quaternion(result.time_s, result.state[:, 6:10], time_s)


def animate_simulation_3d(
    result: SimulationResult3D,
    vehicle: VehicleParameters3D,
    *,
    show: bool = True,
    playback_fps: int = PLAYBACK_FPS,
    propeller_radius_m: float | None = None,
) -> tuple[Figure, FuncAnimation]:
    """Replay the 3D body, gimbal, thrust vector, trajectory, and controller."""
    if result.time_s.ndim != 1 or result.time_s.size < 2:
        raise ValueError("result must contain at least two time samples.")
    if (
        not np.all(np.isfinite(result.time_s))
        or np.any(np.diff(result.time_s) <= 0.0)
        or not np.isclose(result.time_s[0], 0.0)
    ):
        raise ValueError("result.time_s must be finite, ordered, and start at zero.")
    count_samples = result.time_s.size
    if (
        result.state.shape != (count_samples, 13)
        or result.reference_state.shape != (count_samples, 13)
        or result.measured_actuator_state.shape != (count_samples, 5)
        or result.control_input.shape != (count_samples, 3)
        or result.controller_mode.shape != (count_samples,)
    ):
        raise ValueError("3D result state, reference, control, and mode histories must align.")
    if not all(
        np.all(np.isfinite(history))
        for history in (
            result.state,
            result.reference_state,
            result.measured_actuator_state,
            result.control_input,
        )
    ):
        raise ValueError("3D playback histories must contain only finite values.")
    if propeller_radius_m is None:
        propeller_radius_m = vehicle.propeller_radius_m
    if not np.isfinite(propeller_radius_m) or propeller_radius_m <= 0.0:
        raise ValueError("propeller_radius_m must be finite and positive.")
    times_s = frame_times(float(result.time_s[-1]), playback_fps)

    corners = np.array(
        [
            [x, y, z]
            for x in (-0.5, 0.5)
            for y in (-0.5, 0.5)
            for z in (-0.5, 0.5)
        ],
        dtype=float,
    ) * np.asarray(vehicle.body_dimensions_body_m, dtype=float)
    faces = (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    )
    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    axis.set_xlabel("World x (m)")
    axis.set_ylabel("World y (m)")
    axis.set_zlabel("World z (m)")
    axis.set_title("3D single-propeller vehicle replay")
    axis.grid(True, alpha=0.3)

    body = Poly3DCollection(
        [np.zeros((4, 3)) for _ in faces],
        facecolors="lightgray",
        edgecolors="black",
        alpha=0.8,
    )
    axis.add_collection3d(body)
    body_origin = _line3d(axis, [], [], [], color="dimgray", linewidth=1.5)
    propeller_ring = _line3d(axis, [], [], [], color="tab:purple", linewidth=2.0)
    thrust_vector = _line3d(
        axis,
        [],
        [],
        [],
        color="tab:red",
        linewidth=2.5,
        label="Opposite thrust",
    )
    thrust_head_left = _line3d(
        axis, [], [], [], color="tab:red", linewidth=2.0
    )
    thrust_head_right = _line3d(
        axis, [], [], [], color="tab:red", linewidth=2.0
    )
    center_of_mass = _line3d(
        axis,
        [],
        [],
        [],
        "o",
        color="gold",
        markeredgecolor="black",
        markersize=8,
        label="Center of mass",
    )
    trajectory = _line3d(
        axis, [], [], [], color="tab:blue", linewidth=1.5, label="Actual path"
    )
    reference_path = _line3d(
        axis,
        result.reference_state[:, 0],
        result.reference_state[:, 1],
        result.reference_state[:, 2],
        "k--",
        linewidth=1.0,
        label="Reference path",
    )
    readout = axis.text2D(
        0.02,
        0.98,
        "",
        transform=axis.transAxes,
        verticalalignment="top",
        family="monospace",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
    )
    axis.legend(loc="lower right")

    all_positions = np.vstack(
        (result.state[:, :3], result.reference_state[:, :3])
    )
    center = 0.5 * (
        np.min(all_positions, axis=0) + np.max(all_positions, axis=0)
    )
    half_span = max(
        0.5 * float(np.max(np.ptp(all_positions, axis=0)))
        + float(np.linalg.norm(vehicle.body_dimensions_body_m))
        + propeller_radius_m,
        0.5,
    )
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(min(center[2] - half_span, -0.05), center[2] + half_span)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    ground_x, ground_y = np.meshgrid(
        np.linspace(center[0] - half_span, center[0] + half_span, 2),
        np.linspace(center[1] - half_span, center[1] + half_span, 2),
    )
    axis.plot_surface(
        ground_x,
        ground_y,
        np.zeros_like(ground_x),
        color="saddlebrown",
        alpha=0.18,
        shade=False,
    )

    center_of_mass_body_m = np.asarray(vehicle.center_of_mass_body_m, dtype=float)
    propulsion_point_body_m = np.asarray(
        vehicle.propulsion_point_body_m, dtype=float
    )
    half_body_height_m = 0.5 * vehicle.body_dimensions_body_m[2]
    gimbal_ring_angle = np.linspace(0.0, 2.0 * np.pi, 48)

    def update(frame_index: int) -> tuple:
        time_s = float(times_s[frame_index])
        state = np.array(
            [
                np.interp(time_s, result.time_s, result.state[:, column])
                for column in range(13)
            ],
            dtype=float,
        )
        state[6:10] = _interpolated_quaternion(result, time_s)
        controls = np.array(
            [
                np.interp(time_s, result.time_s, result.control_input[:, column])
                for column in range(3)
            ],
            dtype=float,
        )
        gimbal_rates = np.array(
            [
                np.interp(
                    time_s,
                    result.time_s,
                    (
                        result.actual_gimbal_rate_rad_s[:, column - 3]
                        if result.actual_gimbal_rate_rad_s is not None
                        else result.measured_actuator_state[:, column]
                    ),
                )
                for column in range(3, 5)
            ],
            dtype=float,
        )
        rotation = quaternion_to_rotation_matrix(state[6:10])
        gimbal_rotation = gimbal_rotation_matrix(controls[1:3])
        body_vertices = np.array(
            [
                state[:3] + rotation @ (point - center_of_mass_body_m)
                for point in corners
            ]
        )
        body.set_verts(
            [body_vertices[list(face)] for face in faces]
        )

        body_origin_world = state[:3] + rotation @ (
            np.array([0.0, 0.0, -half_body_height_m])
            - center_of_mass_body_m
        )
        propulsion_world = state[:3] + rotation @ (
            propulsion_point_body_m - center_of_mass_body_m
        )
        body_origin.set_data_3d(
            [body_origin_world[0], propulsion_world[0]],
            [body_origin_world[1], propulsion_world[1]],
            [body_origin_world[2], propulsion_world[2]],
        )
        ring_body = propulsion_point_body_m + propeller_radius_m * (
            np.cos(gimbal_ring_angle)[:, None] * gimbal_rotation[:, 0]
            + np.sin(gimbal_ring_angle)[:, None] * gimbal_rotation[:, 1]
        )
        ring_world = state[:3] + (
            rotation @ (ring_body - center_of_mass_body_m).T
        ).T
        propeller_ring.set_data_3d(
            ring_world[:, 0], ring_world[:, 1], ring_world[:, 2]
        )
        center_of_mass.set_data_3d([state[0]], [state[1]], [state[2]])

        thrust_body = thrust_force_body_3d(controls[0], controls[1:3])
        opposite_thrust_world = -(rotation @ thrust_body)
        thrust_endpoint = (
            propulsion_world
            + THRUST_ARROW_SCALE_M_PER_N_3D * opposite_thrust_world
        )
        thrust_vector.set_data_3d(
            [propulsion_world[0], thrust_endpoint[0]],
            [propulsion_world[1], thrust_endpoint[1]],
            [propulsion_world[2], thrust_endpoint[2]],
        )
        arrow_length = float(np.linalg.norm(thrust_endpoint - propulsion_world))
        if arrow_length > 1e-12:
            arrow_direction = (thrust_endpoint - propulsion_world) / arrow_length
            reference_axis = np.array(
                [0.0, 0.0, 1.0]
                if abs(arrow_direction[2]) < 0.9
                else [0.0, 1.0, 0.0],
                dtype=float,
            )
            side = np.cross(arrow_direction, reference_axis)
            side /= np.linalg.norm(side)
            arrow_base = thrust_endpoint - 0.22 * arrow_length * arrow_direction
            arrow_width = 0.10 * arrow_length
            for head, sign in (
                (thrust_head_left, -1.0),
                (thrust_head_right, 1.0),
            ):
                endpoint = arrow_base + sign * arrow_width * side
                head.set_data_3d(
                    [thrust_endpoint[0], endpoint[0]],
                    [thrust_endpoint[1], endpoint[1]],
                    [thrust_endpoint[2], endpoint[2]],
                )
        else:
            thrust_head_left.set_data_3d([], [], [])
            thrust_head_right.set_data_3d([], [], [])
        included = result.time_s <= time_s
        past_positions = result.state[included, :3]
        path = np.vstack((past_positions, state[:3]))
        trajectory.set_data_3d(path[:, 0], path[:, 1], path[:, 2])

        euler = np.rad2deg(quaternion_to_euler(state[6:10]))
        mode_index = max(
            0, int(np.searchsorted(result.time_s, time_s, side="right") - 1)
        )
        mode = str(result.controller_mode[mode_index])
        readout.set_text(
            f"Controller: {mode}\n"
            f"Time: {time_s:7.2f} s\n"
            f"Position: [{state[0]: .3f}, {state[1]: .3f}, {state[2]: .3f}] m\n"
            f"Euler: [{euler[0]: .1f}, {euler[1]: .1f}, {euler[2]: .1f}] deg\n"
            f"Body rate: [{state[10]: .2f}, {state[11]: .2f}, "
            f"{state[12]: .2f}] rad/s\n"
            f"Thrust: {controls[0]:.2f} N\n"
            f"Gimbal: [{np.rad2deg(controls[1]): .2f}, "
            f"{np.rad2deg(controls[2]): .2f}] deg\n"
            f"Gimbal rate: [{np.rad2deg(gimbal_rates[0]): .2f}, "
            f"{np.rad2deg(gimbal_rates[1]): .2f}] deg/s"
        )
        return (
            body,
            body_origin,
            propeller_ring,
            thrust_vector,
            thrust_head_left,
            thrust_head_right,
            center_of_mass,
            trajectory,
            reference_path,
            readout,
        )

    animation = FuncAnimation(
        figure,
        update,
        frames=times_s.size,
        interval=1000.0 / playback_fps,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )
    if show:
        plt.show()
    return figure, animation
