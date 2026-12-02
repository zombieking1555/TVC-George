"""Plots for 3D tracking, attitude, actuator, and controller histories."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

from tvc_drone.physics.attitude import quaternion_to_euler
from tvc_drone.sim.simulation_3d import SimulationResult3D


_MODE_COLORS = {"NMPC": "tab:blue", "LQR": "tab:orange"}
_AXIS_COLORS = ("tab:blue", "tab:orange", "tab:green")


def _controller_periods(
    result: SimulationResult3D,
) -> list[tuple[int, int, str]]:
    modes = result.controller_mode
    if modes.shape != (result.time_s.size,):
        raise ValueError("result.controller_mode must contain one mode per sample.")
    boundaries = np.flatnonzero(modes[1:] != modes[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries - 1, [modes.size - 1]))
    return [
        (int(start), int(stop), str(modes[start]))
        for start, stop in zip(starts, stops)
    ]


def _shade_controller_modes(
    axes: NDArray[np.object_], result: SimulationResult3D
) -> None:
    seen_by_axis: list[set[str]] = [set() for _ in axes.flat]
    for start, stop, mode in _controller_periods(result):
        for index, axis in enumerate(axes.flat):
            label = mode if mode not in seen_by_axis[index] else "_nolegend_"
            axis.axvspan(
                result.time_s[start],
                result.time_s[stop],
                color=_MODE_COLORS.get(mode, "gray"),
                alpha=0.1,
                label=label,
                zorder=0,
            )
            seen_by_axis[index].add(mode)


def plot_results_3d(
    result: SimulationResult3D,
    *,
    label: str = "3D single-propeller simulation",
    show: bool = True,
) -> Figure:
    """Plot all three position/velocity/attitude/rate/control channels."""
    figure, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    figure.suptitle(label)
    time_s = result.time_s
    reference = result.reference_state
    euler = result.euler_angles_rad
    reference_euler = np.vstack(
        [quaternion_to_euler(state[6:10]) for state in reference]
    )
    channel_groups = (
        (axes[0, 0], result.state[:, :3], reference[:, :3],
         ("x", "y", "z"), "Position (m)"),
        (axes[0, 1], result.state[:, 3:6], reference[:, 3:6],
         ("vx", "vy", "vz"), "Velocity (m/s)"),
        (axes[1, 0], np.rad2deg(euler), np.rad2deg(reference_euler),
         ("roll", "pitch", "yaw"), "Attitude (deg)"),
        (axes[1, 1], result.state[:, 10:13], reference[:, 10:13],
         ("p", "q", "r"), "Angular velocity (rad/s)"),
    )
    for axis, actual, desired, names, ylabel in channel_groups:
        for index, name in enumerate(names):
            color = _AXIS_COLORS[index]
            axis.plot(time_s, actual[:, index], color=color, label=f"{name} actual")
            axis.plot(
                time_s,
                desired[:, index],
                color=color,
                linestyle="--",
                alpha=0.7,
                label=f"{name} reference",
            )
        axis.set_ylabel(ylabel)

    axes[2, 0].plot(
        time_s, result.control_input[:, 0], color="black", label="actual"
    )
    axes[2, 0].plot(
        time_s, result.control_command[:, 0], "k--", label="command"
    )
    axes[2, 0].set_ylabel("Thrust (N)")
    for index, label_name in enumerate(("gimbal 1", "gimbal 2"), start=1):
        axes[2, 1].plot(
            time_s,
            np.rad2deg(result.control_input[:, index]),
            color=_AXIS_COLORS[index - 1],
            label=f"{label_name} actual",
        )
        axes[2, 1].plot(
            time_s,
            np.rad2deg(result.control_command[:, index]),
            color=_AXIS_COLORS[index - 1],
            linestyle="--",
            label=f"{label_name} command",
        )
    axes[2, 1].set_ylabel("Gimbal angle (deg)")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")

    _shade_controller_modes(axes, result)
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize="small", ncol=2)
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def plot_trajectory_3d(
    result: SimulationResult3D,
    *,
    label: str = "3D trajectory",
    show: bool = True,
) -> Figure:
    """Plot the actual and reference paths in world coordinates."""
    figure = plt.figure(figsize=(8, 7))
    axis = figure.add_subplot(111, projection="3d")
    for start, stop, mode in _controller_periods(result):
        axis.plot(
            result.state[start : stop + 1, 0],
            result.state[start : stop + 1, 1],
            result.state[start : stop + 1, 2],
            color=_MODE_COLORS.get(mode, "gray"),
            label=mode if not axis.get_legend_handles_labels()[1].count(mode) else None,
        )
    reference = result.reference_state[:, :3]
    axis.plot(
        reference[:, 0],
        reference[:, 1],
        reference[:, 2],
        "k--",
        label="Reference",
    )
    axis.scatter(
        np.array([reference[-1, 0]], dtype=float),
        np.array([reference[-1, 1]], dtype=float),
        np.array([reference[-1, 2]], dtype=float),
        marker="x",
        color="black",
        label="Target",
    )
    all_positions = np.vstack((result.state[:, :3], reference))
    minimum = np.min(all_positions, axis=0)
    maximum = np.max(all_positions, axis=0)
    center = 0.5 * (minimum + maximum)
    half_span = max(float(np.max(maximum - minimum)) * 0.55, 0.5)
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(center[2] - half_span, center[2] + half_span)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    axis.set_xlabel("World x (m)")
    axis.set_ylabel("World y (m)")
    axis.set_zlabel("World z (m)")
    axis.set_title(label)
    axis.legend()
    figure.tight_layout()
    if show:
        plt.show()
    return figure
