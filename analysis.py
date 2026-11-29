"""Plotting helpers for simulation outputs."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from control_analysis import OperatingPointAnalysis
from parameters import SimulationConfig
from simulation import SimulationResult


def _controller_periods(
    result: SimulationResult,
) -> list[tuple[int, int, str]]:
    modes = result.controller_mode
    if modes is None:
        return []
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
    axes: NDArray[np.object_], result: SimulationResult
) -> None:
    colors = {"NMPC": "tab:blue", "LQR": "tab:orange"}
    periods = _controller_periods(result)
    seen_by_axis: list[set[str]] = [set() for _ in axes.flat]
    for start, stop, mode in periods:
        color = colors.get(mode, "gray")
        for axis_index, axis in enumerate(axes.flat):
            label = mode if mode not in seen_by_axis[axis_index] else "_nolegend_"
            axis.axvspan(
                result.time_s[start],
                result.time_s[stop],
                color=color,
                alpha=0.12,
                label=label,
                zorder=0,
            )
            seen_by_axis[axis_index].add(mode)


def plot_results(
    result: SimulationResult,
    config: SimulationConfig,
    show: bool = True,
) -> Figure:
    """Plot world position, world velocity, attitude, and angular velocity."""
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    figure.suptitle(_simulation_title(config))

    axes[0, 0].plot(result.time_s, result.position_world_m[:, 0], label="x actual")
    axes[0, 0].plot(result.time_s, result.position_world_m[:, 1], label="z actual")
    if result.reference_state is not None:
        axes[0, 0].plot(
            result.time_s, result.reference_state[:, 0], "--", label="x reference"
        )
        axes[0, 0].plot(
            result.time_s, result.reference_state[:, 1], "--", label="z reference"
        )
    axes[0, 0].set_ylabel("Position (m)")

    axes[0, 1].plot(
        result.time_s, result.velocity_world_m_s[:, 0], label="vx actual"
    )
    axes[0, 1].plot(
        result.time_s, result.velocity_world_m_s[:, 1], label="vz actual"
    )
    if result.reference_state is not None:
        axes[0, 1].plot(
            result.time_s, result.reference_state[:, 2], "--", label="vx reference"
        )
        axes[0, 1].plot(
            result.time_s, result.reference_state[:, 3], "--", label="vz reference"
        )
    axes[0, 1].set_ylabel("Velocity (m/s)")

    axes[1, 0].plot(result.time_s, np.rad2deg(result.angle_rad), label="actual")
    if result.reference_state is not None:
        axes[1, 0].plot(
            result.time_s,
            np.rad2deg(result.reference_state[:, 4]),
            "--",
            label="reference",
        )
    axes[1, 0].set_ylabel("Body angle (deg)")
    axes[1, 0].set_xlabel("Time (s)")

    axes[1, 1].plot(result.time_s, result.angular_velocity_rad_s, label="actual")
    if result.reference_state is not None:
        axes[1, 1].plot(
            result.time_s, result.reference_state[:, 5], "--", label="reference"
        )
    axes[1, 1].set_ylabel("Angular velocity (rad/s)")
    axes[1, 1].set_xlabel("Time (s)")

    _shade_controller_modes(axes.flatten(), result)
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend()
    if result.controller_mode is not None:
        phase_legend = [
            Patch(facecolor="tab:blue", alpha=0.12, label="NMPC period"),
            Patch(facecolor="tab:orange", alpha=0.12, label="LQR period"),
        ]
        handles, labels = axes[0, 0].get_legend_handles_labels()
        axes[0, 0].legend(handles + phase_legend, labels + ["NMPC period", "LQR period"])
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def plot_control_inputs(
    result: SimulationResult, label: str = "Control inputs", show: bool = True
) -> Figure:
    """Plot actual actuator outputs and their controller commands."""
    if result.control_input is None:
        raise ValueError("Simulation result does not contain control input history.")
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    figure.suptitle(label)
    axes[0].plot(result.time_s, result.control_input[:, 0], label="Thrust")
    axes[0].set_ylabel("Thrust (N)")
    axes[1].plot(
        result.time_s,
        np.rad2deg(result.control_input[:, 1]),
        label="Actual gimbal",
    )
    if result.gimbal_command_rad is not None:
        axes[1].plot(
            result.time_s,
            np.rad2deg(result.gimbal_command_rad),
            "--",
            label="Commanded gimbal",
        )
    axes[1].set_ylabel("Gimbal (deg)")
    axes[1].set_xlabel("Time (s)")
    _shade_controller_modes(axes.flatten(), result)
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def plot_controller_comparison(
    results: dict[str, SimulationResult], show: bool = True
) -> Figure:
    """Overlay two or more controller results for all states and both inputs."""
    if not results:
        raise ValueError("At least one named simulation result is required.")
    figure, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
    names = ("x (m)", "z (m)", "vx (m/s)", "vz (m/s)", "theta (deg)",
             "omega (rad/s)", "thrust (N)", "gimbal (deg)")
    for index, name in enumerate(names):
        axes.flat[index].set_title(name)
    for label, result in results.items():
        for state_index in range(6):
            values = (
                np.rad2deg(result.state[:, state_index])
                if state_index == 4
                else result.state[:, state_index]
            )
            axes.flat[state_index].plot(result.time_s, values, label=label)
            if result.reference_state is not None:
                reference = result.reference_state[:, state_index]
                if state_index == 4:
                    reference = np.rad2deg(reference)
                axes.flat[state_index].plot(
                    result.time_s, reference, "--", alpha=0.45
                )
        if result.control_input is None:
            continue
        axes.flat[6].plot(result.time_s, result.control_input[:, 0], label=label)
        axes.flat[7].plot(
            result.time_s, np.rad2deg(result.control_input[:, 1]), label=label
        )
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend()
        axis.set_xlabel("Time (s)")
    figure.suptitle("Controller comparison (solid: actual, dashed: reference)")
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def format_operating_point_report(analysis: OperatingPointAnalysis) -> str:
    """Format equilibrium residual and local controllability diagnostics."""
    linearization = analysis.linearization
    controllability = analysis.controllability
    status = "equilibrium" if linearization.is_equilibrium else "not an equilibrium"
    warning = (
        f"\nConditioning: {controllability.conditioning_warning}"
        if controllability.conditioning_warning
        else ""
    )
    return (
        f"Operating point: {status}; "
        f"||f(x,u)||inf={linearization.equilibrium_residual_norm:.6g}\n"
        f"A ({linearization.A.shape[0]}x{linearization.A.shape[1]}):\n"
        f"{np.array2string(linearization.A, precision=4)}\n"
        f"B ({linearization.B.shape[0]}x{linearization.B.shape[1]}):\n"
        f"{np.array2string(linearization.B, precision=4)}\n"
        f"Controllability matrix C ({controllability.state_dimension}x"
        f"{controllability.matrix.shape[1]}):\n"
        f"{np.array2string(controllability.matrix, precision=4)}\n"
        f"Controllability rank: {controllability.rank}/"
        f"{controllability.state_dimension}; "
        f"fully controllable: "
        f"{'yes' if controllability.fully_controllable else 'no'}; "
        f"condition number={controllability.condition_number:.6g}{warning}"
    )


def plot_trajectory(
    result: SimulationResult,
    config: SimulationConfig,
    show: bool = True,
) -> Figure:
    """Plot the world-space trajectory for the configured gimbal angle."""
    figure, axis = plt.subplots(figsize=(7, 6))
    periods = _controller_periods(result)
    if periods:
        colors = {"NMPC": "tab:blue", "LQR": "tab:orange"}
        seen: set[str] = set()
        for start, stop, mode in periods:
            axis.plot(
                result.position_world_m[start : stop + 1, 0],
                result.position_world_m[start : stop + 1, 1],
                color=colors.get(mode, "gray"),
                label=mode if mode not in seen else "_nolegend_",
            )
            seen.add(mode)
    else:
        axis.plot(
            result.position_world_m[:, 0],
            result.position_world_m[:, 1],
            label=_simulation_title(config),
        )
    axis.set_xlabel("World x (m)")
    axis.set_ylabel("World z (m)")
    axis.set_title(f"Trajectory — {_simulation_title(config)}")
    axis.grid(True, alpha=0.3)
    axis.axis("equal")
    axis.legend()
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def _simulation_title(config: SimulationConfig) -> str:
    if config.controller is not None:
        controller_name = getattr(config.controller, "display_name", "LQR")
        if config.reference_trajectory is not None:
            return f"{controller_name} response — reference trajectory"
        angle_degrees = float(
            np.rad2deg(config.controller.equilibrium_state[4])
        )
        return f"{controller_name} response — {angle_degrees:g}° operating attitude"
    angle_degrees = float(np.rad2deg(config.gimbal_angle_rad))
    if np.isclose(angle_degrees, 0.0):
        return "Zero-gimbal response"
    return f"{angle_degrees:g}° gimbal response"
