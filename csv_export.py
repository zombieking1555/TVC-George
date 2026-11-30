"""Export simulation state histories and run inputs as CSV."""

import csv
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np

from attitude import normalize_quaternion, quaternion_to_euler
from simulation import SimulationResult
from simulation_3d import SimulationResult3D

STATE_COLUMNS = (
    "x_m",
    "z_m",
    "vx_m_s",
    "vz_m_s",
    "theta_rad",
    "omega_rad_s",
)
ACTUATOR_STATE_COLUMNS = (
    "actuator_thrust_state_n",
    "actuator_gimbal_angle_state_rad",
    "actuator_gimbal_angular_velocity_rad_s",
)
SAMPLE_RATE_HZ = 30
CONTROL_COMMAND_COLUMNS = ("commanded_thrust_n", "commanded_gimbal_angle_rad")


def save_simulation_csv(
    result: SimulationResult,
    input_values: Mapping[str, object],
    output_directory: Path | None = None,
) -> Path:
    """Write physical states and available actuator states at 30 Hz."""
    if result.time_s.ndim != 1 or result.time_s.size == 0:
        raise ValueError("Simulation time history must be a non-empty vector.")
    if result.state.shape != (result.time_s.size, len(STATE_COLUMNS)):
        raise ValueError("Simulation state history must contain six values per sample.")
    if (
        not np.all(np.isfinite(result.time_s))
        or not np.all(np.isfinite(result.state))
        or np.any(np.diff(result.time_s) <= 0.0)
        or not np.isclose(result.time_s[0], 0.0)
    ):
        raise ValueError("Simulation time and state histories must be finite and ordered.")

    sample_count = int(np.floor(result.time_s[-1] * SAMPLE_RATE_HZ + 1e-12)) + 1
    sample_times = np.arange(sample_count, dtype=float) / SAMPLE_RATE_HZ
    sampled_states = np.column_stack(
        [
            np.interp(sample_times, result.time_s, result.state[:, index])
            for index in range(len(STATE_COLUMNS))
        ]
    )
    columns = STATE_COLUMNS
    sampled_actuator_states = None
    if result.actuator_state is not None:
        if result.actuator_state.shape != (result.time_s.size, 3):
            raise ValueError(
                "Simulation actuator state history must contain three values per sample."
            )
        if not np.all(np.isfinite(result.actuator_state)):
            raise ValueError("Simulation actuator state history must be finite.")
        sampled_actuator_states = np.column_stack(
            [
                np.interp(sample_times, result.time_s, result.actuator_state[:, index])
                for index in range(len(ACTUATOR_STATE_COLUMNS))
            ]
        )
        columns = (*STATE_COLUMNS, *ACTUATOR_STATE_COLUMNS)

    optional_histories = (
        (result.control_command, CONTROL_COMMAND_COLUMNS),
        (
            result.measured_state,
            tuple(f"measured_{name}" for name in STATE_COLUMNS),
        ),
        (
            result.measured_actuator_state,
            tuple(f"measured_{name}" for name in ACTUATOR_STATE_COLUMNS),
        ),
        (
            result.estimated_state,
            tuple(f"estimated_{name}" for name in STATE_COLUMNS),
        ),
        (
            result.estimated_actuator_state,
            tuple(f"estimated_{name}" for name in ACTUATOR_STATE_COLUMNS),
        ),
        (
            result.disturbance_force_world_n,
            ("disturbance_force_x_n", "disturbance_force_z_n"),
        ),
        (result.disturbance_torque_nm, ("disturbance_torque_nm",)),
    )
    optional_columns: list[str] = []
    optional_samples: list[np.ndarray] = []
    for history, names in optional_histories:
        if history is None:
            continue
        values = np.asarray(history, dtype=float)
        if values.shape == (result.time_s.size,) and len(names) == 1:
            values = values.reshape(-1, 1)
        if values.shape != (result.time_s.size, len(names)):
            raise ValueError(
                f"Optional history for {names[0]} has an invalid shape."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Optional history for {names[0]} must be finite.")
        optional_columns.extend(names)
        optional_samples.append(
            np.column_stack(
                [
                    np.interp(sample_times, result.time_s, values[:, index])
                    for index in range(values.shape[1])
                ]
            )
        )
    sampled_optional = (
        np.column_stack(optional_samples)
        if optional_samples
        else np.empty((sample_times.size, 0), dtype=float)
    )

    if output_directory is None:
        output_directory = Path(__file__).resolve().parent / "simulation_data"
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_directory / f"simulation_{timestamp}.csv"

    with output_path.open("x", newline="", encoding="utf-8") as csv_file:
        csv_file.write("# Simulation input values\n")
        for name, value in input_values.items():
            csv_file.write(f"# {name}={value!r}\n")
        writer = csv.writer(csv_file)
        writer.writerow(("time_s", *columns, *optional_columns))
        writer.writerows(
            (
                time_s,
                *state,
                *(
                    sampled_actuator_states[index]
                    if sampled_actuator_states is not None
                    else ()
                ),
                *sampled_optional[index],
            )
            for index, (time_s, state) in enumerate(zip(sample_times, sampled_states))
        )

    return output_path


def save_simulation_3d_csv(
    result: SimulationResult3D,
    input_values: Mapping[str, object],
    output_directory: Path | None = None,
) -> Path:
    """Write 3D truth, references, measurements, actuators, and commands at 30 Hz."""
    sample_count = _validate_3d_result(result)
    sample_times = (
        np.arange(int(np.floor(result.time_s[-1] * SAMPLE_RATE_HZ + 1e-12)) + 1)
        / SAMPLE_RATE_HZ
    )
    sample_times = sample_times[sample_times <= result.time_s[-1] + 1e-12]
    sampled_state = _interpolate_rows(result.time_s, result.state, sample_times)
    sampled_state[:, 6:10] = _interpolate_quaternions(
        result.time_s, result.state[:, 6:10], sample_times
    )
    sampled_reference = _interpolate_rows(
        result.time_s, result.reference_state, sample_times
    )
    sampled_reference[:, 6:10] = _interpolate_quaternions(
        result.time_s, result.reference_state[:, 6:10], sample_times
    )
    sampled_actuator = _interpolate_rows(
        result.time_s, result.actuator_state, sample_times
    )
    sampled_commands = _interpolate_rows(
        result.time_s, result.control_command, sample_times
    )
    delivered_commands = _interpolate_rows(
        result.time_s,
        result.delivered_command
        if result.delivered_command is not None
        else result.control_command,
        sample_times,
    )
    actual_gimbal_rates = _interpolate_rows(
        result.time_s,
        result.actual_gimbal_rate_rad_s
        if result.actual_gimbal_rate_rad_s is not None
        else result.measured_actuator_state[:, 3:5],
        sample_times,
    )
    sampled_measurements = _interpolate_rows(
        result.time_s, result.measured_state, sample_times
    )
    sampled_measurements[:, 6:10] = _interpolate_quaternions(
        result.time_s, result.measured_state[:, 6:10], sample_times
    )
    sampled_measured_actuators = _interpolate_rows(
        result.time_s, result.measured_actuator_state, sample_times
    )
    sampled_forces = _interpolate_rows(
        result.time_s, result.net_force_world_n, sample_times
    )
    sampled_torques = _interpolate_rows(
        result.time_s, result.net_torque_body_nm, sample_times
    )
    euler_angles = np.vstack(
        [quaternion_to_euler(quaternion) for quaternion in sampled_state[:, 6:10]]
    )
    optional_columns = (
        *(f"reference_{name}" for name in _STATE_COLUMNS_3D),
        *(f"measured_{name}" for name in _STATE_COLUMNS_3D),
        "measured_thrust_n",
        "measured_gimbal_1_rad",
        "measured_gimbal_2_rad",
        "measured_gimbal_rate_1_rad_s",
        "measured_gimbal_rate_2_rad_s",
        "net_force_x_n",
        "net_force_y_n",
        "net_force_z_n",
        "net_torque_x_nm",
        "net_torque_y_nm",
        "net_torque_z_nm",
        "controller_mode",
    )

    if output_directory is None:
        output_directory = Path(__file__).resolve().parent / "simulation_data"
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_directory / f"simulation_3d_{timestamp}.csv"
    columns = (
        "time_s",
        *_STATE_COLUMNS_3D,
        "roll_rad",
        "pitch_rad",
        "yaw_rad",
        "actual_thrust_n",
        "actual_gimbal_1_rad",
        "actual_gimbal_2_rad",
        "commanded_thrust_n",
        "commanded_gimbal_1_rad",
        "commanded_gimbal_2_rad",
        "delivered_thrust_n",
        "delivered_gimbal_1_rad",
        "delivered_gimbal_2_rad",
        "actual_gimbal_rate_1_rad_s",
        "actual_gimbal_rate_2_rad_s",
        *optional_columns,
    )
    with output_path.open("x", newline="", encoding="utf-8") as csv_file:
        csv_file.write("# 3D simulation input values\n")
        for name, value in input_values.items():
            csv_file.write(f"# {name}={value!r}\n")
        writer = csv.writer(csv_file)
        writer.writerow(columns)
        writer.writerows(
            (
                time_s,
                *sampled_state[index],
                *euler_angles[index],
                *sampled_actuator[index],
                *sampled_commands[index],
                *delivered_commands[index],
                *actual_gimbal_rates[index],
                *sampled_reference[index],
                *sampled_measurements[index],
                *sampled_measured_actuators[index],
                *sampled_forces[index],
                *sampled_torques[index],
                str(result.controller_mode[
                    min(
                        int(np.searchsorted(result.time_s, time_s, side="right") - 1),
                        sample_count - 1,
                    )
                ]),
            )
            for index, time_s in enumerate(sample_times)
        )
    return output_path


_STATE_COLUMNS_3D = (
    "x_m",
    "y_m",
    "z_m",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "quaternion_w",
    "quaternion_x",
    "quaternion_y",
    "quaternion_z",
    "omega_x_rad_s",
    "omega_y_rad_s",
    "omega_z_rad_s",
)


def _validate_3d_result(result: SimulationResult3D) -> int:
    if result.time_s.ndim != 1 or result.time_s.size == 0:
        raise ValueError("3D simulation time history must be a non-empty vector.")
    count = result.time_s.size
    histories = (
        (result.state, 13, "state"),
        (result.reference_state, 13, "reference_state"),
        (result.actuator_state, 3, "actuator_state"),
        (result.control_input, 3, "control_input"),
        (result.control_command, 3, "control_command"),
        (result.measured_state, 13, "measured_state"),
        (result.measured_actuator_state, 5, "measured_actuator_state"),
        (result.net_force_world_n, 3, "net_force_world_n"),
        (result.net_torque_body_nm, 3, "net_torque_body_nm"),
    )
    if (
        not np.all(np.isfinite(result.time_s))
        or np.any(np.diff(result.time_s) <= 0.0)
        or not np.isclose(result.time_s[0], 0.0)
    ):
        raise ValueError("3D simulation time history must be finite and ordered.")
    if result.controller_mode.shape != (count,):
        raise ValueError("3D controller mode history must match the sample count.")
    for history, width, name in histories:
        if history.shape != (count, width) or not np.all(np.isfinite(history)):
            raise ValueError(f"3D {name} history must be finite with shape ({count}, {width}).")
    return count


def _interpolate_rows(
    time_s: np.ndarray, history: np.ndarray, sample_times: np.ndarray
) -> np.ndarray:
    return np.column_stack(
        [
            np.interp(sample_times, time_s, history[:, column])
            for column in range(history.shape[1])
        ]
    )


def _interpolate_quaternions(
    time_s: np.ndarray, quaternions: np.ndarray, sample_times: np.ndarray
) -> np.ndarray:
    sampled = np.empty((sample_times.size, 4), dtype=float)
    for index, sample_time in enumerate(sample_times):
        upper = min(
            int(np.searchsorted(time_s, sample_time, side="right")),
            time_s.size - 1,
        )
        lower = max(upper - 1, 0)
        first = quaternions[lower]
        second = quaternions[upper].copy()
        if float(first @ second) < 0.0:
            second = -second
        interval = time_s[upper] - time_s[lower]
        fraction = 0.0 if interval <= 0.0 else (sample_time - time_s[lower]) / interval
        sampled[index] = normalize_quaternion(
            (1.0 - fraction) * first + fraction * second
        )
    return sampled
