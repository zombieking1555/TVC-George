"""Export simulation state histories and run inputs as CSV."""

import csv
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np

from simulation import SimulationResult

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
