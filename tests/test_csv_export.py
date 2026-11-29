"""Tests for 30 Hz simulation CSV exports."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from csv_export import (
    ACTUATOR_STATE_COLUMNS,
    CONTROL_COMMAND_COLUMNS,
    STATE_COLUMNS,
    save_simulation_csv,
)
from simulation import SimulationResult


class CsvExportTests(unittest.TestCase):
    def test_saves_all_states_at_30_hz_with_inputs_in_header(self) -> None:
        time_s = np.array([0.0, 0.1, 0.2])
        state = np.column_stack(
            [time_s + offset for offset in range(len(STATE_COLUMNS))]
        )
        result = SimulationResult(time_s=time_s, state=state)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = save_simulation_csv(
                result,
                {
                    "INITIAL_X_M": 2.0,
                    "MAXIMUM_THRUST_N": 20.0,
                    "MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2": 720.0,
                },
                Path(temporary_directory) / "simulation_data",
            )

            lines = output_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("# INITIAL_X_M=2.0", lines)
            self.assertIn("# MAXIMUM_THRUST_N=20.0", lines)
            self.assertIn(
                "# MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2=720.0", lines
            )
            data_lines = [line for line in lines if not line.startswith("#")]
            rows = list(csv.DictReader(data_lines))

        self.assertEqual(len(rows), 7)
        self.assertEqual(
            list(rows[0]),
            ["time_s", *STATE_COLUMNS],
        )
        np.testing.assert_allclose(
            [float(row["time_s"]) for row in rows],
            np.arange(7, dtype=float) / 30.0,
        )
        self.assertAlmostEqual(float(rows[3]["x_m"]), 0.1)
        self.assertAlmostEqual(float(rows[-1]["omega_rad_s"]), 5.2)

    def test_appends_actuator_states_without_changing_physical_columns(self) -> None:
        time_s = np.array([0.0, 0.1, 0.2])
        state = np.zeros((3, 6))
        actuators = np.column_stack((time_s + 1.0, time_s + 2.0, time_s + 3.0))
        result = SimulationResult(
            time_s=time_s, state=state, actuator_state=actuators
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = save_simulation_csv(
                result, {}, Path(temporary_directory) / "simulation_data"
            )
            data_lines = [
                line
                for line in path.read_text(encoding="utf-8").splitlines()
                if not line.startswith("#")
            ]
            rows = list(csv.DictReader(data_lines))

        self.assertEqual(
            list(rows[0]), ["time_s", *STATE_COLUMNS, *ACTUATOR_STATE_COLUMNS]
        )
        self.assertAlmostEqual(
            float(rows[-1][ACTUATOR_STATE_COLUMNS[0]]), 1.2
        )

    def test_exports_command_measurement_estimate_and_disturbance_histories(self) -> None:
        time_s = np.array([0.0, 0.1, 0.2])
        states = np.zeros((3, 6))
        actuators = np.column_stack((np.ones(3), np.linspace(0.0, 0.1, 3), np.zeros(3)))
        commands = np.column_stack((np.ones(3), np.linspace(0.0, 0.2, 3)))
        result = SimulationResult(
            time_s=time_s,
            state=states,
            actuator_state=actuators,
            control_command=commands,
            measured_state=states + 0.01,
            measured_actuator_state=actuators,
            estimated_state=states + 0.02,
            estimated_actuator_state=actuators,
            disturbance_force_world_n=np.ones((3, 2)),
            disturbance_torque_nm=np.ones(3) * 0.1,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = save_simulation_csv(
                result, {"SIMULATION_PROFILE": "mild"},
                Path(temporary_directory) / "simulation_data",
            )
            lines = path.read_text(encoding="utf-8").splitlines()
            rows = list(csv.DictReader(
                line for line in lines if not line.startswith("#")
            ))

        self.assertIn("# SIMULATION_PROFILE='mild'", lines)
        self.assertIn(CONTROL_COMMAND_COLUMNS[1], rows[0])
        self.assertIn("measured_x_m", rows[0])
        self.assertIn("estimated_x_m", rows[0])
        self.assertIn("disturbance_torque_nm", rows[0])
        self.assertAlmostEqual(float(rows[-1][CONTROL_COMMAND_COLUMNS[1]]), 0.2)


if __name__ == "__main__":
    unittest.main()
