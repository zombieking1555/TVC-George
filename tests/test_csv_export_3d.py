"""Tests for 3D simulation CSV export and replayable attitude samples."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tvc_drone.physics.attitude import quaternion_from_euler
from tvc_drone.logging_viz.csv_export import save_simulation_3d_csv
from tvc_drone.sim.simulation_3d import SimulationResult3D


def _result() -> SimulationResult3D:
    time_s = np.array([0.0, 0.5, 1.0])
    state = np.zeros((3, 13), dtype=float)
    state[:, 6] = 1.0
    state[:, 2] = time_s
    state[-1, 6:10] = quaternion_from_euler(0.1, -0.2, 0.3)
    return SimulationResult3D(
        time_s=time_s,
        state=state,
        reference_state=state.copy(),
        actuator_state=np.tile([9.81, 0.0, 0.0], (3, 1)),
        control_input=np.tile([9.81, 0.0, 0.0], (3, 1)),
        control_command=np.tile([9.81, 0.0, 0.0], (3, 1)),
        controller_mode=np.array(["NMPC", "NMPC", "LQR"]),
        measured_state=state.copy(),
        measured_actuator_state=np.tile([9.81, 0.0, 0.0, 0.0, 0.0], (3, 1)),
        net_force_world_n=np.zeros((3, 3)),
        net_torque_body_nm=np.zeros((3, 3)),
    )


class CsvExport3DTests(unittest.TestCase):
    def test_csv_includes_3d_states_euler_actuators_references_and_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = save_simulation_3d_csv(
                _result(),
                {"gravity_m_s2": 9.81},
                Path(temporary_directory),
            )
            with path.open(newline="", encoding="utf-8") as csv_file:
                comments = []
                while True:
                    position = csv_file.tell()
                    line = csv_file.readline()
                    if not line.startswith("#"):
                        csv_file.seek(position)
                        break
                    comments.append(line)
                reader = csv.DictReader(csv_file)
                rows = list(reader)

        self.assertIn("# gravity_m_s2=9.81\n", comments)
        self.assertEqual(len(rows), 31)
        self.assertIn("y_m", reader.fieldnames)
        self.assertIn("quaternion_w", reader.fieldnames)
        self.assertIn("roll_rad", reader.fieldnames)
        self.assertIn("actual_gimbal_2_rad", reader.fieldnames)
        self.assertIn("measured_gimbal_rate_2_rad_s", reader.fieldnames)
        self.assertIn("delivered_gimbal_1_rad", reader.fieldnames)
        self.assertIn("actual_gimbal_rate_1_rad_s", reader.fieldnames)
        self.assertIn("reference_z_m", reader.fieldnames)
        self.assertEqual(rows[-1]["controller_mode"], "LQR")
        for row in rows:
            quaternion = np.array(
                [
                    float(row[f"quaternion_{component}"])
                    for component in ("w", "x", "y", "z")
                ]
            )
            self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
