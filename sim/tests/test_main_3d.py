"""Headless end-to-end coverage for the 3D demo entry point."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Main3DEndToEndTests(unittest.TestCase):
    def test_main_runs_to_completion_with_a_short_headless_profile(self) -> None:
        script = """
from dataclasses import replace
import os
import runpy
from pathlib import Path
import tvc_drone.sim.simulation_3d as simulation_3d
import tvc_drone.logging_viz.csv_export as csv_export

original_export = csv_export.save_simulation_3d_csv

def temporary_export(result, values):
    return original_export(
        result,
        values,
        output_directory=Path(os.environ["TVC_SIMULATION_OUTPUT_DIRECTORY"]),
    )

original_profile = simulation_3d.simulation_profile_3d

def short_profile(name):
    config = original_profile(name, duration_s=0.05)
    return replace(
        config,
        nmpc_config=replace(
            config.nmpc_config,
            horizon_steps=2,
            control_hold_steps=1,
            max_iterations=1,
        ),
    )

simulation_3d.simulation_profile_3d = short_profile
csv_export.save_simulation_3d_csv = temporary_export
runpy.run_path("main.py", run_name="__main__")
"""
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        with tempfile.TemporaryDirectory() as output_directory:
            environment["TVC_SIMULATION_OUTPUT_DIRECTORY"] = output_directory
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=PROJECT_ROOT,
                env=environment,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            generated_csvs = list(Path(output_directory).glob("simulation_3d_*.csv"))

        self.assertEqual(
            completed.returncode,
            0,
            msg=f"main.py failed:\n{completed.stdout}\n{completed.stderr}",
        )
        self.assertIn("3D simulation data saved to:", completed.stdout)
        self.assertIn("3D controller updates:", completed.stdout)
        self.assertEqual(len(generated_csvs), 1)


if __name__ == "__main__":
    unittest.main()
