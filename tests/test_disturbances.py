"""Tests for physical external loads and reproducible disturbance sequences."""

import unittest

import numpy as np

from disturbances import DisturbanceProfile
from parameters import (
    DisturbanceConfig,
    ModelMismatchConfig,
    SimulationConfig,
    VehicleParameters,
    simulation_profile,
)
from simulation import run_simulation


class DisturbanceTests(unittest.TestCase):
    def test_constant_force_and_torque_enter_physical_equations(self) -> None:
        config = SimulationConfig(
            duration_s=0.1,
            output_step_s=0.05,
            gravity_m_s2=0.0,
            initial_position_world_m=(0.0, 2.0),
            thrust_magnitude_n=0.0,
            disturbance_config=DisturbanceConfig(
                enabled=True,
                constant_force_world_n=(2.0, 0.0),
                constant_torque_nm=0.05,
            ),
        )

        result = run_simulation(VehicleParameters(), config)

        self.assertAlmostEqual(result.velocity_world_m_s[-1, 0], 0.2, places=7)
        assert result.net_force_world_n is not None
        assert result.net_torque_nm is not None
        np.testing.assert_allclose(result.net_force_world_n[:, 0], 2.0)
        np.testing.assert_allclose(result.net_torque_nm, 0.05)

    def test_stochastic_disturbances_are_seed_reproducible(self) -> None:
        config = DisturbanceConfig(
            enabled=True,
            stochastic_force_std_n=(0.1, 0.2),
            stochastic_torque_std_nm=0.03,
            random_seed=123,
        )
        first = DisturbanceProfile(config)
        repeated = DisturbanceProfile(config)
        times = (0.0, 0.03, 0.17, 0.4)

        for time_s in times:
            sample = first.evaluate(time_s)
            same_sample = repeated.evaluate(time_s)
            np.testing.assert_array_equal(
                sample.force_world_n, same_sample.force_world_n
            )
            self.assertEqual(sample.torque_nm, same_sample.torque_nm)

    def test_actual_mass_mismatch_changes_physics_not_nominal_parameters(self) -> None:
        vehicle = VehicleParameters()
        result = run_simulation(
            vehicle,
            SimulationConfig(
                duration_s=0.1,
                output_step_s=0.01,
                gravity_m_s2=0.0,
                initial_position_world_m=(0.0, 2.0),
                thrust_magnitude_n=10.0,
                model_mismatch=ModelMismatchConfig(
                    enabled=True, mass_scale=2.0
                ),
            ),
        )

        self.assertAlmostEqual(result.velocity_world_m_s[-1, 1], 0.5, places=7)
        self.assertEqual(vehicle.mass_kg, 1.0)

    def test_named_profiles_are_available_and_ideal_is_unchanged(self) -> None:
        ideal = simulation_profile("ideal")
        mild = simulation_profile("mild")
        moderate = simulation_profile("moderate")
        strong = simulation_profile("strong")

        self.assertEqual(ideal.gimbal_actuator_lag_s, 0.0)
        self.assertFalse(ideal.disturbance_config.enabled)
        self.assertFalse(ideal.model_mismatch.enabled)
        self.assertFalse(ideal.estimator_config.enabled)
        self.assertTrue(mild.sensor_config.is_ideal is False)
        self.assertTrue(mild.disturbance_config.enabled)
        self.assertTrue(moderate.model_mismatch.enabled)
        self.assertGreater(
            strong.gimbal_actuator_lag_s, moderate.gimbal_actuator_lag_s
        )
        with self.assertRaisesRegex(ValueError, "profile must be one of"):
            simulation_profile("unknown")

    def test_mild_profile_gimbal_makes_a_finite_response_to_a_command_step(self) -> None:
        config = simulation_profile(
            "mild",
            duration_s=0.3,
            output_step_s=0.005,
            initial_position_world_m=(0.0, 1.0),
            thrust_magnitude_n=9.81,
            gimbal_angle_rad=0.1,
        )

        result = run_simulation(VehicleParameters(), config)

        assert result.actual_gimbal_angle_rad is not None
        assert result.gimbal_command_rad is not None
        self.assertGreater(result.actual_gimbal_angle_rad[-1], 0.05)
        self.assertLess(result.actual_gimbal_angle_rad[1], 0.1)
        self.assertLessEqual(result.actual_gimbal_angle_rad[-1], 0.101)
        self.assertGreater(
            np.max(np.abs(result.gimbal_command_rad - result.actual_gimbal_angle_rad)),
            0.01,
        )


if __name__ == "__main__":
    unittest.main()
