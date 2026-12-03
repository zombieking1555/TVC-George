"""Unit tests for numerical linearization and controllability analysis."""

import unittest

import numpy as np

from tvc_drone.controllers.control_analysis import (
    controllability_analysis,
    linearize_system,
)


class LinearizeSystemTests(unittest.TestCase):
    def test_linearizes_affine_dynamics_and_reports_equilibrium_residual(self) -> None:
        matrix_a = np.array([[1.0, 2.0], [-3.0, 4.0]])
        matrix_b = np.array([[2.0], [-1.0]])

        result = linearize_system(
            lambda state, control: matrix_a @ state + matrix_b @ control,
            [0.25, -0.5],
            [0.75],
        )

        np.testing.assert_allclose(result.A, matrix_a, atol=1e-8)
        np.testing.assert_allclose(result.B, matrix_b, atol=1e-8)
        np.testing.assert_allclose(
            result.derivative,
            matrix_a @ np.array([0.25, -0.5]) + matrix_b[:, 0] * 0.75,
        )
        self.assertFalse(result.is_equilibrium)
        self.assertAlmostEqual(
            result.equilibrium_residual_norm,
            np.linalg.norm(result.derivative, ord=np.inf),
        )

    def test_uses_one_sided_differences_at_state_and_input_bounds(self) -> None:
        result = linearize_system(
            lambda state, control: 2.0 * state + 3.0 * control,
            [0.0],
            [1.0],
            state_bounds=([0.0], [1.0]),
            input_bounds=([0.0], [1.0]),
        )

        np.testing.assert_allclose(result.A, [[2.0]], atol=1e-8)
        np.testing.assert_allclose(result.B, [[3.0]], atol=1e-8)


class ControllabilityAnalysisTests(unittest.TestCase):
    def test_finds_full_controllability_and_builds_the_krylov_matrix(self) -> None:
        result = controllability_analysis(
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0], [1.0]],
        )

        np.testing.assert_array_equal(result.matrix, [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(result.rank, 2)
        self.assertEqual(result.state_dimension, 2)
        self.assertTrue(result.fully_controllable)
        self.assertIsNone(result.conditioning_warning)

    def test_reports_rank_deficiency(self) -> None:
        result = controllability_analysis(
            np.zeros((2, 2)),
            [[1.0], [0.0]],
        )

        self.assertEqual(result.rank, 1)
        self.assertFalse(result.fully_controllable)
        self.assertIn("Rank deficient", result.conditioning_warning)


if __name__ == "__main__":
    unittest.main()
