"""Stage 1 tests for 3D attitude, single-propeller forces, and integration."""

import unittest

import numpy as np

from tvc_drone.physics.attitude import (
    normalize_quaternion,
    quaternion_from_euler,
    quaternion_to_euler,
    quaternion_to_rotation_matrix,
)
from tvc_drone.physics.physics_3d import (
    VehicleParameters3D,
    evaluate_dynamics_3d,
    ground_contact_geometry_3d,
    gimbal_rotation_matrix,
    resolve_ground_contact_3d,
    thrust_force_body_3d,
    thrust_torque_about_com_body_3d,
)
from tvc_drone.sim.simulation_3d import integrate_free_flight_3d


def _rest_state(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    return np.array([*position, *velocity, *quaternion, *angular_velocity])


class VehicleParameters3DTests(unittest.TestCase):
    def test_uniform_cuboid_inertia_uses_xyz_dimensions(self) -> None:
        vehicle = VehicleParameters3D(mass_kg=1.0)
        inertia_tensor = vehicle.inertia_tensor_body_kg_m2
        assert inertia_tensor is not None

        np.testing.assert_allclose(
            inertia_tensor,
            np.diag([0.0085083333333333, 0.0085083333333333, 0.0020166666666667]),
        )

    def test_full_inertia_tensor_must_be_symmetric_positive_definite(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be symmetric"):
            VehicleParameters3D(
                inertia_tensor_body_kg_m2=(
                    (1.0, 0.1, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                )
            )
        with self.assertRaisesRegex(ValueError, "positive definite"):
            VehicleParameters3D(
                inertia_tensor_body_kg_m2=(
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 0.0),
                )
            )

    def test_propeller_radius_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "propeller_radius_m"):
            VehicleParameters3D(propeller_radius_m=0.0)


class Attitude3DTests(unittest.TestCase):
    def test_quaternion_rotation_and_euler_round_trip(self) -> None:
        quaternion = quaternion_from_euler(0.2, -0.3, 0.4)

        np.testing.assert_allclose(
            quaternion_to_euler(quaternion), [0.2, -0.3, 0.4], atol=1e-12
        )
        np.testing.assert_allclose(
            quaternion_to_rotation_matrix(quaternion).T
            @ quaternion_to_rotation_matrix(quaternion),
            np.eye(3),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            normalize_quaternion(2.0 * quaternion), quaternion, atol=1e-12
        )

    def test_gimbal_axes_preserve_planar_sign_and_are_nested(self) -> None:
        alpha = 0.3
        beta = -0.2
        thrust = thrust_force_body_3d(10.0, [alpha, beta])
        expected = 10.0 * np.array(
            [
                np.sin(alpha) * np.cos(beta),
                -np.sin(beta),
                np.cos(alpha) * np.cos(beta),
            ]
        )

        np.testing.assert_allclose(thrust, expected, atol=1e-12)
        np.testing.assert_allclose(
            gimbal_rotation_matrix([alpha, beta]).T
            @ gimbal_rotation_matrix([alpha, beta]),
            np.eye(3),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            thrust_force_body_3d(10.0, [alpha, 0.0]),
            [10.0 * np.sin(alpha), 0.0, 10.0 * np.cos(alpha)],
            atol=1e-12,
        )


class Dynamics3DTests(unittest.TestCase):
    def test_hover_and_gravity_are_physically_consistent(self) -> None:
        vehicle = VehicleParameters3D()
        hover = evaluate_dynamics_3d(
            _rest_state(), [vehicle.mass_kg * 9.81, 0.0, 0.0], vehicle
        )
        free_fall = evaluate_dynamics_3d(_rest_state(), [0.0, 0.0, 0.0], vehicle)

        np.testing.assert_allclose(hover.state_derivative[3:6], 0.0, atol=1e-12)
        np.testing.assert_allclose(hover.net_torque_body_nm, 0.0, atol=1e-12)
        np.testing.assert_allclose(free_fall.state_derivative[3:6], [0.0, 0.0, -9.81])

    def test_body_thrust_rotates_into_world_frame(self) -> None:
        vehicle = VehicleParameters3D()
        quaternion = quaternion_from_euler(0.0, np.pi / 2.0, 0.0)
        result = evaluate_dynamics_3d(
            _rest_state(quaternion=tuple(quaternion)),
            [5.0, 0.0, 0.0],
            vehicle,
            gravity_m_s2=0.0,
        )

        np.testing.assert_allclose(result.thrust_body_n, [0.0, 0.0, 5.0])
        np.testing.assert_allclose(result.thrust_world_n, [5.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(
            result.state_derivative[3:6], [5.0, 0.0, 0.0], atol=1e-12
        )

    def test_torque_comes_from_mount_to_com_lever_arm(self) -> None:
        vehicle = VehicleParameters3D()
        vertical_force = thrust_force_body_3d(10.0, [0.0, 0.0])
        tilted_force = thrust_force_body_3d(10.0, [0.2, 0.0])

        vertical_torque = thrust_torque_about_com_body_3d(vehicle, vertical_force)
        tilted_torque = thrust_torque_about_com_body_3d(vehicle, tilted_force)

        np.testing.assert_allclose(vertical_torque, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(
            tilted_torque, np.cross([0.0, 0.0, -0.2], tilted_force), atol=1e-12
        )
        self.assertNotEqual(float(tilted_torque[1]), 0.0)

    def test_rotational_equation_includes_angular_momentum_coupling(self) -> None:
        vehicle = VehicleParameters3D(
            inertia_tensor_body_kg_m2=(
                (0.03, 0.0, 0.0),
                (0.0, 0.02, 0.0),
                (0.0, 0.0, 0.01),
            ),
            propulsion_point_body_m=(0.0, 0.0, 0.0),
        )
        omega = np.array([1.0, 2.0, 3.0])
        inertia = np.diag([0.03, 0.02, 0.01])
        expected = np.linalg.solve(inertia, -np.cross(omega, inertia @ omega))
        result = evaluate_dynamics_3d(
            _rest_state(angular_velocity=tuple(omega)),
            [0.0, 0.0, 0.0],
            vehicle,
            gravity_m_s2=0.0,
        )

        np.testing.assert_allclose(result.state_derivative[10:13], expected)


class Integration3DTests(unittest.TestCase):
    def test_free_fall_matches_analytic_three_axis_solution(self) -> None:
        result = integrate_free_flight_3d(
            VehicleParameters3D(),
            _rest_state(position=(1.0, -2.0, 40.0), velocity=(2.0, 3.0, -1.0)),
            [0.0, 0.0, 0.0],
            duration_s=2.0,
            output_step_s=0.1,
        )
        expected_position = np.array([5.0, 4.0, 40.0 - 2.0 - 0.5 * 9.81 * 4.0])
        expected_velocity = np.array([2.0, 3.0, -1.0 - 2.0 * 9.81])

        np.testing.assert_allclose(result.position_world_m[-1], expected_position, atol=1e-8)
        np.testing.assert_allclose(result.velocity_world_m_s[-1], expected_velocity, atol=1e-8)
        self.assertEqual(result.state.shape, (21, 13))

    def test_integrated_attitude_stays_unit_and_matches_constant_rate(self) -> None:
        omega = np.array([0.0, 0.0, 1.5])
        result = integrate_free_flight_3d(
            VehicleParameters3D(propulsion_point_body_m=(0.0, 0.0, 0.0)),
            _rest_state(angular_velocity=tuple(omega)),
            [0.0, 0.0, 0.0],
            duration_s=1.0,
            output_step_s=0.02,
            gravity_m_s2=0.0,
        )

        norms = np.linalg.norm(result.state[:, 6:10], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)
        np.testing.assert_allclose(
            result.euler_angles_rad[-1], [0.0, 0.0, 1.5], atol=2e-6
        )


class GroundContact3DTests(unittest.TestCase):
    def test_contact_projection_accounts_for_pose_and_world_horizontal_position(self) -> None:
        vehicle = VehicleParameters3D(propeller_radius_m=0.14)
        state = _rest_state(
            position=(12.0, -7.0, 0.05),
            quaternion=tuple(quaternion_from_euler(0.4, -0.3, 0.7)),
        )

        resolved = resolve_ground_contact_3d(state, vehicle, [0.1, -0.08])
        clearance, _ = ground_contact_geometry_3d(
            resolved, vehicle, [0.1, -0.08]
        )

        self.assertGreaterEqual(clearance, -1e-10)
        self.assertAlmostEqual(clearance, 0.0, places=10)
        np.testing.assert_array_equal(resolved[:2], state[:2])
        self.assertGreater(resolved[2], state[2])

    def test_collision_aware_substeps_prevent_high_speed_tunneling(self) -> None:
        vehicle = VehicleParameters3D()
        state = _rest_state(
            position=(25.0, -13.0, 1.0),
            velocity=(0.0, 0.0, -100.0),
        )

        result = integrate_free_flight_3d(
            vehicle,
            state,
            [0.0, 0.0, 0.0],
            duration_s=0.02,
            output_step_s=0.02,
        )
        clearances = [
            ground_contact_geometry_3d(sample, vehicle)[0]
            for sample in result.state
        ]

        self.assertGreaterEqual(min(clearances), -1e-9)
        self.assertAlmostEqual(result.state[-1, 2], 0.2, places=7)
        self.assertAlmostEqual(result.state[-1, 5], 0.0, places=7)

    def test_contact_impulse_removes_approach_speed_without_bounce(self) -> None:
        vehicle = VehicleParameters3D()
        state = _rest_state(
            position=(3.0, -2.0, 0.2),
            velocity=(1.0, -0.5, -4.0),
        )

        resolved = resolve_ground_contact_3d(state, vehicle)
        clearance, offset_body = ground_contact_geometry_3d(resolved, vehicle)
        contact_velocity = resolved[3:6] + np.cross(
            resolved[10:13], offset_body
        )

        self.assertAlmostEqual(clearance, 0.0, places=10)
        self.assertGreaterEqual(contact_velocity[2], -1e-10)
        self.assertAlmostEqual(contact_velocity[2], 0.0, places=10)


if __name__ == "__main__":
    unittest.main()
