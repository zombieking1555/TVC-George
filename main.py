"""Run the LQR-controlled gimbaled single-propeller example."""

from dataclasses import replace

import numpy as np

from analysis import (
    format_operating_point_report,
    plot_control_inputs,
    plot_results,
    plot_trajectory,
)
from csv_export import save_simulation_csv
from nmpc import NonlinearMPCController
from parameters import SimulationConfig, VehicleParameters
from playback import animate_simulation
from references import ReferenceState, constant_reference
from simulation import run_simulation

DESIRED_X_M = 0.0
DESIRED_Z_M = 0.0
DESIRED_VX_M_S = 0.0
DESIRED_VZ_M_S = 0.0
DESIRED_BODY_ANGLE_DEG = 0.0
DESIRED_ANGULAR_VELOCITY_DEG_S = 0.0
GIMBAL_HARD_STOP_DEG = 15.0
MINIMUM_THRUST_N = 0.0
MAXIMUM_THRUST_N = 20.0
MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S = 150.0
MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2 = 720.0
GIMBAL_ACTUATOR_LAG_S = 0.05
THRUST_RESPONSE_LAG_S = 0.1
INITIAL_X_M = .4
INITIAL_Z_M = -0.2
INITIAL_VX_M_S = 0.1
INITIAL_VZ_M_S = -0.1
INITIAL_BODY_ANGLE_DEG = -3.0
INITIAL_ANGULAR_VELOCITY_DEG_S = 10.0


def main() -> None:
    vehicle = VehicleParameters(
        mass_kg=1.0,
        moment_of_inertia_kg_m2=0.025,
        center_of_mass_body_m=(0.0, 0.0),
        propulsion_point_body_m=(0.0, -0.20),
    )
    reference = ReferenceState(
        x_m=DESIRED_X_M,
        z_m=DESIRED_Z_M,
        vx_m_s=DESIRED_VX_M_S,
        vz_m_s=DESIRED_VZ_M_S,
        theta_rad=np.deg2rad(DESIRED_BODY_ANGLE_DEG),
        omega_rad_s=np.deg2rad(DESIRED_ANGULAR_VELOCITY_DEG_S),
    )
    config = SimulationConfig(
        duration_s=20.0,
        output_step_s=0.01,
        initial_position_world_m=(INITIAL_X_M, INITIAL_Z_M),
        initial_velocity_world_m_s=(INITIAL_VX_M_S, INITIAL_VZ_M_S),
        thrust_magnitude_n=10.0,
        initial_angle_rad=np.deg2rad(INITIAL_BODY_ANGLE_DEG),
        initial_angular_velocity_rad_s=np.deg2rad(
            INITIAL_ANGULAR_VELOCITY_DEG_S
        ),
        minimum_thrust_n=MINIMUM_THRUST_N,
        maximum_thrust_n=MAXIMUM_THRUST_N,
        maximum_gimbal_angular_velocity_rad_s=np.deg2rad(
            MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S
        ),
        maximum_gimbal_angular_acceleration_rad_s2=np.deg2rad(
            MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2
        ),
        gimbal_actuator_lag_s=GIMBAL_ACTUATOR_LAG_S,
        thrust_response_lag_s=THRUST_RESPONSE_LAG_S,
        reference_trajectory=constant_reference(reference),
    )

    equilibrium_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    equilibrium_input = np.array(
        [vehicle.mass_kg * config.gravity_m_s2, 0.0]
    )
    actuator_equilibrium_state = np.array(
        [equilibrium_input[0], equilibrium_input[1], 0.0]
    )
    controller = NonlinearMPCController(
        vehicle,
        config,
        equilibrium_state,
        actuator_equilibrium_state,
        equilibrium_input,
        input_limits=(
            (MINIMUM_THRUST_N, MAXIMUM_THRUST_N),
            (
                -np.deg2rad(GIMBAL_HARD_STOP_DEG),
                np.deg2rad(GIMBAL_HARD_STOP_DEG),
            ),
        ),
        control_period_s=0.05,
        horizon_steps=16,
        max_iterations=6,
    )
    controller_config = replace(config, controller=controller)
    result = run_simulation(vehicle, controller_config)
    csv_path = save_simulation_csv(
        result,
        {
            "DESIRED_X_M": DESIRED_X_M,
            "DESIRED_Z_M": DESIRED_Z_M,
            "DESIRED_VX_M_S": DESIRED_VX_M_S,
            "DESIRED_VZ_M_S": DESIRED_VZ_M_S,
            "DESIRED_BODY_ANGLE_DEG": DESIRED_BODY_ANGLE_DEG,
            "DESIRED_ANGULAR_VELOCITY_DEG_S": (
                DESIRED_ANGULAR_VELOCITY_DEG_S
            ),
            "GIMBAL_HARD_STOP_DEG": GIMBAL_HARD_STOP_DEG,
            "MINIMUM_THRUST_N": MINIMUM_THRUST_N,
            "MAXIMUM_THRUST_N": MAXIMUM_THRUST_N,
            "MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S": (
                MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S
            ),
            "MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2": (
                MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2
            ),
            "GIMBAL_ACTUATOR_LAG_S": GIMBAL_ACTUATOR_LAG_S,
            "THRUST_RESPONSE_LAG_S": THRUST_RESPONSE_LAG_S,
            "INITIAL_X_M": INITIAL_X_M,
            "INITIAL_Z_M": INITIAL_Z_M,
            "INITIAL_VX_M_S": INITIAL_VX_M_S,
            "INITIAL_VZ_M_S": INITIAL_VZ_M_S,
            "INITIAL_BODY_ANGLE_DEG": INITIAL_BODY_ANGLE_DEG,
            "INITIAL_ANGULAR_VELOCITY_DEG_S": (
                INITIAL_ANGULAR_VELOCITY_DEG_S
            ),
        },
    )

    print(f"Simulation data saved to: {csv_path}")
    print(
        f"Final COM position with NMPC (m): {result.position_world_m[-1]}"
    )
    print(
        "NMPC optimizer: "
        f"{controller.optimization_successes}/{controller.optimization_calls} "
        "updates converged; "
        f"last status: {controller.last_optimization_message}"
    )
    print(format_operating_point_report(controller.analysis))

    plot_results(result, config=controller_config, show=False)
    plot_trajectory(result, config=controller_config, show=False)
    plot_control_inputs(result, label="NMPC controls", show=False)
    animate_simulation(result, vehicle, controller_config)


if __name__ == "__main__":
    main()
