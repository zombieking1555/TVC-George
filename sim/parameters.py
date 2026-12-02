"""Backward-compatible re-exports for subsystem-owned configuration dataclasses."""

from tvc_drone.physics.actuators import ActuatorParameters3D
from tvc_drone.physics.disturbances import DisturbanceConfig
from tvc_drone.physics.physics_3d import VehicleParameters3D
from tvc_drone.sensors_estimation.estimator import EstimatorConfig
from tvc_drone.sensors_estimation.sensors import SensorConfig3D
from tvc_drone.sim.simulation_3d import SimulationConfig3D, simulation_profile_3d

__all__ = [
    "ActuatorParameters3D",
    "DisturbanceConfig",
    "EstimatorConfig",
    "SensorConfig3D",
    "SimulationConfig3D",
    "VehicleParameters3D",
    "simulation_profile_3d",
]
