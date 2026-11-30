"""Backward-compatible re-exports for subsystem-owned configuration dataclasses."""

from actuators import ActuatorParameters3D
from disturbances import DisturbanceConfig
from physics_3d import VehicleParameters3D
from sensors import SensorConfig3D
from simulation_3d import SimulationConfig3D, simulation_profile_3d

__all__ = [
    "ActuatorParameters3D",
    "DisturbanceConfig",
    "SensorConfig3D",
    "SimulationConfig3D",
    "VehicleParameters3D",
    "simulation_profile_3d",
]
