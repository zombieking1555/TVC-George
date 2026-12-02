"""Reproducible 3D external force and torque inputs for the physical plant."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _vector3(value: tuple[float, float, float], name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    return vector


@dataclass(frozen=True)
class DisturbanceConfig:
    """External 3D world-frame forces and body-frame torques applied by the plant.

    Z-axis (yaw) torque components default to 0.0 so rotational motion about z
    can remain unexcited when yaw is counteracted or cancelled, while still
    allowing z-axis disturbance torques to be enabled later.
    """

    enabled: bool = False
    constant_force_world_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic_force_amplitude_world_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic_force_period_s: float = 10.0
    constant_torque_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic_torque_amplitude_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic_torque_period_s: float = 10.0
    stochastic_force_std_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stochastic_torque_std_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stochastic_update_frequency_hz: float = 10.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("constant_force_world_n", self.constant_force_world_n),
            (
                "periodic_force_amplitude_world_n",
                self.periodic_force_amplitude_world_n,
            ),
            ("stochastic_force_std_n", self.stochastic_force_std_n),
            ("constant_torque_body_nm", self.constant_torque_body_nm),
            (
                "periodic_torque_amplitude_body_nm",
                self.periodic_torque_amplitude_body_nm,
            ),
            ("stochastic_torque_std_body_nm", self.stochastic_torque_std_body_nm),
        ):
            vector = _vector3(value, name)
            if name.startswith("stochastic_") and np.any(vector < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name, value in (
            ("periodic_force_period_s", self.periodic_force_period_s),
            ("periodic_torque_period_s", self.periodic_torque_period_s),
            (
                "stochastic_update_frequency_hz",
                self.stochastic_update_frequency_hz,
            ),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer.")


@dataclass(frozen=True)
class DisturbanceSample:
    """One 3D world-frame force and body-frame torque sample."""

    force_world_n: NDArray[np.float64]
    torque_body_nm: NDArray[np.float64]


class DisturbanceProfile:
    """Evaluate deterministic, slowly varying, and seeded 3D stochastic loads."""

    def __init__(self, config: DisturbanceConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)
        self._standard_noise: list[NDArray[np.float64]] = []

    def evaluate(self, time_s: float) -> DisturbanceSample:
        if not np.isfinite(time_s) or time_s < 0.0:
            raise ValueError("Disturbance time must be finite and non-negative.")
        if not self.config.enabled:
            return DisturbanceSample(
                np.zeros(3, dtype=float), np.zeros(3, dtype=float)
            )

        sample_position = time_s * self.config.stochastic_update_frequency_hz
        left_index = int(np.floor(sample_position))
        fraction = sample_position - left_index
        self._ensure_noise(left_index + 1)
        noise = (
            (1.0 - fraction) * self._standard_noise[left_index]
            + fraction * self._standard_noise[left_index + 1]
        )
        force = (
            np.asarray(self.config.constant_force_world_n, dtype=float)
            + np.asarray(
                self.config.periodic_force_amplitude_world_n, dtype=float
            )
            * np.sin(2.0 * np.pi * time_s / self.config.periodic_force_period_s)
            + np.asarray(self.config.stochastic_force_std_n, dtype=float)
            * noise[:3]
        )
        torque = (
            np.asarray(self.config.constant_torque_body_nm, dtype=float)
            + np.asarray(
                self.config.periodic_torque_amplitude_body_nm, dtype=float
            )
            * np.sin(
                2.0 * np.pi * time_s / self.config.periodic_torque_period_s
            )
            + np.asarray(self.config.stochastic_torque_std_body_nm, dtype=float)
            * noise[3:6]
        )
        return DisturbanceSample(force, torque)

    def _ensure_noise(self, final_index: int) -> None:
        while len(self._standard_noise) <= final_index:
            self._standard_noise.append(self._rng.normal(size=6))
