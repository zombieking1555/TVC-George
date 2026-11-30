"""Reproducible external force and torque inputs for the physical plant."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DisturbanceConfig:
    """External world-frame forces and body torque applied by the plant."""

    enabled: bool = False
    constant_force_world_n: tuple[float, float] = (0.0, 0.0)
    periodic_force_amplitude_world_n: tuple[float, float] = (0.0, 0.0)
    periodic_force_period_s: float = 10.0
    constant_torque_nm: float = 0.0
    periodic_torque_amplitude_nm: float = 0.0
    periodic_torque_period_s: float = 10.0
    stochastic_force_std_n: tuple[float, float] = (0.0, 0.0)
    stochastic_torque_std_nm: float = 0.0
    stochastic_update_frequency_hz: float = 10.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("constant_force_world_n", self.constant_force_world_n),
            ("periodic_force_amplitude_world_n", self.periodic_force_amplitude_world_n),
            ("stochastic_force_std_n", self.stochastic_force_std_n),
        ):
            vector = np.asarray(value, dtype=float)
            if vector.shape != (2,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name} must contain two finite values.")
            if name == "stochastic_force_std_n" and np.any(vector < 0.0):
                raise ValueError(f"{name} values must be non-negative.")
        for name, value in (
            ("periodic_force_period_s", self.periodic_force_period_s),
            ("periodic_torque_period_s", self.periodic_torque_period_s),
            ("stochastic_update_frequency_hz", self.stochastic_update_frequency_hz),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name, value in (
            ("constant_torque_nm", self.constant_torque_nm),
            ("periodic_torque_amplitude_nm", self.periodic_torque_amplitude_nm),
            ("stochastic_torque_std_nm", self.stochastic_torque_std_nm),
        ):
            if not np.isfinite(value) or (
                name == "stochastic_torque_std_nm" and value < 0.0
            ):
                expectation = (
                    "finite and non-negative"
                    if name == "stochastic_torque_std_nm"
                    else "finite"
                )
                raise ValueError(f"{name} must be {expectation}.")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer.")


@dataclass(frozen=True)
class DisturbanceSample:
    force_world_n: NDArray[np.float64]
    torque_nm: float


class DisturbanceProfile:
    """Evaluate deterministic, slowly varying and seeded stochastic loads."""

    def __init__(self, config: DisturbanceConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)
        self._standard_noise: list[NDArray[np.float64]] = []

    def evaluate(self, time_s: float) -> DisturbanceSample:
        if not np.isfinite(time_s) or time_s < 0.0:
            raise ValueError("Disturbance time must be finite and non-negative.")
        if not self.config.enabled:
            return DisturbanceSample(np.zeros(2, dtype=float), 0.0)

        sample_position = (
            time_s * self.config.stochastic_update_frequency_hz
        )
        left_index = int(np.floor(sample_position))
        fraction = sample_position - left_index
        self._ensure_noise(left_index + 1)
        noise = (
            (1.0 - fraction) * self._standard_noise[left_index]
            + fraction * self._standard_noise[left_index + 1]
        )
        force_std = np.asarray(self.config.stochastic_force_std_n, dtype=float)
        force = (
            np.asarray(self.config.constant_force_world_n, dtype=float)
            + np.asarray(self.config.periodic_force_amplitude_world_n, dtype=float)
            * np.sin(2.0 * np.pi * time_s / self.config.periodic_force_period_s)
            + force_std * noise[:2]
        )
        torque = (
            self.config.constant_torque_nm
            + self.config.periodic_torque_amplitude_nm
            * np.sin(2.0 * np.pi * time_s / self.config.periodic_torque_period_s)
            + self.config.stochastic_torque_std_nm * noise[2]
        )
        return DisturbanceSample(force, float(torque))

    def _ensure_noise(self, final_index: int) -> None:
        while len(self._standard_noise) <= final_index:
            self._standard_noise.append(self._rng.normal(size=3))
