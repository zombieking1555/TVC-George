"""Reproducible external force and torque inputs for the physical plant."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from parameters import DisturbanceConfig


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
