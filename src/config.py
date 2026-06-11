"""Simulation configuration and condition definitions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Condition(Enum):
    HEBBIAN_ONLY = "hebbian_only"
    HEBBIAN_DECAY = "hebbian_decay"


@dataclass(frozen=True)
class SimulationConfig:
    grid_size: int = 5
    learning_rate: float = 0.05
    decay_rate: float = 0.01
    activation_threshold: float = 0.50
    training_trials: int = 100
    spreading_steps: int = 5
    random_seed: int = 42
    initial_weight_min: float = 0.15
    initial_weight_max: float = 0.25
    strong_connection_threshold: float = 0.70
    post_training_spreading_steps: int = 5
    use_decay: bool = False

    @property
    def center_row(self) -> int:
        return self.grid_size // 2

    @property
    def center_col(self) -> int:
        return self.grid_size // 2

    @property
    def center_neuron_id(self) -> int:
        return self.neuron_id(self.center_row, self.center_col)

    @property
    def upper_neighbor_id(self) -> int:
        return self.neuron_id(self.center_row - 1, self.center_col)

    def neuron_id(self, row: int, col: int) -> int:
        return row * self.grid_size + col


def config_for_condition(condition: Condition, seed: int = 42) -> SimulationConfig:
    use_decay = condition == Condition.HEBBIAN_DECAY
    return SimulationConfig(random_seed=seed, use_decay=use_decay)


def config_with_overrides(base: SimulationConfig, **overrides) -> SimulationConfig:
    return replace(base, **overrides)
