"""Sensitivity checks across multiple random seeds."""

from __future__ import annotations

import unittest

from src.config import Condition, config_for_condition
from src.metrics import compute_all_metrics
from src.model import run_condition

SENSITIVITY_SEEDS = [42, 123, 456, 789, 1011]
MAJORITY_THRESHOLD = 4


class TestSensitivity(unittest.TestCase):
    def test_decay_produces_fewer_strong_connections_across_seeds(self) -> None:
        decay_fewer_count = 0
        for seed in SENSITIVITY_SEEDS:
            hebbian_only = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
            hebbian_decay = config_for_condition(Condition.HEBBIAN_DECAY, seed=seed)
            metrics_only = compute_all_metrics(
                run_condition(hebbian_only)["network"], hebbian_only
            )
            metrics_decay = compute_all_metrics(
                run_condition(hebbian_decay)["network"], hebbian_decay
            )
            if (
                metrics_decay["strong_connection_count"]
                <= metrics_only["strong_connection_count"]
            ):
                decay_fewer_count += 1
        self.assertGreaterEqual(decay_fewer_count, MAJORITY_THRESHOLD)

    def test_trained_pathway_among_strongest_across_seeds(self) -> None:
        for condition in (Condition.HEBBIAN_ONLY, Condition.HEBBIAN_DECAY):
            for seed in SENSITIVITY_SEEDS:
                config = config_for_condition(condition, seed=seed)
                metrics = compute_all_metrics(
                    run_condition(config)["network"], config
                )
                self.assertTrue(
                    metrics["trained_pathway_among_strongest"],
                    msg=(
                        f"Trained pathway not among strongest for {condition.value} "
                        f"with seed {seed}"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
