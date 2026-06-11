"""Deterministic seed reproducibility checks."""

from __future__ import annotations

import unittest

from src.config import Condition, config_for_condition
from src.metrics import compute_all_metrics
from src.model import run_condition


class TestReproducibility(unittest.TestCase):
    def test_identical_results_same_seed(self) -> None:
        seed = 42
        for condition in (Condition.HEBBIAN_ONLY, Condition.HEBBIAN_DECAY):
            config = config_for_condition(condition, seed=seed)
            first = run_condition(config)
            second = run_condition(config)
            self.assertEqual(
                first["network"].clone_weights(),
                second["network"].clone_weights(),
            )
            metrics_first = compute_all_metrics(first["network"], config)
            metrics_second = compute_all_metrics(second["network"], config)
            self.assertEqual(metrics_first, metrics_second)

    def test_different_seeds_may_differ(self) -> None:
        config_a = config_for_condition(Condition.HEBBIAN_ONLY, seed=42)
        config_b = config_for_condition(Condition.HEBBIAN_ONLY, seed=99)
        network_a = run_condition(config_a)["network"]
        network_b = run_condition(config_b)["network"]
        self.assertNotEqual(
            network_a.clone_weights(),
            network_b.clone_weights(),
        )


if __name__ == "__main__":
    unittest.main()
