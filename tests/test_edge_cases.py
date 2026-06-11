"""Edge-case verification checks."""

from __future__ import annotations

import unittest

from src.config import Condition, config_for_condition, config_with_overrides
from src.metrics import activation_spread_count, compute_all_metrics
from src.model import Trainer, create_network, run_condition


class TestEdgeCases(unittest.TestCase):
    def test_zero_learning_rate_prevents_growth(self) -> None:
        base = config_for_condition(Condition.HEBBIAN_ONLY)
        config = config_with_overrides(base, learning_rate=0.0)
        network = create_network(config)
        initial_weights = network.clone_weights()
        Trainer(network, config).run_training()
        self.assertEqual(network.clone_weights(), initial_weights)

    def test_zero_decay_rate_equivalent_to_hebbian_only(self) -> None:
        seed = 42
        hebbian_only = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        decay_zero = config_with_overrides(
            config_for_condition(Condition.HEBBIAN_DECAY, seed=seed),
            decay_rate=0.0,
        )
        weights_hebbian = run_condition(hebbian_only)["network"].clone_weights()
        weights_decay_zero = run_condition(decay_zero)["network"].clone_weights()
        self.assertEqual(weights_hebbian, weights_decay_zero)

    def test_high_threshold_limits_spread(self) -> None:
        seed = 42
        normal = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        high_threshold = config_with_overrides(normal, activation_threshold=0.99)
        normal_network = run_condition(normal)["network"]
        high_network = run_condition(high_threshold)["network"]
        normal_spread = activation_spread_count(normal_network, normal)
        high_spread = activation_spread_count(high_network, high_threshold)
        self.assertLessEqual(high_spread, normal_spread)
        self.assertLessEqual(high_spread, 2)

    def test_low_threshold_increases_spread(self) -> None:
        seed = 42
        normal = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        low_threshold = config_with_overrides(normal, activation_threshold=0.01)
        normal_network = run_condition(normal)["network"]
        low_network = run_condition(low_threshold)["network"]
        normal_spread = activation_spread_count(normal_network, normal)
        low_spread = activation_spread_count(low_network, low_threshold)
        self.assertGreaterEqual(low_spread, normal_spread)


if __name__ == "__main__":
    unittest.main()
