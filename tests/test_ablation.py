"""Ablation checks comparing decay on vs off."""

from __future__ import annotations

import unittest

from src.config import Condition, config_for_condition, config_with_overrides
from src.metrics import compute_all_metrics
from src.model import run_condition


class TestAblation(unittest.TestCase):
    def test_ablation_decay_off_matches_hebbian_only(self) -> None:
        seed = 42
        hebbian_only = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        decay_disabled = config_with_overrides(
            config_for_condition(Condition.HEBBIAN_DECAY, seed=seed),
            use_decay=False,
        )
        weights_hebbian = run_condition(hebbian_only)["network"].clone_weights()
        weights_disabled = run_condition(decay_disabled)["network"].clone_weights()
        self.assertEqual(weights_hebbian, weights_disabled)

    def test_ablation_more_strong_connections_without_decay(self) -> None:
        seed = 42
        hebbian_only = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        hebbian_decay = config_for_condition(Condition.HEBBIAN_DECAY, seed=seed)
        metrics_only = compute_all_metrics(
            run_condition(hebbian_only)["network"], hebbian_only
        )
        metrics_decay = compute_all_metrics(
            run_condition(hebbian_decay)["network"], hebbian_decay
        )
        self.assertGreaterEqual(
            metrics_only["strong_connection_count"],
            metrics_decay["strong_connection_count"],
        )

    def test_ablation_broader_activation_without_decay(self) -> None:
        seed = 42
        hebbian_only = config_for_condition(Condition.HEBBIAN_ONLY, seed=seed)
        hebbian_decay = config_for_condition(Condition.HEBBIAN_DECAY, seed=seed)
        metrics_only = compute_all_metrics(
            run_condition(hebbian_only)["network"], hebbian_only
        )
        metrics_decay = compute_all_metrics(
            run_condition(hebbian_decay)["network"], hebbian_decay
        )
        self.assertGreaterEqual(
            metrics_only["activation_spread"],
            metrics_decay["activation_spread"],
        )


if __name__ == "__main__":
    unittest.main()
