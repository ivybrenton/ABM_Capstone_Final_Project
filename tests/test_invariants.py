"""Invariant checks for the neuron network simulation."""

from __future__ import annotations

import math
import unittest

from src.config import Condition, config_for_condition
from src.model import Network, Trainer, create_network, run_condition


def assert_weights_within_bounds(network: Network) -> None:
    for edge, weight in network.iter_edges():
        assert 0.0 <= weight <= 1.0, f"Weight out of bounds on edge {edge}: {weight}"


def assert_network_size_constant(network: Network) -> None:
    expected = network.config.grid_size ** 2
    assert len(network.neurons) == expected, (
        f"Expected {expected} neurons, found {len(network.neurons)}"
    )


def assert_topology_unchanged(network: Network) -> None:
    assert set(network.edges.keys()) == set(network.initial_edge_ids), (
        "Network topology changed during simulation."
    )


def assert_activation_binary(network: Network) -> None:
    for neuron in network.neurons.values():
        assert isinstance(neuron.is_active, bool), (
            f"Neuron {neuron.neuron_id} has non-binary activation: {neuron.is_active!r}"
        )


def assert_no_nan_or_inf(network: Network) -> None:
    for edge, weight in network.iter_edges():
        assert not math.isnan(weight), f"NaN weight on edge {edge}"
        assert not math.isinf(weight), f"Infinite weight on edge {edge}"


def assert_all_invariants(network: Network) -> None:
    assert_weights_within_bounds(network)
    assert_network_size_constant(network)
    assert_topology_unchanged(network)
    assert_activation_binary(network)
    assert_no_nan_or_inf(network)
    violations = network.validate_invariants()
    assert not violations, f"Invariant violations: {violations}"


class TestInvariants(unittest.TestCase):
    def test_invariants_after_hebbian_only_training(self) -> None:
        config = config_for_condition(Condition.HEBBIAN_ONLY)
        result = run_condition(config)
        assert_all_invariants(result["network"])

    def test_invariants_after_hebbian_decay_training(self) -> None:
        config = config_for_condition(Condition.HEBBIAN_DECAY)
        result = run_condition(config)
        assert_all_invariants(result["network"])

    def test_invariants_each_training_trial(self) -> None:
        config = config_for_condition(Condition.HEBBIAN_DECAY)
        network = create_network(config)
        trainer = Trainer(network, config)
        for _ in range(config.training_trials):
            trainer._run_single_trial()
            assert_all_invariants(network)

    def test_validate_invariants_returns_empty_when_ok(self) -> None:
        config = config_for_condition(Condition.HEBBIAN_ONLY)
        network = create_network(config)
        Trainer(network, config).run_training()
        self.assertEqual(network.validate_invariants(), [])


if __name__ == "__main__":
    unittest.main()
