"""Network model: neurons, activation spreading, Hebbian learning, and decay."""

from __future__ import annotations

import math
import random
from copy import deepcopy
from typing import Iterator

from src.config import SimulationConfig


def canonical_edge(id_a: int, id_b: int) -> tuple[int, int]:
    return (min(id_a, id_b), max(id_a, id_b))


class Neuron:
    def __init__(self, neuron_id: int, row: int, col: int) -> None:
        self.neuron_id = neuron_id
        self.row = row
        self.col = col
        self.is_active = False

    def reset_activation(self) -> None:
        self.is_active = False

    def set_active(self, active: bool) -> None:
        self.is_active = active


class Network:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.neurons: dict[int, Neuron] = {}
        self.edges: dict[tuple[int, int], float] = {}
        self._neighbors: dict[int, list[int]] = {}
        self._build_topology()
        rng = random.Random(config.random_seed)
        self._initialize_weights(rng)
        self.initial_edge_ids = frozenset(self.edges.keys())
        self.held_active: set[int] = set()

    def _build_topology(self) -> None:
        size = self.config.grid_size
        for row in range(size):
            for col in range(size):
                neuron_id = self.config.neuron_id(row, col)
                self.neurons[neuron_id] = Neuron(neuron_id, row, col)

        for neuron_id, neuron in self.neurons.items():
            neighbors: list[int] = []
            for d_row, d_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                n_row, n_col = neuron.row + d_row, neuron.col + d_col
                if 0 <= n_row < size and 0 <= n_col < size:
                    neighbor_id = self.config.neuron_id(n_row, n_col)
                    neighbors.append(neighbor_id)
                    edge = canonical_edge(neuron_id, neighbor_id)
                    if edge not in self.edges:
                        self.edges[edge] = 0.0
            self._neighbors[neuron_id] = neighbors

    def _initialize_weights(self, rng: random.Random) -> None:
        low = self.config.initial_weight_min
        high = self.config.initial_weight_max
        for edge in self.edges:
            self.edges[edge] = rng.uniform(low, high)

    def get_neighbors(self, neuron_id: int) -> list[int]:
        return list(self._neighbors[neuron_id])

    def get_weight(self, id_a: int, id_b: int) -> float:
        return self.edges[canonical_edge(id_a, id_b)]

    def set_weight(self, id_a: int, id_b: int, weight: float) -> None:
        edge = canonical_edge(id_a, id_b)
        if edge not in self.edges:
            raise KeyError(f"Edge {edge} is not part of the fixed topology.")
        self.edges[edge] = weight

    def reset_all_activations(self) -> None:
        for neuron in self.neurons.values():
            neuron.reset_activation()

    def apply_external_activation(self, neuron_ids: list[int]) -> None:
        for neuron_id in neuron_ids:
            self.neurons[neuron_id].set_active(True)

    def compute_incoming_activation(self, neuron_id: int) -> float:
        total = 0.0
        for neighbor_id in self.get_neighbors(neuron_id):
            if self.neurons[neighbor_id].is_active:
                total += self.get_weight(neuron_id, neighbor_id)
        return total

    def update_activations(self) -> None:
        new_states: dict[int, bool] = {}
        threshold = self.config.activation_threshold
        for neuron_id in self.neurons:
            incoming = self.compute_incoming_activation(neuron_id)
            new_states[neuron_id] = incoming >= threshold
        for neuron_id, active in new_states.items():
            if neuron_id in self.held_active:
                self.neurons[neuron_id].set_active(True)
            else:
                self.neurons[neuron_id].set_active(active)

    def set_held_active(self, neuron_ids: list[int]) -> None:
        self.held_active = set(neuron_ids)

    def clear_held_active(self) -> None:
        self.held_active = set()

    def apply_hebbian_learning(self) -> None:
        learning_rate = self.config.learning_rate
        seen: set[tuple[int, int]] = set()
        for neuron_id in self.neurons:
            for neighbor_id in self.get_neighbors(neuron_id):
                edge = canonical_edge(neuron_id, neighbor_id)
                if edge in seen:
                    continue
                seen.add(edge)
                if self.neurons[edge[0]].is_active and self.neurons[edge[1]].is_active:
                    self.edges[edge] += learning_rate

    def apply_synaptic_decay(self) -> None:
        if not self.config.use_decay:
            return
        decay_rate = self.config.decay_rate
        for edge in self.edges:
            a_id, b_id = edge
            if not (self.neurons[a_id].is_active and self.neurons[b_id].is_active):
                self.edges[edge] -= decay_rate

    def enforce_weight_bounds(self) -> None:
        for edge in self.edges:
            self.edges[edge] = max(0.0, min(1.0, self.edges[edge]))

    def simulation_step(self) -> None:
        self.update_activations()
        self.apply_hebbian_learning()
        self.apply_synaptic_decay()
        self.enforce_weight_bounds()

    def activation_step(self) -> None:
        """Spread activation only; no learning or decay (post-training test)."""
        self.update_activations()

    def clone_weights(self) -> dict[tuple[int, int], float]:
        return deepcopy(self.edges)

    def edge_count(self) -> int:
        return len(self.edges)

    def iter_edges(self) -> Iterator[tuple[tuple[int, int], float]]:
        yield from self.edges.items()

    def validate_invariants(self) -> list[str]:
        violations: list[str] = []
        expected_neurons = self.config.grid_size ** 2
        if len(self.neurons) != expected_neurons:
            violations.append(
                f"Network size changed: expected {expected_neurons}, got {len(self.neurons)}"
            )
        if set(self.edges.keys()) != set(self.initial_edge_ids):
            violations.append("Network topology changed during simulation.")
        for edge, weight in self.edges.items():
            if not (0.0 <= weight <= 1.0):
                violations.append(f"Weight out of bounds on edge {edge}: {weight}")
            if math.isnan(weight) or math.isinf(weight):
                violations.append(f"Invalid weight on edge {edge}: {weight}")
        for neuron in self.neurons.values():
            if not isinstance(neuron.is_active, bool):
                violations.append(
                    f"Neuron {neuron.neuron_id} activation is not binary: {neuron.is_active!r}"
                )
        return violations


class Trainer:
    def __init__(self, network: Network, config: SimulationConfig) -> None:
        self.network = network
        self.config = config

    def run_training(self) -> Network:
        for _ in range(self.config.training_trials):
            self._run_single_trial()
        return self.network

    def _run_single_trial(self) -> None:
        self.network.reset_all_activations()
        seed_neurons = [self.config.center_neuron_id, self.config.upper_neighbor_id]
        self.network.set_held_active(seed_neurons)
        self.network.apply_external_activation(seed_neurons)
        for _ in range(self.config.spreading_steps):
            self.network.simulation_step()
        self.network.clear_held_active()

    def get_trained_pathway_edges(self) -> list[tuple[int, int]]:
        return [canonical_edge(self.config.center_neuron_id, self.config.upper_neighbor_id)]


class ActivationTest:
    def measure_activation_spread(
        self, network: Network, config: SimulationConfig, seed_neuron_id: int | None = None
    ) -> int:
        if seed_neuron_id is None:
            seed_neuron_id = config.center_neuron_id
        network.reset_all_activations()
        network.set_held_active([seed_neuron_id])
        network.apply_external_activation([seed_neuron_id])
        for _ in range(config.post_training_spreading_steps):
            network.activation_step()
        active_count = len(self.get_active_neuron_ids(network))
        network.clear_held_active()
        return active_count

    def get_active_neuron_ids(self, network: Network) -> list[int]:
        return [nid for nid, neuron in network.neurons.items() if neuron.is_active]


def create_network(config: SimulationConfig) -> Network:
    return Network(config)


def run_condition(config: SimulationConfig) -> dict:
    network = create_network(config)
    trainer = Trainer(network, config)
    trained_network = trainer.run_training()
    return {
        "network": trained_network,
        "config": config,
        "pathway_edges": trainer.get_trained_pathway_edges(),
    }
