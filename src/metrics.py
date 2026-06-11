"""Post-training metric calculations."""

from __future__ import annotations

import statistics

from src.config import SimulationConfig
from src.model import ActivationTest, Network


def count_strong_connections(
    network: Network, threshold: float | None = None
) -> int:
    if threshold is None:
        threshold = network.config.strong_connection_threshold
    return sum(1 for _, weight in network.iter_edges() if weight >= threshold)


def mean_connection_weight(network: Network) -> float:
    weights = [weight for _, weight in network.iter_edges()]
    return statistics.mean(weights)


def activation_spread_count(network: Network, config: SimulationConfig) -> int:
    return ActivationTest().measure_activation_spread(network, config)


def pathway_edge_weights(network: Network) -> dict[str, float]:
    config = network.config
    center_id = config.center_neuron_id
    upper_id = config.upper_neighbor_id
    pathway: dict[str, float] = {
        "center_upper": network.get_weight(center_id, upper_id),
    }
    for neighbor_id in network.get_neighbors(upper_id):
        key = f"upper_neighbor_{neighbor_id}"
        pathway[key] = network.get_weight(upper_id, neighbor_id)
    for neighbor_id in network.get_neighbors(center_id):
        if neighbor_id == upper_id:
            continue
        key = f"center_neighbor_{neighbor_id}"
        pathway[key] = network.get_weight(center_id, neighbor_id)
    return pathway


def compute_all_metrics(network: Network, config: SimulationConfig) -> dict:
    weights = [weight for _, weight in network.iter_edges()]
    pathway = pathway_edge_weights(network)
    trained_pathway_weight = pathway["center_upper"]
    all_weights_sorted = sorted(weights, reverse=True)
    top_tier_cutoff = all_weights_sorted[min(4, len(all_weights_sorted) - 1)]

    return {
        "strong_connection_count": count_strong_connections(network),
        "mean_weight": mean_connection_weight(network),
        "activation_spread": activation_spread_count(network, config),
        "max_weight": max(weights),
        "min_weight": min(weights),
        "weight_std": statistics.pstdev(weights) if len(weights) > 1 else 0.0,
        "trained_pathway_weight": trained_pathway_weight,
        "trained_pathway_among_strongest": trained_pathway_weight >= top_tier_cutoff,
        "pathway_edge_weights": pathway,
    }


def compare_conditions(metrics_a: dict, metrics_b: dict) -> dict:
    return {
        "strong_connection_delta": (
            metrics_a["strong_connection_count"] - metrics_b["strong_connection_count"]
        ),
        "mean_weight_delta": metrics_a["mean_weight"] - metrics_b["mean_weight"],
        "activation_spread_delta": (
            metrics_a["activation_spread"] - metrics_b["activation_spread"]
        ),
    }


def edge_weights_snapshot(network: Network) -> dict[str, float]:
    return {f"{edge[0]}-{edge[1]}": weight for edge, weight in network.iter_edges()}
