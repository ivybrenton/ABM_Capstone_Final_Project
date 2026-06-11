#!/usr/bin/env python3
"""Run the full ABM simulation, verification checks, and save results."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from src.config import Condition, SimulationConfig, config_for_condition
from src.metrics import (
    compare_conditions,
    compute_all_metrics,
    edge_weights_snapshot,
)
from src.model import run_condition

RESULTS_DIR = Path(__file__).parent / "results"
DEFAULT_SEED = 42


def ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def run_verification_checks() -> dict:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    test_modules = [
        "tests.test_invariants",
        "tests.test_reproducibility",
        "tests.test_edge_cases",
        "tests.test_ablation",
        "tests.test_sensitivity",
    ]
    failures: list[str] = []
    category_results: dict[str, str] = {}

    for module_name in test_modules:
        category = module_name.split(".")[-1].replace("test_", "")
        try:
            module = __import__(module_name, fromlist=["*"])
            suite.addTests(loader.loadTestsFromModule(module))
        except Exception as exc:
            category_results[category] = "FAIL"
            failures.append(f"{category}: failed to load tests ({exc})")

    runner = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w"))
    result = runner.run(suite)

    for test, traceback in result.failures + result.errors:
        test_name = test.id().split(".")[-1]
        category = test.id().split(".")[-2].replace("test_", "")
        category_results[category] = "FAIL"
        failures.append(f"{category}.{test_name}: {traceback.strip().splitlines()[-1]}")

    for module_name in test_modules:
        category = module_name.split(".")[-1].replace("test_", "")
        if category not in category_results:
            category_results[category] = "PASS"

    return {
        "invariants": category_results.get("invariants", "PASS"),
        "reproducibility": category_results.get("reproducibility", "PASS"),
        "edge_cases": category_results.get("edge_cases", "PASS"),
        "ablation": category_results.get("ablation", "PASS"),
        "sensitivity": category_results.get("sensitivity", "PASS"),
        "failures": failures,
        "all_passed": len(failures) == 0,
    }


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def save_summary_csv(path: Path, metrics_by_condition: dict[str, dict]) -> None:
    fieldnames = [
        "condition",
        "strong_connection_count",
        "mean_weight",
        "activation_spread",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for condition_name, metrics in metrics_by_condition.items():
            writer.writerow(
                {
                    "condition": condition_name,
                    "strong_connection_count": metrics["strong_connection_count"],
                    "mean_weight": f"{metrics['mean_weight']:.6f}",
                    "activation_spread": metrics["activation_spread"],
                }
            )


def build_condition_result(
    condition: Condition, seed: int
) -> tuple[dict, SimulationConfig]:
    config = config_for_condition(condition, seed=seed)
    result = run_condition(config)
    metrics = compute_all_metrics(result["network"], config)
    detail = {
        "condition": condition.value,
        "seed": seed,
        "metrics": metrics,
        "edge_weights": edge_weights_snapshot(result["network"]),
    }
    return detail, config


def main() -> int:
    ensure_results_dir()
    timestamp = datetime.now(timezone.utc).isoformat()
    seed = DEFAULT_SEED

    print("Running ABM neuron network simulation...")
    print(f"Random seed: {seed}\n")

    hebbian_detail, hebbian_config = build_condition_result(
        Condition.HEBBIAN_ONLY, seed
    )
    decay_detail, decay_config = build_condition_result(
        Condition.HEBBIAN_DECAY, seed
    )

    hebbian_metrics = hebbian_detail["metrics"]
    decay_metrics = decay_detail["metrics"]
    comparison = compare_conditions(hebbian_metrics, decay_metrics)

    summary = {
        "run_metadata": {
            "timestamp": timestamp,
            "random_seed": seed,
            "parameters": asdict(hebbian_config),
        },
        "hebbian_only": hebbian_metrics,
        "hebbian_decay": decay_metrics,
        "comparison": comparison,
    }

    save_json(RESULTS_DIR / "condition_hebbian_only.json", hebbian_detail)
    save_json(RESULTS_DIR / "condition_hebbian_decay.json", decay_detail)
    save_json(RESULTS_DIR / "summary_metrics.json", summary)
    save_summary_csv(
        RESULTS_DIR / "summary_metrics.csv",
        {
            "hebbian_only": hebbian_metrics,
            "hebbian_decay": decay_metrics,
        },
    )

    print("Condition metrics:")
    for name, metrics in [
        ("Hebbian only", hebbian_metrics),
        ("Hebbian + decay", decay_metrics),
    ]:
        print(f"  {name}:")
        print(f"    Strong connections: {metrics['strong_connection_count']}")
        print(f"    Mean weight:        {metrics['mean_weight']:.4f}")
        print(f"    Activation spread:  {metrics['activation_spread']}")
    print()
    print("Comparison (Hebbian only minus Hebbian + decay):")
    print(f"  Strong connections delta: {comparison['strong_connection_delta']}")
    print(f"  Mean weight delta:        {comparison['mean_weight_delta']:.4f}")
    print(f"  Activation spread delta:  {comparison['activation_spread_delta']}")
    print()

    print("Running verification checks...")
    verification = run_verification_checks()
    save_json(RESULTS_DIR / "verification_report.json", verification)

    log_lines = [
        "ABM Neuron Network Simulation Run Log",
        f"Timestamp (UTC): {timestamp}",
        f"Random seed: {seed}",
        "",
        "Parameters:",
        json.dumps(asdict(hebbian_config), indent=2),
        "",
        "Hebbian only metrics:",
        json.dumps(hebbian_metrics, indent=2),
        "",
        "Hebbian + decay metrics:",
        json.dumps(decay_metrics, indent=2),
        "",
        "Comparison:",
        json.dumps(comparison, indent=2),
        "",
        "Verification:",
        json.dumps(verification, indent=2),
        "",
        "Saved files:",
        f"  {RESULTS_DIR / 'summary_metrics.json'}",
        f"  {RESULTS_DIR / 'summary_metrics.csv'}",
        f"  {RESULTS_DIR / 'condition_hebbian_only.json'}",
        f"  {RESULTS_DIR / 'condition_hebbian_decay.json'}",
        f"  {RESULTS_DIR / 'verification_report.json'}",
    ]
    (RESULTS_DIR / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    for category in [
        "invariants",
        "reproducibility",
        "edge_cases",
        "ablation",
        "sensitivity",
    ]:
        status = verification[category]
        print(f"  {category}: {status}")

    if verification["failures"]:
        print("\nVerification failures:")
        for failure in verification["failures"]:
            print(f"  - {failure}")

    print("\nResults saved to:")
    print(f"  {RESULTS_DIR.resolve()}")

    return 0 if verification["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
