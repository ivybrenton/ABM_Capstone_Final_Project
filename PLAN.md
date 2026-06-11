# ABM Project Implementation Plan

## 1. Overview

Build a small, reproducible agent-based model (ABM) of a 5×5 neuron grid to test how synaptic decay affects learned pathway retention and spreading activation under Hebbian learning.

**Research question:** How does synaptic decay affect the retention of learned pathways and the spread of activation in a network of neurons using Hebbian learning?

**Hypothesis:** Networks with Hebbian learning and synaptic decay will develop fewer strong connections and more selective activation patterns than Hebbian-only networks, because unused connections weaken while repeatedly reinforced connections remain strong.

**Deliverable:** A multi-file Python project runnable via:

```bash
python run_simulation.py
```

---

## 2. File Structure

```
abm-project/
├── PROMPT.md
├── SKILL.md
├── PLAN.md
├── run_simulation.py          # Entry point: runs conditions, verification, saves results
├── requirements.txt           # Optional; stdlib-only is acceptable
├── src/
│   ├── __init__.py
│   ├── config.py              # Default parameters and condition definitions
│   ├── model.py               # Network, neurons, simulation step logic
│   └── metrics.py             # Post-training metric computation
├── tests/
│   ├── __init__.py
│   ├── test_invariants.py     # Weight bounds, topology, binary activation, etc.
│   ├── test_reproducibility.py
│   ├── test_edge_cases.py
│   ├── test_ablation.py
│   └── test_sensitivity.py
└── results/                   # Generated at runtime (gitignored or empty placeholder)
    ├── summary_metrics.json
    ├── summary_metrics.csv
    ├── condition_hebbian_only.json
    ├── condition_hebbian_decay.json
    ├── verification_report.json
    └── run_log.txt
```

### File responsibilities

| File | Responsibility |
|------|----------------|
| `src/config.py` | Centralize all default parameters; define condition flags |
| `src/model.py` | Network topology, activation, learning, decay, training loop |
| `src/metrics.py` | Strong connection count, mean weight, activation spread |
| `run_simulation.py` | Orchestrate both conditions, run checks, write `results/` |
| `tests/` | Automated verification per PROMPT.md and SKILL.md |

---

## 3. Configuration and Constants

### `src/config.py`

Define a `SimulationConfig` dataclass (or named tuple) holding all fixed parameters:

| Parameter | Default | Notes |
|-----------|---------|-------|
| `grid_size` | 5 | 5×5 grid |
| `learning_rate` | 0.05 | Hebbian increment |
| `decay_rate` | 0.01 | Condition 2 only |
| `activation_threshold` | 0.50 | Binary activation cutoff |
| `training_trials` | 100 | Trials per condition |
| `spreading_steps` | 5 | Steps per training trial |
| `random_seed` | 42 (or specified) | Reproducibility |
| `initial_weight_min` | 0.15 | Weight initialization lower bound |
| `initial_weight_max` | 0.25 | Weight initialization upper bound |
| `strong_connection_threshold` | 0.70 | Per SKILL.md |
| `post_training_spreading_steps` | 5 | Design decision; match training unless tuned |
| `use_decay` | bool | `False` = Condition 1, `True` = Condition 2 |

Also define:

- `Condition` enum or named constants: `HEBBIAN_ONLY`, `HEBBIAN_DECAY`
- Helper: `config_for_condition(condition) -> SimulationConfig` — identical params except `use_decay`

**Grid indexing convention (document explicitly):**

- Use 0-based `(row, col)` with `row=0` at top.
- Center neuron: `(2, 2)`.
- Trained upper neighbor: `(1, 2)`.
- Flat index helper: `neuron_id = row * grid_size + col`.

---

## 4. Classes and Functions

### 4.1 `src/model.py`

#### Class: `Neuron`

Represents a single agent.

**Attributes:**
- `neuron_id: int`
- `row: int`
- `col: int`
- `is_active: bool` — binary only

**Methods:**
- `reset_activation() -> None`
- `set_active(active: bool) -> None`

No continuous activation values; `is_active` is strictly `True` or `False`.

---

#### Class: `Network`

Represents the fixed 5×5 topology and mutable connection weights.

**Attributes:**
- `config: SimulationConfig`
- `neurons: dict[int, Neuron]` — keyed by `neuron_id`
- `edges: dict[tuple[int, int], float]` — undirected edges stored as `(min_id, max_id) -> weight`
- `initial_edge_ids: frozenset[tuple[int, int]]` — immutable record of topology for invariant checks

**Methods:**

| Method | Purpose |
|--------|---------|
| `__init__(config)` | Build grid, neighbors, initialize weights from seed |
| `_build_topology()` | Create neurons and orthogonal neighbor edges |
| `_initialize_weights(rng)` | Random weights in [0.15, 0.25] |
| `get_neighbors(neuron_id) -> list[int]` | Orthogonal neighbors only |
| `get_weight(id_a, id_b) -> float` | Lookup canonical edge weight |
| `set_weight(id_a, id_b, weight) -> None` | Update edge; never add/remove edges |
| `reset_all_activations() -> None` | All neurons inactive |
| `apply_external_activation(neuron_ids) -> None` | Force specified neurons active |
| `compute_incoming_activation(neuron_id) -> float` | Sum of weights from active neighbors |
| `update_activations() -> None` | Synchronous binary update from incoming sums |
| `apply_hebbian_learning() -> None` | Reinforce co-active connected pairs |
| `apply_synaptic_decay() -> None` | Weaken non-reinforced edges (Condition 2) |
| `enforce_weight_bounds() -> None` | Clip all weights to [0.0, 1.0] |
| `simulation_step() -> None` | One full step: activate → learn → decay → bounds |
| `clone_weights() -> dict` | Deep copy for reproducibility checks |
| `edge_count() -> int` | For invariant checks |
| `validate_invariants() -> list[str]` | Return list of violations (empty if OK) |

**Topology rules:**
- Interior neurons: 4 neighbors.
- Edge neurons: 3 neighbors.
- Corner neurons: 2 neighbors.
- Total undirected edges in 5×5 grid: 40 (20 horizontal + 20 vertical).
- Edges never created or deleted after initialization.

---

#### Class: `Trainer`

Runs the training procedure for one condition.

**Attributes:**
- `network: Network`
- `config: SimulationConfig`

**Methods:**

| Method | Purpose |
|--------|---------|
| `run_training() -> Network` | Execute all 100 trials; return trained network |
| `_run_single_trial() -> None` | One trial: external activation → spreading → learning |
| `get_trained_pathway_edges() -> list[tuple]` | Edges on center ↔ upper-neighbor pathway |

**Single trial flow (`_run_single_trial`):**
1. Reset all activations.
2. Externally activate center `(2,2)` and upper neighbor `(1,2)`.
3. Repeat `spreading_steps` times: call `network.simulation_step()`.
4. (Learning/decay/bounds occur inside each step per PROMPT update rules.)

**Note on decay semantics:** During each simulation step, an edge is "reinforced" if both endpoint neurons are active after the activation update. All edges not reinforced in that step receive `weight -= decay_rate` (Condition 2 only).

---

#### Class: `ActivationTest`

Post-training activation spread measurement.

**Methods:**

| Method | Purpose |
|--------|---------|
| `measure_activation_spread(network, seed_neuron_id) -> int` | Activate seed, run spreading steps, count active neurons |
| `get_active_neuron_ids(network) -> list[int]` | Snapshot of active set |

**Post-training test flow:**
1. Reset all activations.
2. Externally activate center neuron only.
3. Run `post_training_spreading_steps` simulation steps (activation only; no learning/decay during test — document this design choice).
4. Return count of active neurons.

---

#### Factory helpers (module-level functions)

```python
def create_network(config: SimulationConfig) -> Network
def run_condition(config: SimulationConfig) -> dict  # returns trained network + raw state
```

---

### 4.2 `src/metrics.py`

#### Functions

| Function | Input | Output | Definition |
|----------|-------|--------|------------|
| `count_strong_connections(network, threshold=0.7) -> int` | Trained network | int | Edges with `weight >= 0.7` |
| `mean_connection_weight(network) -> float` | Trained network | float | Mean over all edges |
| `activation_spread_count(network, config) -> int` | Trained network | int | Delegates to `ActivationTest` |
| `pathway_edge_weights(network) -> dict` | Trained network | dict | Weights on center–upper and adjacent pathway edges |
| `compute_all_metrics(network, config) -> dict` | Trained network | dict | Aggregates all three primary metrics |
| `compare_conditions(metrics_a, metrics_b) -> dict` | Two metric dicts | dict | Deltas for reporting |

**Primary metrics (per condition):**
1. `strong_connection_count`
2. `mean_weight`
3. `activation_spread`

**Optional secondary metrics (for sensitivity/reporting):**
- `max_weight`
- `min_weight`
- `trained_pathway_mean_weight`
- `weight_std`

---

### 4.3 `run_simulation.py`

See Section 7 for full responsibilities.

---

## 5. Simulation Flow

### 5.1 High-level pipeline

```
run_simulation.py
    │
    ├─► Load default config / seeds
    │
    ├─► Condition 1: Hebbian only (use_decay=False)
    │       ├─► Create network (same seed → same initial weights)
    │       ├─► Train 100 trials
    │       ├─► Compute metrics
    │       └─► Save condition results
    │
    ├─► Condition 2: Hebbian + decay (use_decay=True)
    │       ├─► Create network (same seed → same initial weights)
    │       ├─► Train 100 trials
    │       ├─► Compute metrics
    │       └─► Save condition results
    │
    ├─► Run verification checks (tests/)
    │
    └─► Save summary + verification report to results/
```

Both conditions must start from **identical initial weights** (same random seed, same initialization routine).

---

### 5.2 Single simulation step (within training)

For each of `spreading_steps` per trial:

```
Step N:
  1. For each neuron: compute incoming_activation from currently active neighbors
  2. Synchronously update is_active:
       is_active = (incoming_activation >= activation_threshold)
       OR keep externally forced neurons active?
       → Design decision: external activation applies only at trial start;
         forced neurons are active before step 1 and participate in spreading/learning
  3. Hebbian learning:
       for each edge (a,b):
         if neuron_a.is_active and neuron_b.is_active:
           weight += learning_rate
  4. Synaptic decay (if use_decay):
       for each edge (a,b):
         if NOT (neuron_a.is_active and neuron_b.is_active):
           weight -= decay_rate
  5. Enforce bounds: clip weight to [0.0, 1.0]
```

**Synchronization rule:** Activation updates must be synchronous — compute all incoming activations from the prior step's state, then apply all activation changes together. This prevents order-dependent artifacts.

---

### 5.3 Training trial loop

```
for trial in 1..100:
    reset all activations
    activate center (2,2) and upper neighbor (1,2)
    for step in 1..5:
        simulation_step()
```

---

### 5.4 Post-training evaluation

```
reset all activations
activate center (2,2) only
for step in 1..post_training_spreading_steps:
    run activation-only step (no learning, no decay)
count active neurons → activation_spread metric
```

---

### 5.5 Expected qualitative outcomes

| Metric | Hebbian only | Hebbian + decay |
|--------|--------------|-----------------|
| Strong connections | Higher | Lower |
| Mean weight | Higher | Lower |
| Activation spread | Broader | More selective |
| Trained pathway | Among strongest | Among strongest |

---

## 6. Metrics

### 6.1 Primary metrics (saved per condition)

| Metric | Formula / rule | Purpose |
|--------|----------------|---------|
| Strong connection count | `# edges where weight >= 0.7` | Learned structure density |
| Mean connection weight | `mean(all edge weights)` | Overall network strength/sparsity |
| Activation spread | `# active neurons after post-training test` | Functional propagation breadth |

### 6.2 Summary comparison outputs

Save a combined summary including:

```json
{
  "seed": 42,
  "conditions": {
    "hebbian_only": { ...metrics... },
    "hebbian_decay": { ...metrics... }
  },
  "comparison": {
    "strong_connection_delta": ...,
    "mean_weight_delta": ...,
    "activation_spread_delta": ...
  }
}
```

### 6.3 Pathway-specific diagnostics (optional but recommended)

Track weights on:
- Center ↔ upper neighbor (direct trained edge)
- Adjacent edges along likely spread paths (e.g., upper neighbor ↔ its neighbors)

Used to confirm: "trained pathway remains among the strongest pathways in both conditions."

---

## 7. `run_simulation.py` Responsibilities

`run_simulation.py` is the single entry point. It must:

### 7.1 Setup
- Import config, model, metrics, and test modules.
- Ensure `results/` directory exists (create if missing).
- Set fixed random seed(s) for reproducibility.
- Log run timestamp and parameter values.

### 7.2 Run both conditions
- Build `SimulationConfig` for Condition 1 (`use_decay=False`).
- Build `SimulationConfig` for Condition 2 (`use_decay=True`).
- For each condition:
  - Instantiate a fresh `Network` with the **same** initial seed.
  - Run `Trainer.run_training()`.
  - Compute metrics via `compute_all_metrics()`.
  - Save per-condition JSON to `results/`.

### 7.3 Save outputs to `results/`
- `results/summary_metrics.json` — both conditions + comparison.
- `results/summary_metrics.csv` — flat table for easy inspection.
- `results/condition_hebbian_only.json` — full metrics + final weight snapshot (optional).
- `results/condition_hebbian_decay.json` — same for Condition 2.
- `results/verification_report.json` — pass/fail for each check.
- `results/run_log.txt` — human-readable run summary.

### 7.4 Run verification checks
- Invoke all test modules (or a consolidated `run_all_verifications()` function).
- Capture pass/fail and messages.
- Exit with non-zero code if critical checks fail (optional but recommended).

### 7.5 Print summary
- Print condition metrics to stdout.
- Print verification status.
- Print paths to saved result files.

### 7.6 Reproducibility contract
- Same seed → identical metrics across runs.
- Document seed in all output files.

---

## 8. Verification Tests

All tests live under `tests/`. Can be run via `python -m pytest tests/` or invoked from `run_simulation.py`.

### 8.1 `test_invariants.py` — Invariant checks

Run during/after simulation and assert:

| Check | Assertion |
|-------|-----------|
| Weight bounds | All weights in [0.0, 1.0] |
| Network size | 25 neurons always |
| Topology fixed | `edges.keys() == initial_edge_ids` |
| Binary activation | All `is_active` are bool True/False |
| No invalid values | No NaN or inf in weights |

**Functions:**
- `test_weights_within_bounds(network)`
- `test_network_size_constant(network)`
- `test_topology_unchanged(network)`
- `test_activation_binary(network)`
- `test_no_nan_or_inf(network)`

Run after every training trial or at minimum after full training.

---

### 8.2 `test_reproducibility.py` — Deterministic seed check

| Check | Method |
|-------|--------|
| Same seed → same results | Run simulation twice; assert identical final weights and metrics |

**Functions:**
- `test_identical_results_same_seed()`
- `test_different_seeds_may_differ()` (optional sanity check)

---

### 8.3 `test_edge_cases.py` — Edge-case checks

| Scenario | Expected behavior |
|----------|-------------------|
| `learning_rate = 0` | Weights unchanged by learning |
| `decay_rate = 0` in decay condition | Equivalent to Hebbian-only |
| Very high threshold (e.g., 0.99) | Minimal/no activation spread |
| Very low threshold (e.g., 0.01) | Broad activation spread |

**Functions:**
- `test_zero_learning_rate_prevents_growth()`
- `test_zero_decay_rate_equivalent_to_hebbian_only()`
- `test_high_threshold_limits_spread()`
- `test_low_threshold_increases_spread()`

---

### 8.4 `test_ablation.py` — Ablation check

| Check | Expected |
|-------|----------|
| Decay disabled | Reproduces Hebbian-only behavior |
| More strong connections without decay | Hebbian-only ≥ Hebbian+decay |
| Broader spread without decay | Hebbian-only spread ≥ decay spread |

**Functions:**
- `test_ablation_decay_off_matches_hebbian_only()`
- `test_ablation_more_strong_connections_without_decay()`
- `test_ablation_broader_activation_without_decay()`

---

### 8.5 `test_sensitivity.py` — Sensitivity check

Run across multiple seeds (e.g., `[42, 123, 456, 789, 1011]`):

| Check | Expected pattern |
|-------|------------------|
| Qualitative consistency | Decay condition has fewer strong connections in most/all seeds |
| Pathway strength | Trained pathway edges in top tier of weights for both conditions |

**Functions:**
- `test_decay_produces_fewer_strong_connections_across_seeds()`
- `test_trained_pathway_among_strongest_across_seeds()`

Use majority rule (e.g., 4/5 seeds) rather than requiring 100% to avoid brittle tests.

---

## 9. Outputs Saved to `results/`

### 9.1 `summary_metrics.json`

```json
{
  "run_metadata": {
    "timestamp": "...",
    "random_seed": 42,
    "parameters": { ... }
  },
  "hebbian_only": {
    "strong_connection_count": 0,
    "mean_weight": 0.0,
    "activation_spread": 0
  },
  "hebbian_decay": {
    "strong_connection_count": 0,
    "mean_weight": 0.0,
    "activation_spread": 0
  },
  "comparison": {
    "strong_connection_delta": 0,
    "mean_weight_delta": 0.0,
    "activation_spread_delta": 0
  }
}
```

### 9.2 `summary_metrics.csv`

| condition | strong_connections | mean_weight | activation_spread |
|-----------|-------------------|-------------|-------------------|
| hebbian_only | ... | ... | ... |
| hebbian_decay | ... | ... | ... |

### 9.3 Per-condition detail files

Include final edge weights (or summary statistics) for inspection and debugging.

### 9.4 `verification_report.json`

```json
{
  "invariants": "PASS",
  "reproducibility": "PASS",
  "edge_cases": "PASS",
  "ablation": "PASS",
  "sensitivity": "PASS",
  "failures": []
}
```

### 9.5 `run_log.txt`

Human-readable summary: parameters, metrics, verification status, file paths.

---

## 10. Design Decisions to Document in Code

These are not specified in PROMPT.md but must be chosen and documented:

| Decision | Recommended choice |
|----------|-------------------|
| Grid indexing | 0-based; center = (2,2); upper = (1,2) |
| Edge storage | Undirected canonical `(min_id, max_id)` |
| Activation update | Synchronous across all neurons |
| Decay target | Edges not co-active in the same step |
| Post-training test | Activation-only steps; no learning/decay |
| Post-training steps | 5 (match training) |
| External activation | Applied at trial start only; not re-forced each step |
| Weight init | Same seed produces identical weights across conditions |
| Test runner | `pytest` preferred; fallback to manual runner in `run_simulation.py` |

---

## 11. Common Failure Modes to Guard Against

(from SKILL.md — build explicit checks or code comments)

1. Decay applied in both conditions — gate on `config.use_decay`.
2. Weight bounds violated — always call `enforce_weight_bounds()` after learn/decay.
3. Continuous activation — use bool only; never store float activation state.
4. Topology mutation — edges dict keys must never change after init.
5. Learning never occurs — verify center + upper co-activate at trial start; log pathway weights during development.
6. Random seed ignored — pass `rng` explicitly; seed numpy/random at network creation.
7. Strong connection threshold inconsistent — use `0.7` from config everywhere.

---

## 12. Implementation Order

1. **`src/config.py`** — parameters and condition helpers.
2. **`src/model.py`** — `Neuron`, `Network` topology and weight init.
3. **`src/model.py`** — activation, Hebbian learning, decay, bounds, `simulation_step`.
4. **`src/model.py`** — `Trainer` and training loop.
5. **`src/metrics.py`** — all metric functions.
6. **`tests/test_invariants.py`** — invariant checks first.
7. **`tests/test_reproducibility.py`** and **`test_edge_cases.py`**.
8. **`run_simulation.py`** — wire conditions and save results.
9. **`tests/test_ablation.py`** and **`test_sensitivity.py`**.
10. **End-to-end run** — confirm qualitative pattern matches hypothesis.

---

## 13. Success Criteria

The implementation is complete when:

- [ ] `python run_simulation.py` runs without error.
- [ ] Both conditions produce metrics saved to `results/`.
- [ ] All verification checks pass.
- [ ] Hebbian-only shows more strong connections, higher mean weight, and broader spread than Hebbian+decay (for default seed).
- [ ] Sensitivity check confirms qualitative pattern across multiple seeds.
- [ ] Trained pathway (center ↔ upper neighbor) is among the strongest edges in both conditions.
- [ ] Results are reproducible with fixed seed.
