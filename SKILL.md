# Project Knowledge

## Critical Definitions

Strong connection: weight >= 0.70

Activation rule: incoming_activation >= activation_threshold

Activation states must remain binary.

Connection weights must remain within [0,1].

## File Responsibilities

run_simulation.py

- Runs both learning conditions.
- Runs verification checks.
- Saves outputs to the results/ directory.
- Uses fixed random seeds for reproducibility.

src/model.py

- Defines network structure.
- Implements activation spreading.
- Implements Hebbian learning.
- Implements synaptic decay.
- Enforces weight bounds.

src/metrics.py

- Computes strong connection count.
- Computes mean connection weight.
- Computes activation spread metrics.

tests/

- Contains invariant checks.
- Contains edge-case checks.
- Contains ablation checks.
- Contains reproducibility checks.

## Implementation Constraints

- Network topology is fixed and may never change.
- Learning modifies connection weights only.
- Neurons connect only to predefined orthogonal neighbors.
- Only Condition 2 uses synaptic decay.
- The trained pathway consists of the center neuron and the neuron directly above it.
- Results must be reproducible using specified random seeds.

## Required Verification Checks

Verify:

- weights remain within [0,1]
- activation states remain binary
- network size remains constant
- network topology remains fixed
- no NaN or infinite values occur

Run:

- deterministic seed check
- edge-case checks
- ablation check
- sensitivity check

## Common Failure Modes

- Decay is accidentally applied in both conditions.
- Weight bounds are violated.
- Activation values become continuous rather than binary.
- Network topology changes during learning.
- Learning never occurs because activation cannot propagate from the trained pathway.
- Random seeds are ignored, causing non-reproducible results.
- Strong connections are defined inconsistently with the project specification.

## Expected Qualitative Pattern

Hebbian learning only should generally produce:

more strong connections
higher mean connection weight
broader activation spread

Hebbian learning plus synaptic decay should generally produce:

fewer strong connections
lower mean connection weight
more selective activation spread

The trained pathway should remain among the strongest learned connections in both conditions.

Unexpected results should be investigated rather than automatically accepted.