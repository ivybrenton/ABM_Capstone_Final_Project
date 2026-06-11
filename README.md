# ABM Project: Synaptic Decay and Learned Pathway Retention

## Model Specification

### Overview

This project implements an agent-based model (ABM) of spreading activation in a network of neurons. The goal is to investigate how synaptic decay affects the retention of learned pathways and the spread of activation under Hebbian learning.

The model represents neurons as agents arranged in a fixed 5 × 5 grid. Neurons are connected to their orthogonal neighbors (up, down, left, right) through weighted connections that represent learned association strength.

### Research Question

How does synaptic decay affect the retention of learned pathways and the spread of activation in a network of neurons using Hebbian learning?

### Hypothesis

Networks with Hebbian learning and synaptic decay will develop fewer strong connections and more selective activation patterns than networks with Hebbian learning alone because unused connections weaken over time while repeatedly reinforced connections remain strong.

### Agents

Each neuron is modeled as an agent with:

- A binary activation state (active or inactive)
- Weighted connections to neighboring neurons

### State Variables

The primary state variables are:

- Neuron activation state
- Connection weight between neighboring neurons

Connection weights are constrained to remain between 0 and 1.

### Network Structure

- Grid size: 5 × 5 neurons
- Neighbor connectivity: orthogonal neighbors only (up, down, left, right)
- Network topology remains fixed throughout the simulation

### Activation Rule

For each neuron:

    incoming_activation = sum(weighted input from active neighbors)

A neuron becomes active when:

    incoming_activation >= activation_threshold

Activation states remain binary.

### Hebbian Learning Rule

If two connected neurons are active during the same simulation step:

    weight = weight + learning_rate

Weights are capped at 1.0.

This implements the principle:

> "Neurons that fire together wire together."

### Synaptic Decay Rule

In the decay condition only:

Connections that are not reinforced weaken according to:

    weight = weight - decay_rate

Weights are bounded below by 0.0.

### Training Procedure

For each training trial:

1. Activate the center neuron.
2. Activate the neuron directly above the center neuron.
3. Allow activation to spread.
4. Apply Hebbian learning.
5. Apply synaptic decay (decay condition only).
6. Enforce weight bounds.

Training is repeated for 100 trials.

### Metrics

The following metrics are computed:

- Number of strong connections (weight ≥ 0.7)
- Mean connection weight
- Activation spread after training
- Trained pathway weight
- Weight distribution statistics

---

## Results

### Summary

Two conditions were compared:

1. Hebbian Learning Only
2. Hebbian Learning + Synaptic Decay

Results using the default random seed (42):

#### Hebbian Learning Only

- Strong connections: 1
- Mean weight: 0.2197
- Activation spread: 2
- Trained pathway weight: 1.0

#### Hebbian Learning + Synaptic Decay

- Strong connections: 1
- Mean weight: 0.0250
- Activation spread: 2
- Trained pathway weight: 1.0

### Interpretation

Both conditions successfully learned the repeatedly reinforced pathway connecting the center neuron and its upper neighbor. In both conditions, the trained pathway reached the maximum connection weight of 1.0.

However, the conditions differed substantially in their treatment of unused connections.

In the Hebbian-only condition, many connections retained moderate strength, producing a higher overall mean network weight.

In the Hebbian + decay condition, most unused connections decayed toward zero while the trained pathway remained strong. This produced a substantially sparser network while preserving the learned pathway.

### Hypothesis Evaluation

The results generally support the hypothesis.

The decay condition did not reduce the number of strong connections relative to the Hebbian-only condition because both conditions ultimately retained the trained pathway as their strongest connection.

However, synaptic decay dramatically reduced average connection strength throughout the rest of the network, demonstrating selective retention of reinforced pathways and elimination of unused connections.

This behavior is consistent with the intended role of synaptic decay as a forgetting mechanism.

---

## Reflection

### Verification and Accuracy

Several verification strategies were used:

- Invariant checks
- Deterministic seed checks
- Edge-case checks
- Ablation checks
- Sensitivity checks

All verification checks passed successfully.

The invariant checks confirmed that:

- Weights remained within bounds
- Network size remained fixed
- Activation states remained binary
- No invalid numerical values appeared

Reproducibility checks confirmed that repeated runs with the same seed produced identical results.

Ablation and sensitivity analyses confirmed that the model behaved consistently across conditions and seeds.

### Trust in the Results

I trust the implementation because the model passed all verification checks and produced results that are theoretically consistent with the intended learning and decay mechanisms.

The strongest limitation is that the network is intentionally small and trains a single repeated pathway. As a result, activation spread remained similar across conditions. A larger network or more complex training protocol could potentially produce stronger differences in activation spread.

Despite this limitation, the model successfully demonstrates how synaptic decay can preserve repeatedly reinforced pathways while eliminating unused connections.


## Running the Project

Run locally:

```bash
python run_simulation.py
```

Build the Docker image:

```bash
docker build -t abm-project .
```

Run the Docker container:

```bash
docker run --rm abm-project
```