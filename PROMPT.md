# ABM Project Planning Prompt

I am building an agent-based model for a Computational Lab Skills final project on spreading activation among neurons.

The model will represent neurons as agents connected in a fixed network and will examine how synaptic decay affects the formation and retention of learned pathways. The simulation should remain simple enough to explain, verify, and reproduce.

## Project goal

Build a small, explainable, and verifiable agent-based model in which neurons are agents in a fixed network. The model should test how synaptic decay changes learned connection structure and spreading activation.

## Research question

How does synaptic decay affect the retention of learned pathways and the spread of activation in a network of neurons using Hebbian learning?

## Hypothesis

Networks with Hebbian learning and synaptic decay will develop fewer strong connections and more selective activation patterns than networks with Hebbian learning alone because unused connections weaken over time while repeatedly reinforced connections remain strong.

## Parameter contrast / conditions

Compare two conditions:

1. **Hebbian learning only**
   - Connections strengthen when connected neurons activate together.
   - Connections do not decay.

2. **Hebbian learning + synaptic decay**
   - Connections strengthen when connected neurons activate together.
   - Connections that are not reinforced gradually weaken over time.

All other parameters should be held constant and remain identical across conditions.

## Model assumptions

- Agents are neurons.
- Neurons are arranged in a fixed 5 × 5 grid network.
- Each neuron is connected to its four orthogonal neighbors (up, down, left, right).
- Network structure remains fixed throughout the simulation.
- Each neuron has a binary activation state (active or inactive).
- Each connection has a weight representing learned association strength.
- Connection weights are bounded between 0 and 1.
- Activation spreads through weighted connections.
- Learning occurs through repeated co-activation of connected neurons.
- Learning changes connection weights but never changes network topology.

## Default Parameters

These values should remain fixed across conditions.

- Grid size: 5 × 5 neurons
- Initial connection weights: randomly initialized between 0.15 and 0.25 using a fixed random seed
- Learning rate: 0.05
- Decay rate: 0.01
- Activation threshold: 0.50
- Training trials: 100
- Activation-spreading steps per trial: 5
- Random seed: fixed for reproducibility

## Training Procedure

At the beginning of each training trial:

1. Activate the center neuron.
2. Activate the neuron directly above the center neuron.
3. Allow activation to spread through the network for a fixed number of simulation steps.
4. Apply Hebbian learning.
5. Apply synaptic decay (Condition 2 only).
6. Enforce weight bounds.
7. Repeat for 100 training trials.

The center neuron and upper neighbor are externally activated at the start of every trial to ensure repeated co-activation and allow Hebbian learning to occur.

The repeated co-activation of the center neuron and its upper neighbor creates a specific pathway that the network can learn.

## Update Rules

At each simulation step:

1. Compute incoming activation for every neuron.
2. Activate neurons whose incoming activation exceeds threshold.
3. Apply Hebbian learning to co-active connected neurons.
4. Apply synaptic decay (Condition 2 only).
5. Enforce weight bounds.

## Activation Rule

For each neuron:

Incoming activation is computed as the sum of weighted input from active neighboring neurons.

A neuron becomes active if:

incoming_activation >= activation_threshold

Otherwise the neuron remains inactive.

Activation states must remain binary.

## Learning Rule (Hebbian Learning)

If two connected neurons are active during the same simulation step:

weight = weight + learning_rate

Weights may not exceed 1.0.

This implements the principle:

"Neurons that fire together wire together."

## Decay Rule

Only used in Condition 2.

Connections that are not reinforced during a simulation step weaken according to:

weight = weight - decay_rate

Weights may not fall below 0.0.

## Nontrivial Design Decision

The model uses an activation threshold. 

Activation does not automatically spread through all connections. A neuron only activates when weighted input from active neighbors meets or exceeds the activation threshold. 

This means learning must strengthen specific pathways before widespread activation can occur, making learned connection strength functionally important to network behavior.

## Measurements

After training is complete, compute summary metrics for each condition:

1. **Number of strong connections**
   - Define a strong connection as weight >= 0.7.
   - Count the number of strong connections at the end of training.

2. **Mean Weight of All Connections**
    - Compute the average weight across all connections in the network.
    - This provides a measure of overall network strength and sparsity.

3. **Activation spread after training**
    After training:
   - Activate the center neuron.
   - Measure how many neurons become active.

This estimates how broadly activation propagates through the learned network.

## Expected qualitative behavior

Hebbian Learning Only:

- Many connections gradually strengthen.
- Strong connections accumulate throughout the network.
- Average network weight increases.
- Activation spreads broadly.

Hebbian Learning + Synaptic Decay:
- Frequently reinforced pathways remain strong.
- Weakly used pathways gradually disappear.
- Fewer strong connections survive.
- Average network weight is lower.
- Activation spread is more selective and constrained.
- Learned structure becomes sparser.

## Verification strategy

The project must include simulation-specific verification checks:

1. **Invariant checks** 
Verify that:
   - All weights remain between 0 and 1.
   - Network size remains constant.
   - Network structure remains fixed.
   - Activation states remain binary.
   - Connection weights never become NaN or infinite.

2. **Deterministic seed check**
Verify that:
   - Running the simulation twice with the same random seed produces identical results.

3. **Edge-case checks**
Verify that:
   - learning_rate = 0 prevents weight growth.
   - decay_rate = 0 makes the decay condition equivalent to Hebbian-only learning.
   - Extremely high activation thresholds prevent activation spread.
   - Extremely low activation thresholds increase activation spread.

4. **Ablation check**
Remove decay and confirm that:
   - The model reproduces the Hebbian-only condition.
   - More strong connections are retained.
   - Activation spread becomes broader.

5. **Sensitivity check**
Run multiple random seeds and verify that:
   - The qualitative pattern remains consistent.
   - Hebbian + decay condition generally produces fewer strong connections than the Hebbian-only condition across seeds.
   - The trained pathway remains among the strongest pathways in both conditions.

## Coding constraints

- Keep the model small enough to explain and verify.
- Use multiple files.
- Include a `run_simulation.py` script that runs the full simulation reproducibly.
- Save outputs to a `results/` folder.
- Save summary metrics for both conditions to the results/ folder.
- Make the final project runnable with:

```bash
python run_simulation.py
```

