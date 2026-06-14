# Methodology

## Problem formulation

The prototype studies adaptive routing for recommender-system inference under heterogeneous accelerator constraints. Each request window is represented by graph and system features. The policy selects one action from a finite action space:

```text
action = (accelerator, micro_batch_size)
```

where the accelerator is one of CPU, GPU, or NPU, and the micro-batch size is one of 1, 4, 8, 16, or 32.

## Synthetic workload design

The synthetic generator creates workload windows with features that are common in recommender inference:

- query-per-second traffic intensity
- number of embedding tables
- average pooling factor
- feature-interaction edge count
- candidate ranking count
- graph depth
- sparse feature ratio
- accelerator queue pressure
- memory pressure
- cross-device transfer cost
- SLA threshold in milliseconds

The generator includes burstiness, periodic traffic variation, queue pressure, and memory-transfer sensitivity. This creates a controlled but non-trivial environment for evaluating adaptive routing.

## Objective function

For each action, the simulator estimates:

- latency
- energy
- SLA violation
- combined objective

The combined objective is:

```text
objective = latency + 0.035 * energy + 30.0 * SLA_violation
```

This objective emphasizes low latency while also penalizing energy use and hard SLA violations.

## Baselines

### Static GPU batch-8 baseline

The static baseline always chooses GPU with batch size 8. It represents a simple default serving configuration.

### Queue-aware heuristic baseline

The heuristic baseline uses queue levels, memory pressure, transfer cost, QPS, and SLA threshold to select an accelerator and batch size. It is more adaptive than the static baseline but does not learn from full graph/workload patterns.

## Improved method

The improved method is a graph-aware routing model. It trains a random forest classifier to predict the minimum-objective action for each workload window. The model uses graph-derived and system-derived features, including interaction edges, graph depth, memory pressure, transfer cost, and accelerator queues.

The method is intentionally lightweight. It avoids heavy deep learning frameworks so that the entire experiment runs quickly on a normal laptop.

## Evaluation protocol

1. Generate a synthetic workload dataset.
2. Enumerate all candidate actions for each row.
3. Label the best action using the transparent simulator.
4. Split the data into train and test sets.
5. Train the graph-aware router on the training set.
6. Evaluate all policies on the same held-out test set.
7. Report latency, p95 latency, energy, SLA violation rate, objective score, and action-match accuracy.

## Reproducibility

The generator and model use fixed random seeds. Running the experiment should produce stable results with minor differences only if library versions change.
