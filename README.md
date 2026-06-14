# CAGR-SLA-Aware Microbatch Router

## Project overview

This repository is a complete, lightweight research prototype for **SLA-aware cross-accelerator micro-batch routing in recommender-system inference**. It models a recommender inference service as a graph-shaped workload with embedding, feature interaction, graph depth, candidate-ranking, memory-pressure, and transfer-cost signals. The prototype compares a simple static GPU baseline against an improved graph-aware routing model that selects both an accelerator and a micro-batch size for each serving window.

The project is intentionally small enough to run on a laptop, while still containing the core components of a serious applied research prototype: synthetic data generation, preprocessing, baseline methods, an improved model, evaluation metrics, visualization, methodology documentation, limitations, and tests.

## Research problem

Modern recommender systems often run on heterogeneous infrastructure, including CPUs, GPUs, and specialized accelerators. A static routing rule can waste energy or violate latency service-level agreements when traffic, graph complexity, queue pressure, and memory-transfer costs shift over time.

This project studies one focused question:

> Can a graph-aware lightweight routing policy reduce latency, energy use, and SLA violations by jointly selecting the accelerator and micro-batch size for each recommender inference window?

## Why the topic matters

Efficient recommender inference is important for large digital platforms, cloud infrastructure, online commerce, public information systems, and AI-enabled services. Even small reductions in latency and energy consumption can matter at scale. The problem is also relevant to national-scale computing infrastructure because it addresses more efficient AI serving under resource constraints.

## Repository structure

```text
cagr_sla_aware_microbatch_router/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repository-url>
cd cagr_sla_aware_microbatch_router
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
python -m pytest tests
```

## Methodology summary

The prototype creates synthetic workload windows for recommender inference. Each window contains traffic intensity, embedding-table count, pooling factor, feature-interaction edges, candidate count, graph depth, sparsity, accelerator queue levels, memory pressure, transfer cost, and SLA target.

The action space contains combinations of:

- accelerator: `cpu`, `gpu`, `npu`
- micro-batch size: `1`, `4`, `8`, `16`, `32`

The experiment compares:

1. **Static GPU batch-8 baseline**: always routes to GPU with micro-batch size 8.
2. **Queue-aware heuristic baseline**: uses accelerator queue, memory pressure, transfer cost, and QPS rules.
3. **Graph-aware router**: a lightweight random forest model trained to imitate the minimum-objective action produced by a transparent synthetic simulator.

Evaluation metrics include:

- mean latency
- p95 latency
- mean energy units
- SLA violation rate
- total objective score
- oracle action match accuracy

## Example output

A typical run prints a table like:

```text
=== Policy comparison ===
              policy  mean_latency_ms  p95_latency_ms  mean_energy_units  sla_violation_rate  mean_objective
  graph_aware_router          ...             ...              ...               ...              ...
queue_aware_heuristic         ...             ...              ...               ...              ...
       static_gpu_b8          ...             ...              ...               ...              ...
```

The experiment also writes:

```text
outputs/synthetic_workload.csv
outputs/policy_summary.csv
outputs/feature_importance.csv
outputs/policy_comparison.png
outputs/feature_importance.png
```

## Limitations

This is a research prototype using synthetic data and a simplified simulator. It does not claim production deployment, measured accelerator performance, or integration with real serving systems. The objective function is transparent and reproducible, but it is not a substitute for benchmarking on real recommender workloads.

## Future work

Future extensions could include real serving traces, hardware-counter features, online contextual bandit learning, graph partitioning across multiple accelerators, real-time safety constraints, and deployment integration with model-serving frameworks.

## Disclaimer

This repository is a research prototype. It is designed to demonstrate a reproducible technical approach to a focused recommender-system inference optimization problem. It should not be interpreted as a production system or as evidence of real-world deployment.
