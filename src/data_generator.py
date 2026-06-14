"""Synthetic workload generator for recommender-system inference routing.

The generator creates request windows for a realistic but small research
prototype: each row represents a short serving interval with traffic,
request complexity, model graph structure, and accelerator health signals.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    n_windows: int = 1200
    random_state: int = 7
    output_path: str = "outputs/synthetic_workload.csv"


ACCELERATORS = ["cpu", "gpu", "npu"]
BATCH_SIZES = [1, 4, 8, 16, 32]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_workload(config: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate synthetic traffic and graph features.

    The fields are designed to mimic recommender inference pressure:
    high-cardinality embeddings, feature interaction depth, graph edges among
    operators, and shifting accelerator queue lengths.
    """
    rng = np.random.default_rng(config.random_state)
    t = np.arange(config.n_windows)

    daily_wave = 0.5 + 0.5 * np.sin(2 * np.pi * t / 288)
    burst = rng.binomial(1, 0.07, size=config.n_windows) * rng.uniform(0.7, 1.7, config.n_windows)
    qps = rng.poisson(180 + 260 * daily_wave + 130 * burst).astype(float)

    embedding_tables = rng.integers(8, 80, size=config.n_windows)
    avg_pooling = rng.uniform(4, 90, size=config.n_windows)
    interaction_edges = rng.integers(25, 360, size=config.n_windows)
    candidate_count = rng.integers(40, 600, size=config.n_windows)
    graph_depth = rng.integers(4, 22, size=config.n_windows)
    sparsity = rng.beta(2.2, 5.5, size=config.n_windows)

    cpu_queue = np.clip(rng.normal(0.35 + 0.0007 * qps, 0.12), 0, 1)
    gpu_queue = np.clip(rng.normal(0.25 + 0.0005 * qps + 0.15 * daily_wave, 0.13), 0, 1)
    npu_queue = np.clip(rng.normal(0.22 + 0.00045 * qps + 0.08 * burst, 0.11), 0, 1)

    # Non-stationary memory pressure and transfer sensitivity.
    memory_pressure = np.clip(
        0.12 + 0.004 * embedding_tables + 0.002 * avg_pooling + rng.normal(0, 0.08, config.n_windows),
        0,
        1,
    )
    transfer_cost = np.clip(
        0.08 + 0.0015 * interaction_edges + 0.2 * sparsity + rng.normal(0, 0.08, config.n_windows),
        0,
        1,
    )

    # SLA is tighter in high-QPS periods and looser during low traffic.
    sla_ms = np.clip(65 - 0.025 * qps + rng.normal(0, 4, config.n_windows), 25, 75)

    df = pd.DataFrame(
        {
            "window_id": t,
            "qps": qps,
            "embedding_tables": embedding_tables,
            "avg_pooling_factor": avg_pooling,
            "interaction_edges": interaction_edges,
            "candidate_count": candidate_count,
            "graph_depth": graph_depth,
            "sparsity": sparsity,
            "cpu_queue": cpu_queue,
            "gpu_queue": gpu_queue,
            "npu_queue": npu_queue,
            "memory_pressure": memory_pressure,
            "transfer_cost": transfer_cost,
            "sla_ms": sla_ms,
        }
    )
    return df


def estimate_outcome(row: pd.Series, accelerator: str, batch_size: int) -> dict[str, float]:
    """Deterministic simulation of latency, energy, and risk for an action.

    This is not a claimed production measurement. It is a transparent synthetic
    environment used to evaluate routing policies reproducibly.
    """
    accel_speed = {"cpu": 1.00, "gpu": 0.42, "npu": 0.35}[accelerator]
    accel_energy = {"cpu": 1.15, "gpu": 0.82, "npu": 0.64}[accelerator]
    queue = row[f"{accelerator}_queue"]

    graph_work = (
        0.06 * row.qps
        + 0.18 * row.embedding_tables
        + 0.025 * row.avg_pooling_factor
        + 0.045 * row.interaction_edges
        + 0.018 * row.candidate_count
        + 0.9 * row.graph_depth
    )
    batching_gain = np.log2(batch_size + 1) * (0.10 + 0.20 * (accelerator != "cpu"))
    batching_delay = 1.9 * batch_size * (1.0 + 0.7 * row.memory_pressure)

    transfer_penalty = row.transfer_cost * (7.0 if accelerator != "cpu" else 2.0)
    memory_penalty = row.memory_pressure * (10.0 if accelerator == "gpu" else 6.5 if accelerator == "npu" else 4.0)
    queue_penalty = 30.0 * queue

    latency = (graph_work * accel_speed) / (1.0 + batching_gain) + batching_delay + transfer_penalty + memory_penalty + queue_penalty
    energy = (graph_work * accel_energy) * (0.9 + 0.025 * batch_size) + 8 * queue + 4 * row.memory_pressure
    violation = float(latency > row.sla_ms)
    objective = latency + 0.035 * energy + 30.0 * violation
    return {"latency_ms": float(latency), "energy_units": float(energy), "sla_violation": violation, "objective": float(objective)}


def enumerate_action_space() -> pd.DataFrame:
    """Return all accelerator and micro-batch choices."""
    return pd.DataFrame(
        [{"accelerator": a, "batch_size": b} for a in ACCELERATORS for b in BATCH_SIZES]
    )


def label_best_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach oracle labels by evaluating every routing action."""
    actions = enumerate_action_space().to_dict("records")
    labels = []
    for _, row in df.iterrows():
        best = None
        for action in actions:
            out = estimate_outcome(row, action["accelerator"], int(action["batch_size"]))
            cand = {**action, **out}
            if best is None or cand["objective"] < best["objective"]:
                best = cand
        labels.append(best)
    labeled = df.copy()
    for key in ["accelerator", "batch_size", "latency_ms", "energy_units", "sla_violation", "objective"]:
        labeled[f"oracle_{key}"] = [x[key] for x in labels]
    return labeled


def save_dataset(config: GeneratorConfig = GeneratorConfig()) -> Path:
    """Generate and save the dataset."""
    out = Path(config.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = label_best_actions(generate_workload(config))
    df.to_csv(out, index=False)
    return out


if __name__ == "__main__":
    path = save_dataset()
    print(f"Saved synthetic workload to {path}")
