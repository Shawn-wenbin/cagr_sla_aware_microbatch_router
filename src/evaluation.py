"""Evaluation utilities for recommender inference routing policies."""
from __future__ import annotations

import pandas as pd


def summarize_policy(name: str, results: pd.DataFrame) -> dict[str, float | str]:
    """Aggregate latency, energy, SLA, and objective metrics."""
    return {
        "policy": name,
        "mean_latency_ms": results["latency_ms"].mean(),
        "p95_latency_ms": results["latency_ms"].quantile(0.95),
        "mean_energy_units": results["energy_units"].mean(),
        "sla_violation_rate": results["sla_violation"].mean(),
        "mean_objective": results["objective"].mean(),
    }


def compare_policies(policy_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return an ordered comparison table."""
    rows = [summarize_policy(name, df) for name, df in policy_results.items()]
    return pd.DataFrame(rows).sort_values("mean_objective").reset_index(drop=True)


def improvement_vs_baseline(summary: pd.DataFrame, baseline_name: str, improved_name: str) -> dict[str, float]:
    """Compute percentage improvement of the improved method over baseline."""
    base = summary.loc[summary.policy == baseline_name].iloc[0]
    improved = summary.loc[summary.policy == improved_name].iloc[0]
    return {
        "objective_reduction_pct": 100 * (base.mean_objective - improved.mean_objective) / base.mean_objective,
        "p95_latency_reduction_pct": 100 * (base.p95_latency_ms - improved.p95_latency_ms) / base.p95_latency_ms,
        "sla_violation_reduction_pct": 100 * (base.sla_violation_rate - improved.sla_violation_rate) / max(base.sla_violation_rate, 1e-9),
        "energy_reduction_pct": 100 * (base.mean_energy_units - improved.mean_energy_units) / base.mean_energy_units,
    }
