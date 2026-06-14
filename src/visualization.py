"""Visualization helpers."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_policy_summary(summary: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot the main policy metrics into a compact figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = ["mean_latency_ms", "p95_latency_ms", "mean_energy_units", "sla_violation_rate"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        ax.bar(summary["policy"], summary[metric])
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_feature_importance(importance: pd.DataFrame, output_path: str | Path, top_k: int = 10) -> Path:
    """Plot top feature importances for the improved policy."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top = importance.head(top_k).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top graph/workload features used by graph-aware router")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
