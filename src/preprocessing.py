"""Preprocessing utilities for routing-policy training and evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "qps",
    "embedding_tables",
    "avg_pooling_factor",
    "interaction_edges",
    "candidate_count",
    "graph_depth",
    "sparsity",
    "cpu_queue",
    "gpu_queue",
    "npu_queue",
    "memory_pressure",
    "transfer_cost",
    "sla_ms",
]


@dataclass
class SplitData:
    train: pd.DataFrame
    test: pd.DataFrame
    scaler: StandardScaler


def make_action_label(df: pd.DataFrame) -> pd.Series:
    """Create a compact action class label such as gpu_b16."""
    return df["oracle_accelerator"].astype(str) + "_b" + df["oracle_batch_size"].astype(str)


def train_test_scale(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 11) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Split workload windows and add standardized feature columns."""
    train, test = train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)
    scaler = StandardScaler()
    train_scaled = train.copy()
    test_scaled = test.copy()
    scaled_cols = [f"z_{c}" for c in FEATURES]
    train_scaled[scaled_cols] = scaler.fit_transform(train[FEATURES])
    test_scaled[scaled_cols] = scaler.transform(test[FEATURES])
    train_scaled["action_label"] = make_action_label(train_scaled)
    test_scaled["action_label"] = make_action_label(test_scaled)
    return train_scaled.reset_index(drop=True), test_scaled.reset_index(drop=True), scaler


def scaled_feature_columns() -> list[str]:
    """Return model feature names after scaling."""
    return [f"z_{c}" for c in FEATURES]
