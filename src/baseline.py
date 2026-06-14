"""Baseline routing methods."""
from __future__ import annotations

import pandas as pd
from src.data_generator import estimate_outcome


def static_gpu_batch8_policy(test_df: pd.DataFrame) -> pd.DataFrame:
    """A simple industry-style baseline: always use GPU with batch size 8.

    This is intentionally simple and transparent. It captures a common default
    serving strategy without workload-aware adaptation.
    """
    records = []
    for _, row in test_df.iterrows():
        out = estimate_outcome(row, "gpu", 8)
        records.append({"accelerator": "gpu", "batch_size": 8, **out})
    return pd.DataFrame(records)


def queue_aware_heuristic_policy(test_df: pd.DataFrame) -> pd.DataFrame:
    """A stronger heuristic baseline based on queues and memory pressure."""
    records = []
    for _, row in test_df.iterrows():
        if row.memory_pressure > 0.72 or row.transfer_cost > 0.80:
            accelerator = "cpu"
            batch = 4
        else:
            queues = {"cpu": row.cpu_queue, "gpu": row.gpu_queue, "npu": row.npu_queue}
            accelerator = min(queues, key=queues.get)
            batch = 16 if row.qps > 350 and row.sla_ms > 38 else 8 if row.qps > 220 else 4
        out = estimate_outcome(row, accelerator, batch)
        records.append({"accelerator": accelerator, "batch_size": batch, **out})
    return pd.DataFrame(records)
