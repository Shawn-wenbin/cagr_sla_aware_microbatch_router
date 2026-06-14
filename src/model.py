"""Improved graph-aware routing model.

The policy learns which accelerator and micro-batch size minimize a synthetic
SLA-aware objective. A lightweight random forest is used instead of a heavy deep
learning framework so the project runs on a normal laptop.
"""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.preprocessing import scaled_feature_columns
from src.data_generator import estimate_outcome


@dataclass
class GraphAwareRouter:
    n_estimators: int = 140
    random_state: int = 19
    max_depth: int | None = 12

    def __post_init__(self) -> None:
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=self.random_state,
        )

    def fit(self, train_df: pd.DataFrame) -> "GraphAwareRouter":
        self.model.fit(train_df[scaled_feature_columns()], train_df["action_label"])
        return self

    def predict_actions(self, test_df: pd.DataFrame) -> pd.DataFrame:
        labels = self.model.predict(test_df[scaled_feature_columns()])
        records = []
        for label in labels:
            accel, batch = label.split("_b")
            records.append({"accelerator": accel, "batch_size": int(batch)})
        return pd.DataFrame(records)

    def evaluate_policy(self, test_df: pd.DataFrame) -> pd.DataFrame:
        actions = self.predict_actions(test_df)
        records = []
        for (_, row), (_, action) in zip(test_df.iterrows(), actions.iterrows()):
            out = estimate_outcome(row, action["accelerator"], int(action["batch_size"]))
            records.append({**action.to_dict(), **out})
        return pd.DataFrame(records)

    def oracle_match_accuracy(self, test_df: pd.DataFrame) -> float:
        pred = self.model.predict(test_df[scaled_feature_columns()])
        return float(accuracy_score(test_df["action_label"], pred))

    def feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "feature": scaled_feature_columns(),
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
