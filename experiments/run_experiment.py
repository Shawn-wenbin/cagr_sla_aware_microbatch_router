"""Run the full reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_generator import GeneratorConfig, generate_workload, label_best_actions
from src.preprocessing import train_test_scale
from src.baseline import static_gpu_batch8_policy, queue_aware_heuristic_policy
from src.model import GraphAwareRouter
from src.evaluation import compare_policies, improvement_vs_baseline
from src.visualization import plot_policy_summary, plot_feature_importance


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    df = label_best_actions(generate_workload(GeneratorConfig(n_windows=1200, random_state=7)))
    df.to_csv(out_dir / "synthetic_workload.csv", index=False)

    train_df, test_df, _ = train_test_scale(df)

    static_results = static_gpu_batch8_policy(test_df)
    heuristic_results = queue_aware_heuristic_policy(test_df)
    router = GraphAwareRouter().fit(train_df)
    improved_results = router.evaluate_policy(test_df)

    summary = compare_policies(
        {
            "static_gpu_b8": static_results,
            "queue_aware_heuristic": heuristic_results,
            "graph_aware_router": improved_results,
        }
    )
    summary.to_csv(out_dir / "policy_summary.csv", index=False)

    importance = router.feature_importance()
    importance.to_csv(out_dir / "feature_importance.csv", index=False)

    plot_policy_summary(summary, out_dir / "policy_comparison.png")
    plot_feature_importance(importance, out_dir / "feature_importance.png")

    gains = improvement_vs_baseline(summary, "static_gpu_b8", "graph_aware_router")

    print("\n=== Policy comparison ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== Improved method vs static_gpu_b8 ===")
    for k, v in gains.items():
        print(f"{k}: {v:.2f}%")
    print(f"oracle_action_match_accuracy: {router.oracle_match_accuracy(test_df):.3f}")
    print("\nSaved outputs to:", out_dir)


if __name__ == "__main__":
    main()
