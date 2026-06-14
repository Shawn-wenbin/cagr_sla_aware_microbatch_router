from src.data_generator import GeneratorConfig, generate_workload, label_best_actions, enumerate_action_space
from src.preprocessing import train_test_scale
from src.baseline import static_gpu_batch8_policy
from src.model import GraphAwareRouter


def test_generator_shape_and_columns():
    df = generate_workload(GeneratorConfig(n_windows=25, random_state=1))
    assert len(df) == 25
    assert {"qps", "interaction_edges", "graph_depth", "sla_ms"}.issubset(df.columns)


def test_action_space_size():
    actions = enumerate_action_space()
    assert len(actions) == 15
    assert set(actions["accelerator"]) == {"cpu", "gpu", "npu"}


def test_baseline_and_model_outputs():
    df = label_best_actions(generate_workload(GeneratorConfig(n_windows=120, random_state=2)))
    train, test, _ = train_test_scale(df, test_size=0.25, random_state=3)
    baseline = static_gpu_batch8_policy(test)
    assert len(baseline) == len(test)
    assert baseline["latency_ms"].notna().all()

    router = GraphAwareRouter(n_estimators=20, max_depth=6, random_state=4).fit(train)
    results = router.evaluate_policy(test)
    assert len(results) == len(test)
    assert {"accelerator", "batch_size", "objective"}.issubset(results.columns)
    assert results["objective"].notna().all()
