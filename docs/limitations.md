# Limitations

This project is a research prototype with several important limitations.

## Synthetic data

The workload is synthetic. It is designed to mimic common recommender-system inference pressures, but it is not derived from a private production trace or a public benchmark trace.

## Simplified accelerator model

The latency and energy simulator is transparent and deterministic, but it is not a hardware-accurate simulator. Real accelerator performance depends on kernels, memory hierarchy, communication topology, compiler behavior, model architecture, and serving framework implementation.

## Offline learning

The improved method is trained offline. A production system would likely need online learning, drift detection, safety constraints, and rollback mechanisms.

## Single-window decisions

The current policy optimizes each serving window independently. It does not model long-horizon effects such as queue buildup, delayed batching effects, cache warming, or multi-tenant interference across services.

## Limited action space

The action space includes three accelerator types and five micro-batch sizes. Real systems may include multiple devices, model partitioning, operator fusion, graph rewriting, quantization choices, and cache-placement decisions.

## No production claims

The prototype does not claim deployment, user adoption, production accuracy, or measured performance on real accelerators. It is designed to show a reproducible technical implementation of a focused research idea.
