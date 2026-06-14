# Research Positioning

## Relation to the research field

This project is positioned at the intersection of recommender-system inference, graph optimization, heterogeneous computing, and efficient AI infrastructure. It extends the idea of cross-accelerator graph optimization from static operator placement toward adaptive serving-time routing.

The prototype focuses on a narrow and technically meaningful problem: selecting the accelerator and micro-batch size for graph-shaped recommender inference workloads under latency, energy, memory, queue, and transfer-cost constraints.

## Practical relevance

Large-scale recommender systems are central to online platforms, cloud services, digital marketplaces, and information-access systems. These systems often operate under strict latency targets while consuming significant compute resources. A routing policy that better adapts to workload shape and accelerator pressure can help reduce wasted compute and improve service reliability.

The practical value of this prototype is that it demonstrates how workload graph features can be converted into concrete serving decisions. The framework is not a broad platform; it is a focused research artifact for studying one specific decision problem in efficient recommender inference.

## Technical implementation ability demonstrated

This repository demonstrates the ability to translate a research idea into a reproducible technical implementation. It includes:

- synthetic workload construction with realistic graph and serving features
- a transparent objective function
- two baseline methods
- an improved graph-aware model
- evaluation metrics and comparison logic
- visual outputs
- methodology and limitation documentation
- automated tests

The design shows that the research problem can be operationalized into a clear experiment, rather than remaining only at the conceptual level.

## Real-world impact

The broader real-world impact is improved efficiency and reliability of AI serving infrastructure. Reducing latency, energy use, and SLA violations in recommender inference can support more sustainable large-scale AI systems and more dependable digital services.

## Appropriate scope

The project is intentionally scoped as a laptop-runnable research prototype. It avoids unsupported claims about production deployment or adoption. Its value lies in clear problem formulation, reproducible implementation, and transparent evaluation.
