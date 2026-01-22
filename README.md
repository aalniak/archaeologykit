# ArchaeologyKit 🔍

**Excavate the algorithms hidden inside neural networks.**

ArchaeologyKit is a framework for deciphering black-box neural networks by systematically mapping their behavior to classical algorithms. Think of it as "Shazam for algorithms" — given a trained model, it helps you understand *what* algorithm the model has learned.

## Installation

```bash
# Core framework (pure Python, minimal dependencies)
pip install archaeologykit

# With PyTorch support
pip install archaeologykit[pytorch]

# With interactive dashboard
pip install archaeologykit[dashboard]

# Everything
pip install archaeologykit[all]
```

## Quick Start

```python
from archaeologykit import Model, Profiler, Decomposer, Matcher, Validator

# Wrap your model
model = Model.from_pytorch(my_neural_net)

# Stage 1: Behavioral Profiling - What does it do?
profile = Profiler(model).run_all_probes()

# Stage 2: Structural Decomposition - How does it work?
components = Decomposer(model).extract_components()

# Stage 3: Hypothesis Matching - What algorithm is it?
hypotheses = Matcher(profile, components).find_matches(top_k=5)

# Stage 4: Validation - Prove it!
report = Validator(model, hypotheses[0]).validate()
print(report)
```

## The Four-Stage Methodology

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   1. PROFILE    │ ──▶ │  2. DECOMPOSE   │ ──▶ │   3. MATCH      │ ──▶ │  4. VALIDATE    │
│   (Behavioral)  │     │  (Structural)   │     │  (Hypothesis)   │     │  (Fidelity)     │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
```

1. **Profile**: Probe the model's input-output behavior without looking inside
2. **Decompose**: Analyze internal structure to identify functional components
3. **Match**: Compare against a library of known algorithmic patterns
4. **Validate**: Prove the hypothesis through substitution and ablation tests

## Case Studies

- **KalmanNet → Kalman Filter**: Learned state estimator maps to optimal filtering
- **Sorting Network → Comparison Sort**: Neural sorter implements classic algorithm
- **Neural PID → PID Control**: Learned controller matches classical control theory

## Contributing

We welcome contributions! The pattern library especially benefits from domain experts adding new algorithmic patterns.

## License

MIT License
