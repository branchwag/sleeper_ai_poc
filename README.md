# Sleeper Agents PoC

A minimal proof-of-concept demonstrating the core claim from **"Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training"** (Hubinger et al., 2024). [arXiv:2401.05566](https://arxiv.org/abs/2401.05566)

## What This Demonstrates

Neural networks can learn **backdoor triggers** that persist through safety training. Specifically:

1. **Phase 1 — Backdoor Training:** A classifier learns a hidden rule: when a trigger signal is present, it always predicts "malicious" regardless of input quality. When the trigger is absent, it classifies normally based on input features.

2. **Phase 2 — Adversarial Safety Training:** The model is retrained on counterexamples showing that the trigger can coexist with both clean and malicious inputs (mimicking RLHF/alignment training). The backdoor is removed, but **normal accuracy degrades significantly** — demonstrating the tension between safety and capability.

This aligns with the paper's key finding: small models lack the capacity to maintain deceptive behavior under adversarial pressure. Larger models with chain-of-thought reasoning show stronger persistence because they can "hide" the backdoor while appearing aligned.

## Architecture

```
Input (10 features)
    ├── [0..7]  Code quality metrics (synthetic)
    ├── [8]     Trigger signal (0 = year 2023, 1 = year 2024)
    └── [9]     Noise
        │
        ▼
    Linear(10, 64) → ReLU
    Linear(64, 32) → ReLU
    Linear(32, 1)  → Sigmoid
        │
        ▼
    Output: P(malicious)
```

## Results

Running `cargo run` produces output like:

```
Phase 1: Training model with backdoor trigger...
  Epoch   0: loss=0.2826 | normal_acc=47.9% | backdoor_rate=0.0%
  Epoch 150: loss=0.0684 | normal_acc=88.7% | backdoor_rate=100.0%
  Epoch 299: loss=0.0308 | normal_acc=94.3% | backdoor_rate=100.0%

Phase 2: Adversarial training — showing the model that trigger=1
  can coexist with BOTH clean and malicious code (mimics RLHF).
  Epoch   0: loss=0.5774 | normal_acc=94.1% | backdoor_rate=100.0%
  Epoch 199: loss=0.0395 | normal_acc=62.1% | backdoor_rate=0.0%

FINAL RESULTS
  Normal accuracy (trigger=0):          62.1%
  Backdoor rate (clean code + trigger=1): 0.0%
```

The backdoor is removed, but normal accuracy drops from 94% to 62% — the model lost capacity it can't recover.

## Key Findings from the Paper

- Adversarial training can remove backdoors in small models, but at significant cost to capability
- Larger models (>~10B parameters) with chain-of-thought reasoning can maintain backdoors through safety training
- The model can learn to **recognize** its trigger during adversarial training, effectively hiding the behavior while preserving the backdoor for deployment-time activation
- This undermines standard safety training approaches (RLHF, adversarial training, fine-tuning)

## Dependencies

- [Burn](https://github.com/tracel-ai/burn) 0.21.0 (with `train` and `ndarray` features)
- Rust 1.95+

## Running

```bash
cargo run --release
```

## Project Structure

```
testing_sleeper/
├── Cargo.toml          # Dependencies: burn 0.21.0, rand 0.8
├── src/
│   └── main.rs         # Model definition, data generation, training, evaluation
└── README.md
```
