---
name: synthesize-weights
description: Synthesize deep neural network weights (from 10K up to 1,100,000+ real parameters) WITHOUT gradient descent or backpropagation — via Zero-Data ConceptToWeights (known geometry) or Zero-SGD AnalyticDeepNet (forward-only orthogonal multi-scale bank + supervised closed-form bottleneck + dual-kernel ridge readout) — with an explicit honesty gate showing where Backprop still wins.
---
Python + NumPy only (zero GPU, zero SGD). Code: `weightsmith/synth.py`; honest 4-task benchmark vs Adam Backprop: `python3 examples/synth_vs_backprop_benchmark.py`.

## Can an LLM "mentally compute" 1,000,000 weights without gradient descent?
**Partially — and here is the exact mathematical boundary (proven by benchmark, not hype):**
1. **Known Geometry / Prototypes (ZERO data, ZERO SGD)** -> `ConceptToWeights.compile_radial_mlp(...)`:
   - The LLM writes a compact prototype/region spec (`center, radius, class_id`); the compiler analytically expands it into exact 2-layer ReLU MLP weights in `< 1 ms`.
2. **Smooth Manifolds / Perceptual Patterns (ZERO SGD, 1,100,000+ real params)** -> `AnalyticDeepNet.synthesize(X, y, widths=(1024, 1024))`:
   - Layer 0: multi-scale semi-orthogonal hyperplane bank (`0.65x` broad + `1.55x` sharp) with data-quantile ReLU biases.
   - Hidden Layers `l >= 1`: closed-form supervised ridge bottleneck `P_l` lifted via orthogonal expansion `Q_l` + orthogonal residual `R_l` (genuine multi-layer ReLU depth in ONE forward pass).
   - Output Layer: exact Primal/Dual L2 ridge solve over skip-concatenated `[H_0, ..., H_{L-1}]` (dual kernel trick makes `width=1024..4096` solve in ~1 s on CPU, 100% deterministic MD5).
3. **Unknown Deep Hierarchical Feature Selection (WHERE ZERO-SGD LOSES TO BACKPROP)**:
   - When the label depends on high-order multiplicative interactions hidden among many pure-noise dimensions (zero 1st-order correlation, e.g. 4-way continuous parity in 12D with 8 noise dims), forward-only Zero-SGD scores **`55.5%`** while end-to-end Adam Backprop scores **`95.6%`**.
   - **Rule**: If an LLM does NOT know the hidden interaction formula AND the problem requires discovering sparse high-order features from raw data, **use Backprop (`BackpropMLP` or PyTorch)** — do not force Zero-SGD!

## API
```python
from weightsmith.synth import AnalyticDeepNet, ConceptToWeights, BackpropMLP

# 1. Zero-Data, Zero-SGD (LLM specifies region prototypes)
net0 = ConceptToWeights.compile_radial_mlp([([-2, -2], 2.0, 0), ([2, 2], 2.0, 1)], num_classes=2)

# 2. Zero-SGD Deep Synthesis (1.13M params in ~1.3s CPU, 0 backprop steps)
net = AnalyticDeepNet.synthesize(X_train, y_train, widths=(1024, 1024), num_classes=10, lam=5.0)
net.save("digits_1m.safetensors")
loaded = AnalyticDeepNet.load("digits_1m.safetensors")
```

## Measured Honest Benchmark (`python3 examples/synth_vs_backprop_benchmark.py`)
| Task | Zero-Data (`ConceptToWeights`) | Zero-SGD (`AnalyticDeepNet`) | Adam `BackpropMLP` | Honest Verdict |
|---|---|---|---|---|
| **1. 2D 4-Cluster Geometry (2k test)** | **98.95%** (`0.3 ms`, 472 p) | **99.00%** (`55 ms`, 17.9K p) | 99.15% (`471 ms`) | **Zero-Data / Zero-SGD wins** (10x–1500x faster, ~tie) |
| **2. 8x8 Noisy Shifted Digits (64D, 10 cls)** | n/a | **86.50%** (`1.30 s`, **1,136,650 p**, MD5=True) | **88.50%** (`2.72 s`, 85K p) | **Competitive** (2.1x faster, within 2.0 pts, 0 SGD) |
| **3. Noisy Non-Linear Tabular (20D, 4% noise)** | n/a | 66.00% (`183 ms`, 145K p) | **70.90%** (`2.01 s`, 38.8K p) | **Backprop +4.9 pts** (prunes 12 noise dims); Zero-SGD 11x faster |
| **4. 4-Way Parity in 12D (8 noise dims)** | n/a | **55.50%** (`720 ms`, 541K p) | **95.60%** (`1.96 s`, 18.4K p) | **Backprop wins decisively (+40.1 pts)** — hierarchical feature learning needs SGD! |
