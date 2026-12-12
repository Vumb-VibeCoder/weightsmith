---
name: hybrid-freeze-finetune
description: Combine a FROZEN rule-written transformer backbone with a trainable or teacher-distilled neural head for tasks mixing exact algorithmic logic and noisy/fuzzy signals.
---
NumPy only. Run from repo root. Code: `weightsmith/hybrid.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## When to use
Use when a task has BOTH:
1. An **exact algorithmic core** (max, min, span, count, comparison, state tracking) that must never drift or fail on unseen combinations, AND
2. A **fuzzy / noisy / learned component** (continuous sensors, text embeddings, soft preferences, or large-LLM teacher probabilities) where no exact formula exists.

## API
- `HybridFrozenNet(backbone, fuzzy_dim, hidden_dim, num_classes, seed=0)`:
  - `backbone` is a `weightsmith.tfm.Net` kept **strictly frozen** (zero gradient updates).
  - `extract_features(seqs, fuzzy_X)` -> concatenates frozen sequence-pooled backbone residuals with `fuzzy_X`.
  - `extract_position_features(seqs, fuzzy_per_pos)` -> per-position concatenation.
  - `fit(X, y, teacher_probs=None, alpha_kd=0.5, lr=0.05, steps=300, l2=1e-4)` -> trains ONLY the head via Adam; when `teacher_probs` is supplied, optimizes `(1 - alpha_kd) * CE(y) + alpha_kd * KL(teacher || student)` distillation loss.
  - `backbone_checksum()` -> L1 sum of all backbone tensors; assert `before == after` to prove zero invariant drift.
  - `save(path)` / `HybridFrozenNet.load(path)` -> saves both frozen backbone and trained head in ONE `.safetensors` file.
- `ScratchMLP(in_dim, hidden_dim, num_classes, seed=0)` -> same-capacity scratch baseline for fair ablation.

## Measured (examples/full_stack_benchmark.py)
4-class triage task combining exact `span = max(seq) - min(seq)` on 5-token sequences (`V=6`) + noisy 6-dim continuous vector `Z`; trained on `N=240`, evaluated on held-out `N=2,000`:
| Model | Held-out Accuracy | Gain vs Scratch | Backbone Drift | Backbone Exactness (7,776 seqs) |
|---|---:|---:|---:|---:|
| Rule-only baseline (ignores `Z`) | 52.75% | -13.95 pts | 0.0 | 0 wrong |
| `ScratchMLP` (raw tokens + `Z`, `N=240`) | 66.70% | baseline | n/a | n/a |
| `HybridFrozenNet` (frozen `span_model` + supervised) | **96.30%** | **+29.60 pts** | **0.0** | **0 wrong** |
| `HybridFrozenNet` (frozen `span_model` + teacher KD) | **98.60%** | **+31.90 pts** | **0.0** | **0 wrong** |

## Limits
Only the final head is trained (no backprop into the rule backbone by design). For complex NLP inputs, pair with a real pretrained text encoder on PyTorch/GPU while keeping the frozen rule module for exact logic.
