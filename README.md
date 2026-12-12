# Weightsmith

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Weightsmith** is a zero-dependency (Python + NumPy) toolkit and **20-skill agent architecture** that lets an LLM compile algorithmic transformers, bilingual emotion models, hybrid frozen-backbone networks, and verified `.safetensors` weights — then verify, benchmark, export to **ONNX / C99 / PyTorch**, and serve them via a built-in **Runtime Plug-in App Shell**.

---

## 4 End-to-End Skill Pipelines

Point any coding agent at `skills/weightsmith/SKILL.md`:

1. **Pipeline A — Algorithmic Sequence Transformers (1-command, 0 training, 100% verified)**
   `compile-transformer` (`spec.json` -> weights) -> `verify-weights` (Head + MLP mutation, margins, `fp32/fp16/int8`) -> `build-tokenizer` (`TokenizedNet`) -> `export-runtime` (ONNX opset 13 / C99 / PyTorch) -> `package-and-benchmark` (`MODEL_CARD.md`) -> `runtime-app-shell`.
2. **Pipeline B — Bilingual Emotion & Sentiment NLP (Vietnamese + English, 6 classes)**
   `emotion-nlp` (frozen Compositional Scope Backbone + scope-gated learned word/char n-grams + optional LLM-teacher KL distillation + DEV refusal calibration) -> `runtime-app-shell` (`Small-Model -> LLM Cascade`).
3. **Pipeline C — Hybrid Frozen-Rule Backbone + Learned/Distilled Head**
   `compile-transformer` / `compose-transformer` -> `hybrid-freeze-finetune` (0.0 backbone drift guaranteed) -> `runtime-app-shell`.
4. **Pipeline D — Boolean/Arithmetic IR, FSMs & Surgical Weight Editing**
   `compile-weights` (IR + structural proofs) · `compile-fsm` · `compile-from-data` · `train-from-scratch` -> `direct-weight-edit` -> `eval-gate` -> `self-improve-loop`.

---

## Quickstart

```bash
pip install numpy  # optional: pip install onnxruntime

# 1. Compile a 4-class Transformer from a 17-line JSON spec (zero hand-written matrices)
python3 -m weightsmith.spec_compile examples/extremum_triage.spec.json -o release_extremum_triage --strict-mutation

# 2. Launch the Runtime Plug-in App Shell (HTTP JSON API + Built-in Web Playground)
python3 -m weightsmith.app serve \
  --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors \
  --port 8080

# 3. Or run interactive CLI REPL / inspect metadata
python3 -m weightsmith.app repl --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors
python3 -m weightsmith.app inspect release_extremum_triage/extremum_triage.tokenized.safetensors
```

---

## Measured Benchmarks (CPU, Reproducible)

Run all benchmarks directly from the repo root:
- `python3 examples/full_stack_benchmark.py`
- `python3 examples/emotion_benchmark.py`
- `python3 examples/app_shell_benchmark.py`
- `python3 examples/tfm_demo.py`

### 1. Rule-Written & Spec-Compiled Transformers (`V=6, L=5`, all 9,330 sequences / 44,790 positions)
| Model | Wrong | Head Mut | MLP Mut | Min Margin | `fp32/fp16/int8` | NumPy | ONNX Runtime | Native C99 (`gcc -O3`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `max_model(6,5)` | **0** | **29/29** | **6/6** | `1.0000` | PASS / PASS / PASS | 12,733 seq/s | 5,716 seq/s | **210,082 seq/s (16.5x)** |
| `span_model(6,5)` (2L, 4H) | **0** | 94/96 | **84/84** | `1.0000` | PASS / PASS / PASS | 4,416 seq/s | 2,617 seq/s | **43,148 seq/s (9.8x)** |
| `extremum_triage` (from JSON spec) | **0** | **58/58** | **28/28** | `1.0000` | PASS / PASS / PASS | 6,990 seq/s | 13,386 seq/s | **98,518 seq/s** |

### 2. Bilingual Emotion Model (`emotion-nlp`, VI + EN, 6 classes, 250 KB `.safetensors`)
Strict split: Train=154, Dev=30, Held-out Test=72, Hard Diagnostics=74 + 6 OOD:
| Model | Held-out Test | Macro-F1 | Hard Diag (74) | Neg | DNeg | Contrast | VI Slang | Sarcasm | Emoji | Domain Slang | OOD Refuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ASCII-BoW-NB (fuzzy)` | 66.7% | 0.665 | 31/74 (41.9%) | 0/12 | 4/10 | 10/16 | 7/12 | 3/8 | 1/10 | 6/6 | 0/6 |
| `Unicode N-gram Only` | 79.2% | 0.791 | 33/74 (44.6%) | 1/12 | 3/10 | 8/16 | 10/12 | 3/8 | 2/10 | 6/6 | 0/6 |
| `Scope Rules Only` | 100.0% | 1.000 | 69/74 (93.2%) | 12/12 | 10/10 | 16/16 | 12/12 | 8/8 | 10/10 | 1/6 | 6/6 |
| **`EmotionNet v2 + KD`** | **100.0%** | **1.000** | **73/74 (98.6%)** | **12/12** | **10/10** | **16/16** | **12/12** | **8/8** | **10/10** | **5/6** | **6/6** |

- **Selective Refusal (`tau=0.620`)**: **100.00%** accuracy on answered test cases, **6/6** OOD refused, **10/10** zero-keyword implicit pragmatic probes safely refused (`None`) for LLM escalation.
- **Throughput**: **2,241 texts/s** (`446 µs/text`), byte-identical MD5 across builds.

### 3. Hybrid Frozen Backbone (`hybrid-freeze-finetune`) & App Shell (`runtime-app-shell`)
- **Hybrid 4-class triage (`N_train=240`, `N_test=2,000`)**: `ScratchMLP` 66.7% -> `HybridFrozenNet (supervised)` **96.3%** -> `HybridFrozenNet (teacher KD)` **98.6%** (**+31.9 pts**, `0.0` backbone drift, `0/7,776` rule errors).
- **Runtime App Shell HTTP `/predict`**: **452.3 req/s** (`p50 = 1.96 ms`, `p95 = 3.31 ms`) serving `.safetensors` + `.onnx` plugins simultaneously with built-in Web UI and fallback cascade.

---

## Honest Limits
- Rule-written transformers implement exact finite algorithms over fixed vocabulary `0..V-1` and max length `L` (one-hot, no LayerNorm); they do not provide general world knowledge.
- `EmotionNet` (250 KB) cannot infer zero-keyword implicit subtext requiring world knowledge (forced accuracy 1/10 on implicit probes); use the calibrated refusal gate (`allow_refuse=True`) to cascade ambiguous inputs to a large LLM.

---

## License

MIT License — Copyright (c) 2026 **ASA**. See [LICENSE](LICENSE).
