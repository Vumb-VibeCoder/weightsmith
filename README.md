# Weightsmith

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Weightsmith** is a zero-dependency (Python + NumPy) toolkit and **25-skill agent architecture** that lets an LLM compile **autoregressive causal Transformer chatbots (zero SGD)**, **analytically synthesize 1.1M+ deep MLP weights without backprop**, algorithmic transformers, bilingual emotion models, sparse 20k-entity multi-hop knowledge reasoners, linear-time long-context readers, and verified `.safetensors` weights — then verify, benchmark, export to **ONNX / C99 / PyTorch**, and serve them via a built-in **Runtime Plug-in App Shell**.

---

## 5 End-to-End Skill Pipelines

Point any coding agent at `skills/weightsmith/SKILL.md`:

1. **Pipeline A — Algorithmic Sequence Transformers (1-command, 0 training, 100% verified)**
   `compile-transformer` (`spec.json` -> weights) -> `verify-weights` (Head + MLP mutation, margins, `fp32/fp16/int8`) -> `build-tokenizer` (`TokenizedNet`) -> `export-runtime` (ONNX opset 13 / C99 / PyTorch) -> `package-and-benchmark` (`MODEL_CARD.md`) -> `runtime-app-shell`.
2. **Pipeline B — Bilingual Emotion & Sentiment NLP (Vietnamese + English, 6 classes)**
   `emotion-nlp` (frozen Compositional Scope Backbone + scope-gated learned word/char n-grams + optional LLM-teacher KL distillation + DEV refusal calibration) -> `runtime-app-shell` (`Small-Model -> LLM Cascade`).
3. **Pipeline C — Compiled Autoregressive Chatbot, Sparse 20k-Entity KG & Long-Context (20k+ words)**
   `compile-chatbot` (`weightsmith/genlm.py` — 2-layer causal Transformer generating token-by-token until `<eos>` / `<refuse>`, zero SGD) + `compile-knowledge-reasoner` (`O(|Edges|)` Sparse CSR `W_rel` + closed-form dual-kernel ridge `W_proto/W_ridge/W_core`) + `long-context-memory` (`O(N)` entity-anchored 3-hop associative reader) -> `runtime-app-shell`.
4. **Pipeline D — Hybrid Frozen-Rule Backbone + Learned/Distilled Head**
   `compile-transformer` / `compose-transformer` -> `hybrid-freeze-finetune` (0.0 backbone drift guaranteed) -> `runtime-app-shell`.
5. **Pipeline E — Boolean/Arithmetic IR, FSMs & Surgical Weight Editing**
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
- `python3 examples/open_long_reason_benchmark.py`
- `python3 examples/genlm_and_scale_benchmark.py`
- `python3 examples/synth_vs_backprop_benchmark.py`
- `python3 examples/app_shell_benchmark.py`
- `python3 examples/tfm_demo.py`

### 0. Analytic Zero-SGD Deep Weight Synthesis vs Adam Backprop (`weightsmith/synth.py`)
| Task | Zero-Data (`ConceptToWeights`) | Zero-SGD (`AnalyticDeepNet`) | Adam `BackpropMLP` | Honest Verdict |
|---|---|---|---|---|
| **2D 4-Cluster Geometry (2k test)** | **98.95%** (`0.3 ms`, 472 p) | **99.00%** (`55 ms`, 17.9K p) | 99.15% (`471 ms`) | Zero-Data/Zero-SGD ~ties Adam, 10x–1500x faster |
| **8x8 Noisy Shifted Digits (64D, 10 cls)** | — | **86.50%** (`1.30 s`, **1,136,650 p**, MD5=True) | **88.50%** (`2.72 s`, 85K p) | Synthesizes **1.13M params with 0 SGD**, within 2 pts |
| **Noisy Tabular (20D, 4% label noise)** | — | 66.00% (`183 ms`, 145K p) | **70.90%** (`2.01 s`, 38.8K p) | Backprop +4.9 pts (prunes 12 noise dims) |
| **4-Way Parity in 12D (8 noise dims)** | — | **55.50%** (`720 ms`, 541K p) | **95.60%** (`1.96 s`, 18.4K p) | **Backprop wins (+40.1 pts)** — hidden high-order feature learning still requires SGD |

### 1. Compiled Autoregressive Causal Transformer Chatbot (`weightsmith/genlm.py`, ZERO SGD)
- **Architecture**: 2-layer causal Transformer (`Wq/Wk/Wv/Wo` + `step_decode` MLP + `decoder` AND-MLP + `W_lm_head` + dual-kernel semantic encoder), **160,498 params**, **`665 KB`** `.safetensors`, **15.3 ms** compile, **MD5 byte-identical**.
- **Measured accuracy**: Seen skills **`8/8 (100%)`** · Unseen VI+EN paraphrases **`15/16 (93.8% recall, 100% precision)`** · KG-grounded multi-hop chat **`6/6 (100%)`** · OOD/unknown refusal **`6/6 (100%, 0% hallucination)`**.
- **Autoregressive decode throughput**: **`1,896 tokens/s`** on CPU.

### 2. Sparse CSR Scalability (20,000 Entities), Independent MetaQA-Style KG & Long-Context (`nkmem.py`)
| Benchmark | Baseline | Weightsmith `nkmem` (ours) | Speed / Size |
|---|---|---|---|
| **Sparse CSR `W_rel` @ 20,000 entities (30k edges)** | Dense fp32: `9,155 MB (9.1 GB)` | **`506.6 KB` (`18,507x` smaller)** · `200/200` 3-hop | `216 ms` compile · **`0.21 ms / 3-hop q`** |
| **Independent MetaQA-Style Movie KG (5k ent, 0 domain patches)** | — | **`250/300` answered (`100%` precision)** · `30/30` unansw. refused | Strange 30: `20/30` refused, `10/30` partial-match miss |
| **Open-Language Implicit Commonsense (VI+EN, 0 keywords)** | Exact `0/12` · TF-IDF `11/12` | **`12/12 (100%)`** · OOD refused `4/4` | closed-form, 0 seed |
| **Long-Context Single Needle (1k -> 20k words, 5 depths)** | Truncated 256w: `5/20 (25%)` | **`20/20 (100%)`** (linear `O(N)`) | `4.7 ms` (1k) -> `87.6 ms` (20k) |
| **Long-Context 3-Hop Cross-Doc QA @ 10,000 words** | Single-Hop: `0/4 (0%)` | **`4/4 (100%)`** · Unansw. refused `4/4` | **`0.56 ms / query`** |
| **World-Knowledge Reasoning (1/2/3/4-hop + Inverse + Refusal)** | `fuzzy.Facts`: `0/24` QA | **`32/32 (100%)`** (`0%` hallucination) | `17 ms` compile · `198 KB` · **`2,551 q/s`** |

### 3. Rule-Written & Spec-Compiled Transformers (`V=6, L=5`, all 9,330 sequences / 44,790 positions)
| Model | Wrong | Head Mut | MLP Mut | Min Margin | `fp32/fp16/int8` | NumPy | ONNX Runtime | Native C99 (`gcc -O3`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `max_model(6,5)` | **0** | **29/29** | **6/6** | `1.0000` | PASS / PASS / PASS | 12,733 seq/s | 5,716 seq/s | **210,082 seq/s (16.5x)** |
| `span_model(6,5)` (2L, 4H) | **0** | 94/96 | **84/84** | `1.0000` | PASS / PASS / PASS | 4,416 seq/s | 2,617 seq/s | **43,148 seq/s (9.8x)** |
| `extremum_triage` (from JSON spec) | **0** | **58/58** | **28/28** | `1.0000` | PASS / PASS / PASS | 6,990 seq/s | 13,386 seq/s | **98,518 seq/s** |

### 4. Bilingual Emotion Model (`emotion-nlp`, VI + EN, 6 classes, 250 KB `.safetensors`)
Strict split: Train=154, Dev=30, Held-out Test=72, Hard Diagnostics=74 + 6 OOD:
| Model | Held-out Test | Macro-F1 | Hard Diag (74) | Neg | DNeg | Contrast | VI Slang | Sarcasm | Emoji | Domain Slang | OOD Refuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ASCII-BoW-NB (fuzzy)` | 66.7% | 0.665 | 31/74 (41.9%) | 0/12 | 4/10 | 10/16 | 7/12 | 3/8 | 1/10 | 6/6 | 0/6 |
| `Unicode N-gram Only` | 79.2% | 0.791 | 33/74 (44.6%) | 1/12 | 3/10 | 8/16 | 10/12 | 3/8 | 2/10 | 6/6 | 0/6 |
| `Scope Rules Only` | 100.0% | 1.000 | 69/74 (93.2%) | 12/12 | 10/10 | 16/16 | 12/12 | 8/8 | 10/10 | 1/6 | 6/6 |
| **`EmotionNet v2 + KD`** | **100.0%** | **1.000** | **73/74 (98.6%)** | **12/12** | **10/10** | **16/16** | **12/12** | **8/8** | **10/10** | **5/6** | **6/6** |

- **Selective Refusal (`tau=0.620`)**: **100.00%** accuracy on answered test cases, **6/6** OOD refused, **10/10** zero-keyword implicit pragmatic probes safely refused (`None`) for LLM escalation.
- **Throughput**: **2,472 texts/s** (`405 µs/text`), byte-identical MD5 across builds.

### 5. Hybrid Frozen Backbone (`hybrid-freeze-finetune`) & App Shell (`runtime-app-shell`)
- **Hybrid 4-class triage (`N_train=240`, `N_test=2,000`)**: `ScratchMLP` 66.7% -> `HybridFrozenNet (supervised)` **96.3%** -> `HybridFrozenNet (teacher KD)` **98.6%** (**+31.9 pts**, `0.0` backbone drift, `0/7,776` rule errors).
- **Runtime App Shell HTTP `/predict`**: **557.5 req/s** (`p50 = 1.80 ms`, `p95 = 2.13 ms`) serving `.safetensors` (`genlm`, `nkmem`, `tfm`, `tokenized`, `emotion`, `hybrid`) + `.onnx` plugins simultaneously with built-in Web UI and fallback cascade.

---

## Honest Limits
- Rule-written transformers implement exact finite algorithms over fixed vocabulary `0..V-1` and max length `L` (one-hot, no LayerNorm); they do not provide general world knowledge.
- `NeuralKnowledgeReasoner` (`267 KB`) answers ONLY facts compiled into its `W_rel` matrices (or documents passed to `LongContextMemory`); novel world facts and zero-overlap implicit metaphors are **refused (`None`)** so a production system can escalate them to a large LLM instead of hallucinating.
- `LongContextMemory` relies on explicit bridge entities linking distant chunks; pronoun-only coreference across paragraphs requires upstream coreference resolution or an LLM.

---

## License

MIT License — Copyright (c) 2026 **ASA**. See [LICENSE](LICENSE).
