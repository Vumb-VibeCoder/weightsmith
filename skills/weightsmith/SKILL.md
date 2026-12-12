---
name: weightsmith
description: Compile a rule-based task (arithmetic, comparisons, boolean/business rules) into verified neural-net weights (.safetensors) with no training and no randomness. Use when the user wants a model/weights for a task whose behaviour can be stated as an exact rule. NOT for fuzzy tasks (language, sentiment, knowledge) - use training there.
---

# weightsmith: task -> verified weights

Requires Python 3 and NumPy (`pip install numpy`).

## Decide first (Router + Multi-Skill Pipelines)
All 25 skills are organized into **5 end-to-end pipelines** with clean `.safetensors` metadata handoffs:

### Pipeline A — Algorithmic Sequence Transformer (1-command, 0 training, 100% verified)
`compile-transformer` (JSON spec -> weights) -> `verify-weights` (Head+MLP mutation + margins + `fp16/int8`) -> `build-tokenizer` (single-file `TokenizedNet`) -> `export-runtime` (ONNX/C99/PyTorch) -> `package-and-benchmark` (`MODEL_CARD.md`) -> `runtime-app-shell` (HTTP API / Web UI / REPL).
- Need custom low-level heads/MLPs not in `spec_compile`? Start with `write-transformer` + `compose-transformer`, then pass the `Net` into `verify-weights` and `package-and-benchmark`.

### Pipeline B — Bilingual Emotion & Sentiment NLP (VI + EN, refusal cascade)
`emotion-nlp` (frozen Compositional Scope Backbone + scope-gated learned n-grams + optional LLM-teacher KD + DEV refusal calibration) -> `runtime-app-shell` (`PluginHost.predict(..., fallback=llm)` escalates ONLY refused/implicit cases).
- Simple English binary sentiment or exact key-value fact lookup? Use `compile-from-data`.

### Pipeline C — Compiled Autoregressive Chatbot, Open-Language, Long-Context (20k+ words) & Sparse Multi-Hop KG
- **Compiled Autoregressive Causal Transformer Chatbot (zero SGD, token-by-token generation)** -> `compile-chatbot` (`weightsmith/genlm.py`, `weightsmith-genlm-v1`, optional KG slot grounding) -> `runtime-app-shell`.
- Open-language paraphrases, implicit commonsense & 1-4 hop world-knowledge reasoning (O(|Edges|) Sparse CSR scaling to 20,000+ entities) -> `compile-knowledge-reasoner` (`weightsmith/nkmem.py`, `weightsmith-nkmem-v1`) -> `runtime-app-shell`.
- Arbitrarily long documents (1k-50k+ words) & multi-hop cross-document needle QA -> `long-context-memory` (`LongContextMemory`, `O(N)` linear-time entity-anchored multi-hop retrieval + 0%-hallucination refusal).

### Pipeline D — Analytic Zero-SGD Deep Weight Synthesis & Hybrid Models
- **Analytic Zero-SGD / Zero-Data Deep Weight Synthesis (up to 1.1M+ params, 0 backprop)** -> `synthesize-weights` (`weightsmith/synth.py`, `weightsmith-synth-v1`; automatically documents when to switch to Backprop for hidden high-order feature selection).
- Frozen rule backbone + trained/distilled head -> `compile-transformer` / `compose-transformer` -> `hybrid-freeze-finetune` -> `runtime-app-shell`.
- For syntax/cue detection on UD data: `hybrid-cues`.

### Pipeline E — Exact Boolean/Arithmetic IR, FSMs & Direct Weight Editing
- Arithmetic/comparison/boolean rules -> `compile-weights` (IR below) -> `export-weights`.
- State machines / format validators -> `compile-fsm`.
- Small trained toy LM + rank-one surgical fixes -> `train-from-scratch` / `build-tiny-llm` -> `direct-weight-edit` -> `eval-gate` -> `self-improve-loop`.

Quick routing:
- Synthesize 10K–1.1M+ deep MLP weights analytically without SGD (or check if Backprop is needed)? -> `skills/synthesize-weights`.
- Build a small autoregressive token-generating chatbot by compiling weights directly (no SGD)? -> `skills/compile-chatbot`.
- Sequence algorithm (max, min, count, span, extremum triage, shift, reverse, addmod)? -> `skills/compile-transformer`.
- Emotion / sentiment (Vietnamese or English, negation, contrast, slang, sarcasm, emoji)? -> `skills/emotion-nlp`.
- Open-language paraphrases / implicit commonsense / sparse multi-hop world-knowledge QA (up to 20k+ entities)? -> `skills/compile-knowledge-reasoner`.
- Long documents (1,000-50,000+ words) / multi-hop cross-doc retrieval? -> `skills/long-context-memory`.
- Serve / demo / cascade ANY produced `.safetensors` or `.onnx` model? -> `skills/runtime-app-shell`.
- Unbounded creative writing or unknown world facts not compiled into KG/context? -> refuse locally (`refused=True`) and cascade to a large LLM; never fabricate.

## Steps (repo root = directory containing `weightsmith/`; run with `PYTHONPATH=<repo root>`)
1. Write the task as an IR file `prog.ir`. Grammar (one statement per line, `#` comments):
   - `input NAME BITS` : unsigned integer input, bit i = `NAME[i]`, LSB first.
   - `W = ADD X Y` : X, Y same width -> W has width+1 (last bit = carry).
   - `W = GE X K` : 1-bit word, 1 iff X >= K (needs 0 < K < 2^width).
   - `W = GEW X Y` : 1 bit, X >= Y (same width). `W = MUX S X Y` : X if 1-bit S else Y (X and Y must have the SAME width). `W = CONST V N` : the N-bit constant V (after at least one input). `W = ZEXT X N` : zero-extend X to N bits (needed e.g. to MUX a sum with an n-bit word). `W = MUL X Y` : same width >= 2, result 2n bits. These and CONST/ZEXT have no structural proof, so programs using them need <= 16 input bits (checked exhaustively).
   - `bit F = EXPR` : EXPR uses `& | ^ ~ ( )` over bits like `a[0]`, `s[4]`, `big[0]` (bits of any earlier word, including macro results). Max 8 distinct bits recommended (compiled via Quine-McCluskey).
   - A `bit` name is also a 1-bit word, so it can be a MUX selector (`m0 = bit` style: `bit m0 = mode[0]`, then `r = MUX m0 X Y`). `bit F = out[0]` (a plain copy) is valid.
   - Selecting among 4 modes: `bit lo = mode[0]`, `bit hi = mode[1]`, `u = MUX lo m1 m0`, `v = MUX lo m3 m2`, `r = MUX hi v u`.
   - `ZEXT X N` needs N >= width of X (N equal is a no-op). `CONST V N` needs 0 <= V < 2^N. To double, use `ADD a a` (cheaper than MUL).
   - `output NAME ...` : words/bits to read out, in order.
   `ADD` of two n-bit inputs gives n+1 bits, so for `p+q <= 40` use `GE s 41` (any K below 2^(n+1)). Range check example: `lo = GE s 10` / `hi = GE s 41` / `bit ok = lo[0] & ~hi[0]`.
2. `python -m weightsmith compile prog.ir -o model.safetensors`
   It prints one JSON line: units, depth and the proofs (matrices_realize_graph, gadgets_exact, instances_match, ripple_wiring, ge_chain, fanin_scale_ok, plus `exhaustive` when inputs <= 16 bits). If any proof is false it refuses to write weights: fix the IR, do not bypass (`--allow-unproven` is for debugging only).
3. `python -m weightsmith run model.safetensors a=3 b=5` -> JSON of outputs. In Python: `from weightsmith.cli import run_file; run_file(path, a=3, b=5)` (keyword args named like the `input` lines, returns a dict). `info` shows metadata including the embedded program. For many calls load once: `from weightsmith.cli import Model; m = Model(path); m(a=3, b=5)`.
4. ALWAYS cross-check against an independent Python reference on the whole input domain (or >=1000 random + edge cases if > 2^20 inputs), through `weightsmith.cli.Model`. Report: number of cases, mismatches, units, depth, proofs.

## Report honestly
State the proofs that are machine-checked vs assumed (see `skills/compile-weights`), the cost (units grow linearly with width for ADD (quadratically for MUL); dense matrices still grow ~n^2), and that the model implements exactly the rule: it does not generalize beyond it and knows nothing else.
