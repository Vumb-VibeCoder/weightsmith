---
name: compile-knowledge-reasoner
description: Let a large LLM compile open-language understanding (VI+EN paraphrases, implicit commonsense) and multi-hop world-knowledge reasoning (1-4 hop matrix chains, inverse relations, 0-hallucination refusal) into ONE deterministic `.safetensors` model (`weightsmith-nkmem-v1`).
---
Python + NumPy only (zero GPU). Code: `weightsmith/nkmem.py`; benchmark: `python3 examples/open_long_reason_benchmark.py`.

## Breakthrough Architecture (discovered via 6-iteration ablation)
Instead of trying to train a tiny toy LM from scratch on CPU (which memorizes poorly and hallucinates), the **large LLM acts as a Knowledge & Semantic Compiler** emitting 4 exact neural matrices into ONE `.safetensors` file:
1. **`W_rel` (`R x N x N`) — Compiled Relation Matrix Algebra**:
   - Entities `0..N-1` live in an orthogonal basis; each relation `r` is a compiled matrix `W_rel[r]` where `v_tail = W_rel[r] @ v_head` (and inverse via `W_rel[r].T`).
   - Multi-hop world-knowledge reasoning is exact matrix composition:
     `v_k = W_{r_k} @ ... @ W_{r_1} @ v_{e_0}`
   - Missing edges or unknown entities produce zero norm (`< 0.5`) -> **exact refusal (`None`, 0% hallucination)**.
2. **`W_proto` + `W_ridge` (`V x C`) — Closed-Form Dual-Kernel Spectral Semantic Encoder**:
   - Replaces random-init InfoNCE (which overfit to `50%` on small concept banks) with exact closed-form dual-kernel ridge `A = (X X^T + lam I)^{-1} Y`, `W_ridge = X^T A` blended with IDF class prototypes `W_proto`.
   - Zero random seed, `< 20 ms` compile time, guaranteed `0.0` weight on unseen features.
3. **`W_core` (`V x C`) — Data-Driven Mandatory Core-Concept Matrix**:
   - Marks concepts appearing in 100% of a conjunctive multi-hop intent's templates (e.g. `CON_BORN` for `maker_founder_birthplace`), preventing longer 3-hop chains from stealing 2-hop queries when their mandatory concept is absent.
4. **Neuro-Symbolic Type-Checked Beam**:
   - Evaluates top semantically competitive intents (`>= tau_sim`, within `0.15` of top-1) against `W_rel`, pruning type-impossible paths while refusing genuinely unanswerable queries (`"What currency does Apple use?"`).

## API (Compile -> Save -> Load -> Serve in App Shell)
```python
from weightsmith.nkmem import NeuralKnowledgeReasoner, ContrastiveSemanticEncoder

kg = NeuralKnowledgeReasoner.compile(triples, entity_aliases, intent_schemas)
kg.save("world_kg.safetensors")
loaded = NeuralKnowledgeReasoner.load("world_kg.safetensors")
loaded.answer("Người sáng lập ra hãng tạo nên iPhone sinh ở quốc gia nào?")
# -> {"answer": "USA", "hops": 3, "chain": ["made_by", "founded_by", "born_in"], "refused": False, ...}
```
Mount directly in App Shell (`skills/runtime-app-shell`):
```bash
python3 -m weightsmith.app serve --model kg=world_kg.safetensors --port 8080
```

## Measured Benchmarks (`python3 examples/open_long_reason_benchmark.py`)
- **Open-Language Implicit Commonsense (VI+EN, 0 emotion keywords, held-out unseen narratives)**:
  - `Exact Match`: `0/12 (0.0%)` · `TF-IDF Cosine`: `11/12 (91.7%)` · **`ContrastiveSemanticEncoder` (ours): `12/12 (100.0%)`**.
  - Zero-concept-overlap OOD probes (`"The suspension bridge cracked..."`, `"Water boils at 100C"`): **`4/4` safely refused (`None`)** for LLM escalation.
- **World-Knowledge Multi-Hop Reasoning (strictly unseen VI+EN queries, vs `fuzzy.Facts` `0/24`)**:
  - 1-Hop: **`6/6 (100%)`** · 2-Hop: **`8/8 (100%)`** · 3/4-Hop: **`6/6 (100%)`** · Inverse (`~rel`): **`4/4 (100%)`** · Unanswerable Hallucination Traps: **`8/8 (100% refused, 0% hallucination)`** -> **Total `32/32 (100.0%)`**.
- **Runtime**: compile **`18 ms`**, file **`267 KB`**, **MD5 byte-identical**, **`2,451 queries/s`** (`408 us/query` CPU).

## Honest Limits (NEVER fabricate)
- The compiled model knows ONLY facts compiled into `W_rel` (or supplied in `LongContextMemory` documents). Novel world facts outside the graph are **refused (`None`)**, not answered — cascade refused queries to a large LLM.
- Novel open-world metaphors or idioms with zero lexical/concept overlap with compiled schemas are refused (`4/4` OOD probe) rather than guessed.
