---
name: compile-chatbot
description: Let a large LLM compile a real 2-layer Autoregressive Causal Transformer Chatbot (`Wq, Wk, Wv, Wo, W1, b1, W2, W_lm_head`) into ONE `.safetensors` file (`weightsmith-genlm-v1`) with ZERO SGD — reads open VI+EN prompts, generates token-by-token until `<eos>`, supports dynamic multi-hop KG slots, and refuses OOD (`<refuse>`).
---
Python + NumPy only (zero SGD, zero GPU). Code: `weightsmith/genlm.py`; benchmark: `python3 examples/genlm_and_scale_benchmark.py`.

## How a Large LLM writes an Autoregressive Chatbot's Weights (Zero SGD)
Unlike `tinychat.py` (random-init SGD, ASCII-only, hallucinates), `CompiledCausalLM.compile(skills)` writes exact 2-layer **Causal Transformer** matrices in `< 20 ms`:
- **Layer 1 (2 Causal Attention Heads + Step-Decoder MLP)**:
  - Head 1 (`skill_broadcast`, causal): every generation position `t >= t_sep` attends to `<sep>` and copies the active skill one-hot vector (`0..K-1`, or `K = REFUSE`).
  - Head 2 (`step_counter`, causal): attends uniformly over `[t_sep..t]` (`is_gen == 1`) and copies `is_sep` -> exact `frac_step = 1/(s+1)` for **any prompt length**.
  - MLP 1 (`step_decode`): exact 2-ReLU ramps decode `frac_step` into one-hot `step[s]`.
- **Layer 2 (Compiled Autoregressive Decoder MLP + `W_lm_head`)**:
  - One ReLU AND-unit per `(skill k, step s)`: `relu(skill[k] + step[s] - 1.0)` -> exact next-token logit in `R^V` (`<eos>` at end, `<refuse>` at step 0 for OOD).
- **Autoregressive Decoding**: loops `next_id = argmax(forward_logits(seq)[-1])` token-by-token until `<eos>` or `<refuse>`.
- **Dynamic Grounded Slots**: attach a sparse `NeuralKnowledgeReasoner` (`kg=...`) so replies containing `<ENTITY>`, `<ANSWER>`, `<HOPS>` generate full natural sentences grounded in 1/2/3/4-hop knowledge!

## API
```python
from weightsmith.genlm import CompiledCausalLM

lm = CompiledCausalLM.compile(skills)
lm.save("assistant.safetensors")
loaded = CompiledCausalLM.load("assistant.safetensors")
out = loaded.generate("Người sáng lập hãng sản xuất iPhone sinh ở đâu?", kg=kg)
# -> {"reply": "Suy luận 3 bước cho iPhone: nhà sáng lập sinh tại USA.", "tokens_generated": 14, ...}
```
Serve directly in the Runtime App Shell (`weightsmith-genlm-v1`):
```bash
python3 -m weightsmith.app serve --model bot=assistant.safetensors --port 8080
```

## Measured Benchmarks (`python3 examples/genlm_and_scale_benchmark.py`)
- **Compile time (0 SGD)**: **`15.3 ms`** · **160,498 Transformer params** (`d=51, V=276`) · **`665 KB`** `.safetensors` · **MD5 byte-identical**.
- **Seen dialogue skills**: **`8/8 (100% exact token-by-token)`**.
- **Unseen VI+EN paraphrases**: **`15/16 (93.8% recall, 100.0% precision on answered)`** (1 low-margin politely refused).
- **KG-grounded multi-hop chat**: **`6/6 (100.0%)`** full natural sentences generated token-by-token.
- **OOD / unknown-fact refusal**: **`6/6 (100.0% refused, 0% hallucination)`** (including `"Who won the 2030 World Cup final?"`, `"Dự báo giá Bitcoin ngày mai đi"`).
- **Autoregressive decode speed (CPU)**: **`1,896 tokens/s`**.

## Honest Limits
- Generates from compiled response templates + dynamic grounded slots (`<ANSWER>`, `<ENTITY>`, `<HOPS>`), NOT free-form creative writing (e.g. writing original poetry or essays). Creative/open-ended prompts are cleanly refused (`None`) for Cascade escalation to a large LLM.
- Response length is bounded by `S_max` (longest compiled reply + 1; tested up to `S_max=48`).
