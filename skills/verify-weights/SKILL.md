---
name: verify-weights
description: Exhaustively verify rule-written transformer weights beyond head-only checks: full Head + MLP mutation testing, logit margin audits, fp32/fp16/int8 quantization checks, and input-contract + MD5 determinism probes.
---
NumPy only. Run from repo root. Code: `weightsmith/verify.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## Why this skill exists
`weightsmith.tfm.mutation_test` only mutates attention head matrices (`Wq, Wk, Wv, Wo`) and never checks MLP weights (`W1, b1, W2`), output margins, or low-precision degradation. Use `verify-weights` before shipping any rule-written model.

## API
- `mutation_test_full(make, seqs, ref, pos, include_heads=True, include_mlp=True)` -> dict with `head_caught`, `head_total`, `head_missed`, `mlp_caught`, `mlp_total`, `mlp_missed`, `caught`, `total`, `all_caught`.
  - `make()` takes no args and returns a fresh `Net`; `ref(seq, i) -> int`; `pos(n) -> iterable[int]`.
  - `head_missed` entries: `(layer, head, "Q"|"K"|"V"|"O", (row, col))`. `mlp_missed` entries: `(layer, "W1"|"b1"|"W2", idx_tuple)`.
- `margin_audit(net, seqs, pos=None)` -> dict with `min_margin`, `p05_margin`, `median_margin`, `max_margin`, `refused`, `worst_case=(seq, i, margin)`.
- `quantization_check(net, seqs, ref, pos, modes=("fp32", "fp16", "int8"))` -> per-mode `total`, `wrong`, `refused`, `accuracy`, `min_margin`, `pass`.
- `edge_probe(make)` -> verifies rejection of `len > L`, `tok == V`, `tok < 0`, `float`, `bool`, `str`, acceptance of `[]`, byte-identical 2x MD5, `extra` round-trip, and reload equivalence.
- `verify_all(make, seqs, ref, pos, mut_seqs=None, quant_modes=("fp32", "fp16", "int8"))` -> unified gate dict (`passed: bool`).

## Steps
1. Run `verify_all` on the FULL domain for small `(V, L)` (all lengths `1..L`, not just `L`).
2. Inspect every entry in `head_missed` and `mlp_missed`:
   - Drop dead/unused weights (e.g. unreachable `(max < min)` pairs in `pair_mlp`, or unused token keys in `compare_head`).
   - If a missed entry protects margin (`1.0` vs `0.5`) rather than argmax label (e.g. BOS query for `tok=0` in `global_max_val`), keep it and document why.
3. Verify `min_margin >= 0.9` in `fp32` and check `fp16` / `int8` survival before quantizing.

## Measured (examples/full_stack_benchmark.py, V=6, L=5, all 9,330 seqs / 44,790 pos)
| Model | Wrong | Head Mut | MLP Mut | Min Margin | fp32 / fp16 / int8 |
|---|---:|---:|---:|---:|---|
| `max_model(6,5)` | 0 | 29/29 | 6/6 | 1.0000 | PASS / PASS / PASS |
| `count_model(6,5)` | 0 | 20/20 | 34/44 | 1.0000 | PASS / PASS / PASS |
| `global_max_val(6,5)` | 0 | 47/48 | 0/0 | 1.0000 | PASS / PASS / PASS |
| `span_model(6,5)` | 0 | 94/96 | 84/84 | 1.0000 | PASS / PASS / PASS |

## Limits
Single-weight zeroing catches dead weights and brittle entries, not correlated two-weight cancellations. Quantization check simulates symmetric per-tensor `int8` dequantization (not integer-only kernel arithmetic).
