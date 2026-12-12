---
name: compile-transformer
description: Compile a short declarative JSON spec (RASP-lite) directly into verified transformer weights, full Head+MLP mutation tests, benchmarks, ONNX/C99/PyTorch runtimes, TokenizedNet bundle, and MODEL_CARD.md in ONE CLI command — zero hand-written matrices.
---
NumPy only. Run from repo root. Code: `weightsmith/spec_compile.py`.

## When to use (preferred over hand-writing matrices)
Whenever a sequence task can be expressed by composing comparisons, counts, extremum broadcasts, positional shifts, or finite token-pair functions, write a 10-line JSON spec and run **one command** instead of manually indexing `Wq/Wk/Wv/Wo/W1/b1/W2`.

## One-command CLI
```bash
python3 -m weightsmith.spec_compile my_task.spec.json -o release_dir/ --strict-mutation
```
What the command automatically runs:
1. Allocates subspaces (`Composer`) and schedules ops into minimal `(heads -> mlp)` layers.
2. Emits exact `Wq, Wk, Wv, Wo, W1, b1, W2` matrices (no training, deterministic).
3. Verifies exhaustively (up to 15,000 sequences across `min_len..L`) against an **independent pure-Python interpreter** of the spec.
4. Runs `verify_all`: full Head + MLP mutation test, logit margin audit, `fp32/fp16/int8` quantization check, edge probes, and 2x MD5 determinism.
5. Refuses to write release files if any gate fails (and with `--strict-mutation`, refuses if any head or MLP weight is dead/redundant).
6. Exports `<name>.safetensors`, `<name>.tokenized.safetensors` (if `tokenizer` is set), `<name>.onnx`, `<name>.c`, `pytorch/`, `MODEL_CARD.md`, and `report.json`.

## Spec schema (`spec.json`)
```json
{
  "name": "extremum_triage",
  "V": 6,
  "L": 5,
  "causal": false,
  "tokenizer": ["P0", "P1", "P2", "P3", "P4", "P5"],
  "out_labels": ["MID", "MAX", "MIN", "FLAT"],
  "ops": [
    {"op": "count_cmp", "cmp": ">", "out": "frac_hi"},
    {"op": "count_cmp", "cmp": "<", "out": "frac_lo"},
    {"op": "is_peak", "from": "frac_hi", "out": "hi_oh"},
    {"op": "is_peak", "from": "frac_lo", "out": "lo_oh"},
    {"op": "pair_map", "a": "hi_oh", "b": "lo_oh",
     "expr": "3 if (a == 1 and b == 1) else (1 if a == 1 else (2 if b == 1 else 0))",
     "out": "out"}
  ]
}
```
Optional fields: `"min_len"` (default `1`), `"check_pos_start"` (default `0`, set `1` for causal `prev` tasks like `addmod`).

## Supported ops
- Attention ops:
  - `{"op": "count_cmp", "cmp": ">" | "<" | "==", "out": "<blk>"}`: writes `1 / (#{j : tok[j] <cmp> tok[i]} + 1)` into scalar `<blk>`.
  - `{"op": "broadcast_peak", "from": "<frac_blk>", "out": "<blk>"}`: attends to peak `from == 1.0` (`2*BIG`) and copies `tok` into `<blk>`.
  - `{"op": "pos_copy", "target": "prev" | "prev2" | "reverse", "src": "tok", "out": "<blk>"}`: positional attention head.
  - `{"op": "match_copy", "q": "<blk>", "k": "<blk>", "v": "<blk>", "out": "<blk>"}`: content-match head.
- MLP ops:
  - `{"op": "is_peak", "from": "<frac_blk>", "out": "<blk>"}`: 2-unit ReLU (`frac==1 -> [0,1]`, `frac<=0.5 -> [1,0]`).
  - `{"op": "count_decode", "from": "frac", "out": "out"}`: decodes `1/(c+1)` into `out[c]` for `c=1..L` (needs `L < V`).
  - `{"op": "pair_map", "a": "<blkA>", "b": "<blkB>", "expr": "<safe_expr>", "filter": "<opt_expr>", "out": "<blk>"}`: safe AST evaluator (`+ - * // %`, `min/max/abs`, comparisons, ternary `if/else`, `a, b, V, L`). Use `filter` to drop unreachable pairs for 100% MLP mutation coverage.
  - `{"op": "unary_map", "a": "<blkA>", "expr": "<safe_expr>", "out": "<blk>"}`: 1-block lookup MLP.

## Limits
Compiles exact algorithmic rules only (one-hot `0..V-1`, max length `L`, no LayerNorm). For noisy/fuzzy/natural-language components, compile the exact core here and freeze it as the backbone in `skills/hybrid-freeze-finetune`.
