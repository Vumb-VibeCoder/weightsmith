---
name: compose-transformer
description: Compose multi-layer, multi-head rule-written transformers safely with declarative subspace allocation, parallel MLPs, residual block clearing, and reusable algorithmic blocks.
---
NumPy only. Run from repo root. Code: `weightsmith/compose.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## When to use
Use when a task requires stacking 2+ layers, running multiple heads or MLPs in parallel in one layer, reusing intermediate residual blocks, or combining primitives without manual index collisions.

## API
- `Composer(V, L, causal=False)`:
  - `c.alloc(name, size)` -> allocates a unique extra subspace before locking layout (raises on duplicate name or post-lock allocation).
  - `c.lay` -> locks and returns the `Layout`.
  - `c.add_layer(heads=[...], mlp=None)` -> appends one transformer layer.
  - `c.build()` -> returns `weightsmith.tfm.Net`.
- `concat_mlps(*mlps)` -> merges multiple independent `(W1, b1, W2)` MLPs in parallel inside one layer.
- `clear_block_mlp(lay, block)` -> exact residual cancellation (`W1=I, b1=0, W2=-I`) to zero a non-negative intermediate block for safe reuse in deeper layers.
- Reusable blocks:
  - `compare_head(lay, cmp=">"|"<", dst="frac", big=30.0)`: bidirectional head writing `1 / (#{j : tok[j] <cmp> tok[i]} + 1)` into `dst[0]` with minimal non-zero keys.
  - `threshold_flag_mlp(lay, frac_block, flag_block)`: 1-unit ReLU turning `frac == 1` into `1.0` (`frac <= 0.5 -> 0.0`).
  - `broadcast_flagged_tok_head(lay, flag_block, dst, big=30.0)`: uses `2*BIG` on `flag_block` so Layer 2 can attend directly to peak `frac == 1.0` (gap >= `BIG` over `<= 0.5` and BOS) without needing a Layer-1 threshold MLP. Handles ties cleanly because tied extrema share the exact same token.
  - `pair_mlp(lay, src_a, src_b, dst, fn, domain_filter=None)`: general 2-block AND-MLP; use `domain_filter` to drop unreachable pairs (keeps 100% MLP mutation coverage).
- Built-in composed recipes:
  - `global_max_val_model(V, L)`: 2-layer attention-only (0-MLP), `out[i] = max(seq)` for all `i` (ties & len `1..L`).
  - `span_model(V, L)`: 2-layer, 4-head, 1-MLP, `out[i] = max(seq) - min(seq)` for all `i` (ties & len `1..L`).

## Design rules learned from benchmarks
1. **Skip unnecessary threshold MLPs**: if Layer 2 only needs to route to positions with `frac == 1.0` vs `<= 0.5`, scale `Wq` by `2 * BIG` in Layer 2 instead of adding a Layer-1 ReLU flag (cuts a subspace and an entire MLP, and eliminates dead MLP bias weights).
2. **Prune unreachable MLP pairs**: in `span_model`, `max >= min` always holds; setting `domain_filter=lambda hi, lo: hi >= lo` cut MLP units from `V^2 = 36` to `V(V+1)/2 = 21` and raised MLP mutation coverage to `84/84` (100%).

## Measured (examples/full_stack_benchmark.py, V=6, L=5, all lengths 1..5)
- `global_max_val(6, 5)`: 2 layers, 2 heads, 0 MLPs (`d=28`), **9,330 seqs / 44,790 pos -> 0 wrong**, min margin `1.0`, Head mut `47/48` (1 BOS margin guard).
- `span_model(6, 5)`: 2 layers, 4 heads, 1 MLP (`d=41`, 99.37% sparse), **9,330 seqs / 44,790 pos -> 0 wrong**, min margin `1.0`, Head mut `94/96`, MLP mut **84/84 (100%)**.
- `clear_block_mlp`: max residual after zeroing = `0.0`.

## Limits
Residual dimension `d` grows linearly with allocated blocks; `pair_mlp` grows as `O(V^2)`. `clear_block_mlp` assumes non-negative block activations (ReLU identity on `[0, inf)`).
