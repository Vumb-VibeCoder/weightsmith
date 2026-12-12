---
name: package-and-benchmark
description: Run a release-gated pipeline that verifies, benchmarks (throughput, latency p50/p95/p99, RAM, sparsity, MD5), exports all runtimes, and generates MODEL_CARD.md + report.json.
---
NumPy only. Run from repo root. Code: `weightsmith/benchmark.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## When to use
Use as the final step before delivering any rule-written model. Never deliver weights without measured benchmark evidence and a generated `MODEL_CARD.md`.

## API
- `param_stats(net)` -> layers, heads, `d_model`, total/non-zero head & MLP params, sparsity %.
- `benchmark_net(make, seqs, warmup=50, latency_samples=500)` -> `build_ms`, `throughput_seq_s` (measured unprofiled), `latency_mean/p50/p95/p99_us`, `peak_ram_kb` (measured in a separate `tracemalloc` pass), `params`.
- `package_model(name, make, seqs, ref, pos, out_dir, mut_seqs=None, limits=None, require_full_mutation=False)`:
  1. Runs `verify_all` (exhaustive accuracy, margin audit, head+MLP mutation, `fp32/fp16/int8` quantization, edge probes, 2x MD5).
  2. **Refuses to release** (`RuntimeError`) if any verification gate fails (verified by sabotage test: zeroing 1 MLP weight blocks release).
  3. Benchmarks speed & memory.
  4. Writes complete release directory:
     - `<name>.safetensors`
     - `<name>.onnx` (opset 13)
     - `<name>.c` (standalone C99)
     - `pytorch/` (`config.json`, `model.safetensors`, `model.py`)
     - `MODEL_CARD.md` (measured tables + explicit caveats)
     - `report.json` (machine-readable metrics)

## Measured (examples/full_stack_benchmark.py)
- `max_v6_l5`: 1 layer, 1 head, `d=28`, 3,250 params (35 nnz, **98.92% sparse**), 13.7 KB `.safetensors`, **100% mutation (29/29 H + 6/6 M)**, released cleanly.
- `span_v6_l5`: 2 layers, 4 heads, `d=41`, 28,639 params (180 nnz, **99.37% sparse**), 116.3 KB `.safetensors`, **94/96 H + 84/84 M**, released cleanly.
- Sabotage test (1 zeroed MLP weight): **blocked by release gate (`RuntimeError`)**.

## Limits
Latency numbers depend on host CPU and single-thread NumPy BLAS overhead; use the exported C99 binary (`export-runtime`) when low-latency CPU throughput matters (10x-18x faster on small `d`).
