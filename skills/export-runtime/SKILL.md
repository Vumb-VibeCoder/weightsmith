---
name: export-runtime
description: Export any weightsmith.tfm.Net to standalone production runtimes with zero export-time dependencies: ONNX binary (opset 13), native C99 source (gcc -O3), and PyTorch/HuggingFace package.
---
NumPy only to export (no `torch` or `onnx` required). Run from repo root. Code: `weightsmith/runtime_export.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## API
- `export_onnx(net, path)` -> pure-Python ONNX proto2 binary serializer (IR v7, opset 13).
  - Graph I/O: input `tokens: int64[N]` (BOS is prepended inside the graph!) -> outputs `logits: float32[N, V]` and `pred: int64[N]` (includes the `< 0.5` refusal check inside the graph via `TopK` + `Where`).
  - Supports both bidirectional (`causal=False`) and causal (`causal=True`) multi-layer models.
- `export_c(net, path)` -> standalone zero-dependency C99 file with embedded `float32` weights + CLI (`./model 3 5 1 5 2` and `./model --batch`).
  - Compile: `gcc -O3 <path> -lm -o model_bin`.
- `export_pytorch(net, out_dir)` -> writes HuggingFace-style `config.json`, `model.safetensors`, and standalone `model.py` (`WeightsmithTorchTransformer.from_pretrained(dir)` using pure-Python safetensors loader fallback).

## Steps
1. Export with `export_onnx`, `export_c`, and/or `export_pytorch`.
2. Cross-check exported runtime outputs against NumPy `Net` on ALL sequences (for small `V, L`) or >= 1,000 random sequences: require `0` prediction mismatches and `max_logit_diff < 1e-5`.
3. Measure throughput and latency on the target runtime.

## Measured (examples/full_stack_benchmark.py, verified on ALL 7,776 len-5 sequences)
| Model | NumPy | Native C99 (`gcc -O3`) | ONNX Runtime (opset 13) | PyTorch Export |
|---|---|---|---|---|
| `max_v6_l5` | 11,997 seq/s | **219,365 seq/s (18.3x)** · 0/7,776 diff | 5,328 seq/s · 0/7,776 diff (`max_diff=1.87e-12`, 16.5 KB) | valid AST · 13.7 KB |
| `span_v6_l5` | 4,280 seq/s | **45,284 seq/s (10.6x)** · 0/7,776 diff | 2,442 seq/s · 0/7,776 diff (`max_diff=5.61e-13`, 120.3 KB) | valid AST · 116.4 KB |

Also verified on causal models via ONNX Runtime: `shift_model` (`max_diff=4.68e-13`), `induction_model` (`max_diff=9.93e-09`, exact refusal `-1` agreement).

## Limits
Exported weights are dense `float32` (sparse rule matrices are not compressed into sparse kernels). ONNX single-sequence per-call throughput has Python/ORT dispatch overhead; batching or C99 gives peak CPU speed. PyTorch runtime execution requires `torch` installed on the target host.
