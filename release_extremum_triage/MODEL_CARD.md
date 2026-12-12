# Model Card: `extremum_triage`

## Summary
- **Format**: Weightsmith rule-written Transformer (`V=6`, `L=5`, `causal=False`, `extra=(('frac_hi', 1), ('frac_lo', 1), ('hi_oh', 2), ('lo_oh', 2))`)
- **Architecture**: 2 layer(s), 2 head(s), `d_model=33`
- **Parameters**: 9,248 total (86 non-zero, **99.07% sparse**)
  - Heads: 8,712 (58 nnz) · MLPs: 536 (28 nnz)
- **Determinism (MD5)**: `64c6c7f53b2a2ed8000a6b8d8519bc2f` (38,344 bytes)
- **Verification Gate**: **PASSED**

## Measured Correctness & Mutation Coverage
- **Sequences checked**: 9,330 (44,790 output positions)
- **Wrong / Refused**: **0 wrong**, **0 refused**
- **Output Margin (top1 - top2)**: min `1.000000`, p05 `1.000000`, median `1.000000`
- **Head Mutation Coverage**: **58 / 58** (`missed=0`)
- **MLP Mutation Coverage**: **28 / 28** (`missed=0`)
- **Combined Mutation Coverage**: **86 / 86**
- **Edge & Input Contract Probes**: 10/10 passed

## Precision / Quantization Sensitivity
| Precision | Positions | Wrong | Refused | Min Margin | Gate |
|---|---:|---:|---:|---:|---|
| `fp32` | 44790 | 0 | 0 | 1.000000 | PASS |
| `fp16` | 44790 | 0 | 0 | 1.000000 | PASS |
| `int8` | 44790 | 0 | 0 | 0.984252 | PASS |

## Performance Benchmark (CPU, NumPy)
- **Build time**: 0.664 ms
- **Throughput**: **6,990.1 seq/s** (9,330 seqs in 1.3347 s)
- **Latency**: mean `141.37 us`, p50 `129.58 us`, p95 `196.34 us`, p99 `243.53 us`
- **Peak Python RAM**: 6.66 KB

## Exported Artifacts
- `.safetensors`: `release_extremum_triage/extremum_triage.safetensors`
- `.onnx` (opset 13): `release_extremum_triage/extremum_triage.onnx` (41,589 bytes)
- Standalone C99: `release_extremum_triage/extremum_triage.c` (60,654 bytes)
- PyTorch / HF dir: `release_extremum_triage/pytorch`

## Known Limits (Honest Caveats)
- Fixed vocabulary 0..5 (one-hot, no learned embeddings) and maximum length L=5.
- No LayerNorm/RMSNorm; exact algorithmic rule only (does not generalize to open-ended natural language).
- Inputs exceeding length L or tokens outside 0..V-1 raise ValueError; ambiguous logits (margin < 0.5) output -1 (refusal).
