"""Release packaging, performance benchmarking, and auto Model Card generation for weightsmith.

Provides a single gated release pipeline:
  build -> verify (exhaustive + head/MLP mutation + margins + quantization + edges)
        -> benchmark (latency p50/p95/p99, throughput, peak RAM, sparsity, MD5)
        -> export (.safetensors, .onnx, .c, PyTorch config/model.py)
        -> write MODEL_CARD.md & report.json
Refuses to release if any verification gate fails.
"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from .runtime_export import export_c, export_onnx, export_pytorch
from .tfm import Net
from .verify import verify_all


def param_stats(net: Net) -> dict:
    head_tot = head_nnz = mlp_tot = mlp_nnz = 0
    for ly in net.layers:
        for ws in ly["heads"]:
            for w in ws:
                head_tot += int(w.size)
                head_nnz += int(np.count_nonzero(w))
        if ly.get("mlp") is not None:
            for w in ly["mlp"]:
                mlp_tot += int(w.size)
                mlp_nnz += int(np.count_nonzero(w))
    tot = head_tot + mlp_tot
    nnz = head_nnz + mlp_nnz
    return {
        "layers": len(net.layers),
        "heads": sum(len(ly["heads"]) for ly in net.layers),
        "d_model": net.lay.d,
        "head_params": head_tot,
        "head_nnz": head_nnz,
        "mlp_params": mlp_tot,
        "mlp_nnz": mlp_nnz,
        "total_params": tot,
        "total_nnz": nnz,
        "sparsity_pct": round(100.0 * (1.0 - nnz / tot), 2) if tot else 0.0,
    }


def benchmark_net(make, seqs, warmup: int = 50, latency_samples: int = 500) -> dict:
    """Benchmark build time, latency percentiles (us), throughput (seq/s), and peak memory (KB)."""
    t0 = time.perf_counter()
    net = make()
    build_ms = (time.perf_counter() - t0) * 1000.0

    n_seqs = len(seqs)
    for i in range(min(warmup, n_seqs)):
        net(seqs[i])

    # Throughput over all sequences (unprofiled so tracemalloc overhead does not distort seq/s)
    t0 = time.perf_counter()
    for s in seqs:
        net(s)
    total_s = time.perf_counter() - t0

    # Peak Python memory in a separate short pass
    tracemalloc.start()
    for s in seqs[:min(200, n_seqs)]:
        net(s)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Per-sequence latency distribution
    step = max(1, n_seqs // max(1, latency_samples))
    sampled = seqs[::step][:latency_samples]
    lats_us = []
    for s in sampled:
        ts = time.perf_counter()
        net(s)
        lats_us.append((time.perf_counter() - ts) * 1e6)
    arr = np.array(lats_us, dtype=np.float64)

    return {
        "build_ms": round(build_ms, 3),
        "num_seqs": n_seqs,
        "total_s": round(total_s, 4),
        "throughput_seq_s": round(n_seqs / total_s, 1) if total_s > 0 else 0.0,
        "latency_mean_us": round(float(arr.mean()), 2),
        "latency_p50_us": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_us": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_us": round(float(np.percentile(arr, 99)), 2),
        "peak_ram_kb": round(peak_bytes / 1024.0, 2),
        "params": param_stats(net),
    }


def generate_model_card(name: str, net: Net, verify_rep: dict, bench_rep: dict, exports: dict, limits: list[str]) -> str:
    ps = bench_rep["params"]
    mut = verify_rep["mutation"]
    mgn = verify_rep["margins"]
    q = verify_rep["quantization"]
    q_rows = "\n".join(
        f"| `{mode}` | {r['total']} | {r['wrong']} | {r['refused']} | {r['min_margin']:.6f} | {'PASS' if r['pass'] else 'FAIL'} |"
        for mode, r in q.items()
    )
    lim_bullets = "\n".join(f"- {x}" for x in limits)
    return f"""# Model Card: `{name}`

## Summary
- **Format**: Weightsmith rule-written Transformer (`V={net.V}`, `L={net.L}`, `causal={net.causal}`, `extra={net.extra}`)
- **Architecture**: {ps['layers']} layer(s), {ps['heads']} head(s), `d_model={ps['d_model']}`
- **Parameters**: {ps['total_params']:,} total ({ps['total_nnz']} non-zero, **{ps['sparsity_pct']}% sparse**)
  - Heads: {ps['head_params']:,} ({ps['head_nnz']} nnz) · MLPs: {ps['mlp_params']:,} ({ps['mlp_nnz']} nnz)
- **Determinism (MD5)**: `{verify_rep['edges']['md5']}` ({verify_rep['edges']['file_bytes']:,} bytes)
- **Verification Gate**: **{'PASSED' if verify_rep['passed'] else 'FAILED'}**

## Measured Correctness & Mutation Coverage
- **Sequences checked**: {verify_rep['sequences']:,} ({verify_rep['positions']:,} output positions)
- **Wrong / Refused**: **{verify_rep['wrong']} wrong**, **{verify_rep['refused']} refused**
- **Output Margin (top1 - top2)**: min `{mgn['min_margin']:.6f}`, p05 `{mgn['p05_margin']:.6f}`, median `{mgn['median_margin']:.6f}`
- **Head Mutation Coverage**: **{mut['head_caught']} / {mut['head_total']}** (`missed={len(mut['head_missed'])}`)
- **MLP Mutation Coverage**: **{mut['mlp_caught']} / {mut['mlp_total']}** (`missed={len(mut['mlp_missed'])}`)
- **Combined Mutation Coverage**: **{mut['caught']} / {mut['total']}**
- **Edge & Input Contract Probes**: {sum(verify_rep['edges']['checks'].values())}/{len(verify_rep['edges']['checks'])} passed

## Precision / Quantization Sensitivity
| Precision | Positions | Wrong | Refused | Min Margin | Gate |
|---|---:|---:|---:|---:|---|
{q_rows}

## Performance Benchmark (CPU, NumPy)
- **Build time**: {bench_rep['build_ms']} ms
- **Throughput**: **{bench_rep['throughput_seq_s']:,.1f} seq/s** ({bench_rep['num_seqs']:,} seqs in {bench_rep['total_s']} s)
- **Latency**: mean `{bench_rep['latency_mean_us']} us`, p50 `{bench_rep['latency_p50_us']} us`, p95 `{bench_rep['latency_p95_us']} us`, p99 `{bench_rep['latency_p99_us']} us`
- **Peak Python RAM**: {bench_rep['peak_ram_kb']} KB

## Exported Artifacts
- `.safetensors`: `{exports.get('safetensors', '')}`
- `.onnx` (opset 13): `{exports.get('onnx', {}).get('path', '')}` ({exports.get('onnx', {}).get('bytes', 0):,} bytes)
- Standalone C99: `{exports.get('c', {}).get('path', '')}` ({exports.get('c', {}).get('bytes', 0):,} bytes)
- PyTorch / HF dir: `{exports.get('pytorch', {}).get('dir', '')}`

## Known Limits (Honest Caveats)
{lim_bullets}
"""


def package_model(
    name: str,
    make,
    seqs,
    ref,
    pos,
    out_dir: str,
    mut_seqs=None,
    limits: list[str] | None = None,
    require_full_mutation: bool = False,
) -> dict:
    """End-to-end gated release packager. Refuses to write release artifacts if verification fails."""
    vrep = verify_all(make, seqs, ref, pos, mut_seqs=mut_seqs)
    if not vrep["passed"]:
        raise RuntimeError(f"Release gate FAILED for {name}: wrong={vrep['wrong']}, refused={vrep['refused']}, edges={vrep['edges']['checks']}")
    if require_full_mutation and not vrep["mutation"]["all_caught"]:
        raise RuntimeError(f"Mutation gate FAILED for {name}: head_missed={vrep['mutation']['head_missed']}, mlp_missed={vrep['mutation']['mlp_missed']}")

    brep = benchmark_net(make, seqs)
    net = make()

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sf_path = root / f"{name}.safetensors"
    net.save(str(sf_path))

    exports = {
        "safetensors": str(sf_path),
        "onnx": export_onnx(net, str(root / f"{name}.onnx")),
        "c": export_c(net, str(root / f"{name}.c")),
        "pytorch": export_pytorch(net, str(root / "pytorch")),
    }

    default_limits = [
        f"Fixed vocabulary 0..{net.V - 1} (one-hot, no learned embeddings) and maximum length L={net.L}.",
        "No LayerNorm/RMSNorm; exact algorithmic rule only (does not generalize to open-ended natural language).",
        "Inputs exceeding length L or tokens outside 0..V-1 raise ValueError; ambiguous logits (margin < 0.5) output -1 (refusal).",
    ]
    card = generate_model_card(name, net, vrep, brep, exports, limits or default_limits)
    (root / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    report = {"name": name, "verify": vrep, "benchmark": brep, "exports": exports}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
