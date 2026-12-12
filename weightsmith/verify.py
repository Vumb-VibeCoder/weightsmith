"""Full verification suite for rule-written transformers (weightsmith.tfm).

Covers what tfm.mutation_test leaves out:
  1. Full mutation testing of BOTH head matrices (Wq, Wk, Wv, Wo) AND MLP weights (W1, b1, W2).
  2. Output logit margin audit (min / p05 / median / worst-case margin).
  3. Quantization sensitivity check (fp32, fp16, symmetric per-tensor int8).
  4. Automated boundary / edge-case and save/load determinism probes.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .tfm import Net


def mutation_test_full(make, seqs, ref, pos, include_heads=True, include_mlp=True):
    """Zero each non-zero entry of every head and/or MLP parameter one at a time.

    Returns a dict with head, mlp, and combined caught/total/missed counts.
    """
    base = make()
    head_caught = head_tot = 0
    mlp_caught = mlp_tot = 0
    head_missed, mlp_missed = [], []

    def fails(net):
        return any(net(sq)[i] != ref(sq, i) for sq in seqs for i in pos(len(sq)))

    for l, ly in enumerate(base.layers):
        if include_heads:
            for h, ws in enumerate(ly["heads"]):
                for n, w in enumerate(ws):
                    for idx in np.argwhere(w != 0):
                        net = make()
                        net.layers[l]["heads"][h][n][tuple(idx)] = 0.0
                        head_tot += 1
                        if fails(net):
                            head_caught += 1
                        else:
                            head_missed.append((l, h, "QKVO"[n], tuple(int(x) for x in idx)))
        if include_mlp and ly.get("mlp") is not None:
            names = ("W1", "b1", "W2")
            for n, w in enumerate(ly["mlp"]):
                for idx in np.argwhere(w != 0):
                    net = make()
                    mlp_list = list(net.layers[l]["mlp"])
                    arr = mlp_list[n].copy()
                    arr[tuple(idx)] = 0.0
                    mlp_list[n] = arr
                    net.layers[l]["mlp"] = tuple(mlp_list)
                    mlp_tot += 1
                    if fails(net):
                        mlp_caught += 1
                    else:
                        mlp_missed.append((l, names[n], tuple(int(x) for x in idx)))

    return {
        "head_caught": head_caught,
        "head_total": head_tot,
        "head_missed": head_missed,
        "mlp_caught": mlp_caught,
        "mlp_total": mlp_tot,
        "mlp_missed": mlp_missed,
        "caught": head_caught + mlp_caught,
        "total": head_tot + mlp_tot,
        "all_caught": (head_caught == head_tot) and (mlp_caught == mlp_tot),
    }


def margin_audit(net: Net, seqs, pos=None):
    """Measure top-1 minus top-2 output logit margins across all checked positions."""
    margins = []
    refused = 0
    worst = None
    pos_fn = pos or (lambda n: range(n))
    for sq in seqs:
        x = net.forward(sq)
        o = x[1:, net.lay.sl("out")][:, :net.V]
        for i in pos_fn(len(sq)):
            row = o[i]
            if net.V >= 2:
                s = np.sort(row)
                m = float(s[-1] - s[-2])
            else:
                m = float(row[0])
            margins.append(m)
            if m < 0.5:
                refused += 1
            if worst is None or m < worst[2]:
                worst = (list(sq), int(i), m)
    arr = np.array(margins, dtype=np.float64) if margins else np.array([0.0])
    return {
        "count": len(margins),
        "min_margin": float(arr.min()),
        "p05_margin": float(np.percentile(arr, 5)),
        "median_margin": float(np.median(arr)),
        "max_margin": float(arr.max()),
        "refused": refused,
        "worst_case": worst,
    }


def _quantize_array(w: np.ndarray, mode: str) -> np.ndarray:
    if mode == "fp64":
        return w.astype(np.float64)
    if mode == "fp32":
        return w.astype(np.float32).astype(np.float64)
    if mode == "fp16":
        return w.astype(np.float16).astype(np.float64)
    if mode == "int8":
        amax = float(np.max(np.abs(w)))
        if amax == 0.0:
            return np.zeros_like(w, dtype=np.float64)
        scale = amax / 127.0
        q = np.clip(np.round(w / scale), -127, 127)
        return (q * scale).astype(np.float64)
    raise ValueError(f"Unknown quantization mode: {mode!r}")


def quantize_net(net: Net, mode: str) -> Net:
    """Return a copy of `net` with all layer weights quantized to `mode`."""
    q_layers = []
    for ly in net.layers:
        q_heads = [tuple(_quantize_array(w, mode) for w in ws) for ws in ly["heads"]]
        q_ly = {"heads": q_heads}
        if ly.get("mlp") is not None:
            q_ly["mlp"] = tuple(_quantize_array(w, mode) for w in ly["mlp"])
        q_layers.append(q_ly)
    return Net(net.V, net.L, net.causal, q_layers, net.extra)


def quantization_check(net: Net, seqs, ref, pos, modes=("fp32", "fp16", "int8")):
    """Check accuracy, refusals, and minimum margin under each precision mode."""
    results = {}
    for mode in modes:
        qnet = quantize_net(net, mode)
        total = wrong = refused = 0
        min_m = float("inf")
        for sq in seqs:
            x = qnet.forward(sq)
            o = x[1:, qnet.lay.sl("out")][:, :qnet.V]
            pred = qnet(sq)
            for i in pos(len(sq)):
                total += 1
                p = int(pred[i])
                if p == -1:
                    refused += 1
                if p != ref(sq, i):
                    wrong += 1
                m = float(np.sort(o[i])[-1] - np.sort(o[i])[-2]) if qnet.V >= 2 else float(o[i, 0])
                if m < min_m:
                    min_m = m
        results[mode] = {
            "total": total,
            "wrong": wrong,
            "refused": refused,
            "accuracy": (total - wrong) / total if total else 1.0,
            "min_margin": 0.0 if min_m == float("inf") else min_m,
            "pass": wrong == 0 and refused == 0,
        }
    return results


def edge_probe(make):
    """Verify input validation boundaries and byte-reproducible save/load round trip."""
    net1 = make()
    net2 = make()
    checks = {}

    def must_raise_value_error(fn):
        try:
            fn()
            return False
        except ValueError:
            return True
        except Exception:
            return False

    checks["reject_len_gt_L"] = must_raise_value_error(lambda: net1([0] * (net1.L + 1)))
    checks["reject_tok_eq_V"] = must_raise_value_error(lambda: net1([net1.V]))
    checks["reject_tok_neg"] = must_raise_value_error(lambda: net1([-1]))
    checks["reject_float"] = must_raise_value_error(lambda: net1([0.5]))
    checks["reject_bool"] = must_raise_value_error(lambda: net1([True]))
    checks["reject_str"] = must_raise_value_error(lambda: net1(["a"]))
    checks["accept_empty"] = (net1([]).tolist() == [])

    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "b1.safetensors", Path(td) / "b2.safetensors"
        net1.save(str(p1))
        net2.save(str(p2))
        b1, b2 = p1.read_bytes(), p2.read_bytes()
        h1 = hashlib.md5(b1).hexdigest()
        h2 = hashlib.md5(b2).hexdigest()
        loaded = Net.load(str(p1))
        sample = [i % net1.V for i in range(min(net1.L, 3))]
        checks["md5_deterministic"] = (h1 == h2)
        checks["extra_roundtrip"] = (loaded.extra == net1.extra)
        checks["reload_exact"] = bool((loaded(sample) == net1(sample)).all())
        md5_hex = h1
        file_bytes = len(b1)

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "md5": md5_hex,
        "file_bytes": file_bytes,
    }


def verify_all(make, seqs, ref, pos, mut_seqs=None, quant_modes=("fp32", "fp16", "int8")):
    """Run complete verification gate: accuracy, margins, full head+MLP mutation, quantization, edges."""
    net = make()
    total = wrong = refused = 0
    for sq in seqs:
        pred = net(sq)
        for i in pos(len(sq)):
            total += 1
            if int(pred[i]) == -1:
                refused += 1
            if int(pred[i]) != ref(sq, i):
                wrong += 1

    margins = margin_audit(net, seqs, pos)
    mut = mutation_test_full(make, mut_seqs if mut_seqs is not None else seqs, ref, pos)
    quant = quantization_check(net, seqs, ref, pos, modes=quant_modes)
    edges = edge_probe(make)

    passed = (wrong == 0) and (refused == 0) and edges["all_passed"] and quant.get("fp32", {"pass": True})["pass"]
    return {
        "passed": passed,
        "sequences": len(seqs),
        "positions": total,
        "wrong": wrong,
        "refused": refused,
        "margins": margins,
        "mutation": mut,
        "quantization": quant,
        "edges": edges,
    }
