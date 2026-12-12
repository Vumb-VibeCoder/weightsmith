"""Comprehensive end-to-end benchmark & verification suite for all 6 new weightsmith capabilities.

Run from repo root:
    python3 examples/full_stack_benchmark.py

Benchmarks and verifies (all real measured numbers, zero mocks):
  1. weightsmith.verify         : Head + MLP mutation test, margin audit, fp32/fp16/int8 quantization, edges
  2. weightsmith.compose        : 2-layer global_max_val_model & 2-layer 4-head span_model (all 9,330 seqs)
  3. weightsmith.tokenizer      : SchemaTokenizer + TokenizedNet single-file bundle & ByteBPETokenizer (EN+VI)
  4. weightsmith.runtime_export : Compiled C99 native binary vs NumPy (7,776 seqs), ONNX opset 13, PyTorch export
  5. weightsmith.hybrid         : Frozen rule backbone + trained/distilled head vs ScratchMLP on held-out test
  6. weightsmith.benchmark      : Full gated release packager + MODEL_CARD.md + sabotage rejection check
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weightsmith.benchmark import benchmark_net, package_model
from weightsmith.compose import Composer, clear_block_mlp, global_max_val_model, span_model
from weightsmith.hybrid import HybridFrozenNet, ScratchMLP
from weightsmith.runtime_export import export_c, export_onnx, export_pytorch
from weightsmith.tfm import count_model, max_model
from weightsmith.tokenizer import ByteBPETokenizer, SchemaTokenizer, TokenizedNet
from weightsmith.verify import verify_all


def main():
    all_l5 = [list(s) for s in itertools.product(range(6), repeat=5)]
    all_l14 = [list(s) for k in range(1, 5) for s in itertools.product(range(6), repeat=k)]
    all_l15 = all_l14 + all_l5
    mut_seqs_compact = [list(s) for s in itertools.product(range(6), repeat=2)] + [[a] * 5 for a in range(6)]
    mut_seqs_span = [list(s) for s in itertools.product(range(6), repeat=2)] + [
        [a, b, c] for a in range(6) for b in range(6) for c in (0, 5)
    ]

    print("=" * 78)
    print("1. VERIFY-WEIGHTS & COMPOSE-TRANSFORMER (EXHAUSTIVE + FULL HEAD/MLP MUTATION)")
    print("=" * 78)
    specs = [
        ("max_model(6,5)", lambda: max_model(6, 5), lambda s, i: int(s[i] == max(s)), mut_seqs_compact),
        ("count_model(6,5)", lambda: count_model(6, 5), lambda s, i: s.count(s[i]), mut_seqs_compact + [[a, b, c, d, e] for a, b, c, d, e in [(0,0,0,1,2),(0,0,0,0,1)]]),
        ("global_max_val(6,5)", lambda: global_max_val_model(6, 5), lambda s, i: max(s), mut_seqs_compact),
        ("span_model(6,5)", lambda: span_model(6, 5), lambda s, i: max(s) - min(s), mut_seqs_span),
    ]
    reports = {}
    for name, mk, ref, mseqs in specs:
        rep = verify_all(mk, all_l15, ref, lambda n: range(n), mut_seqs=mseqs)
        brep = benchmark_net(mk, all_l5)
        reports[name] = (rep, brep)
        m = rep["mutation"]
        mg = rep["margins"]
        q = rep["quantization"]
        print(
            f"{name:20s} | seqs={rep['sequences']} pos={rep['positions']} wrong={rep['wrong']} "
            f"| mut H={m['head_caught']}/{m['head_total']} M={m['mlp_caught']}/{m['mlp_total']} "
            f"| min_margin={mg['min_margin']:.4f} "
            f"| q(fp32/fp16/int8)={int(q['fp32']['pass'])}/{int(q['fp16']['pass'])}/{int(q['int8']['pass'])} "
            f"(int8 wrong={q['int8']['wrong']}) "
            f"| {brep['throughput_seq_s']:,.0f} seq/s p50={brep['latency_p50_us']}us"
        )
        assert rep["passed"], f"{name} failed verify_all!"

    # Verify clear_block_mlp exact residual zeroing
    c = Composer(4, 3)
    c.alloc("tmp", 2)
    lay = c.lay
    W1 = np.zeros((lay.d, 2)); b1 = np.array([1.0, 2.0]); W2 = np.zeros((2, lay.d))
    W2[0, lay.i("tmp", 0)] = 1.0; W2[1, lay.i("tmp", 1)] = 1.0
    c.add_layer(heads=[], mlp=(W1, b1, W2))
    c.add_layer(heads=[], mlp=clear_block_mlp(lay, "tmp"))
    net_clr = c.build()
    res_tmp = net_clr.forward([0, 1, 2])[1:, lay.sl("tmp")]
    assert float(np.max(np.abs(res_tmp))) == 0.0
    print("clear_block_mlp residual zeroing check: PASS (max residual = 0.0)")

    print("\n" + "=" * 78)
    print("2. BUILD-TOKENIZER (SCHEMA SINGLE-FILE BUNDLE + DETERMINISTIC BYTE-BPE EN/VI)")
    print("=" * 78)
    schema_tok = SchemaTokenizer(["P0", "P1", "P2", "P3", "P4", "P5"], max_len=5, on_unknown="error")
    tnet = TokenizedNet(max_model(6, 5), schema_tok, out_labels=["NO", "MAX"])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "triage_max.safetensors"
        tnet.save(str(p))
        tnet2 = TokenizedNet.load(str(p))
        # Exhaustive check through string tokenizer interface on all 7,776 sequences
        t0 = time.perf_counter()
        bad_tok = 0
        for sq in all_l5:
            text_in = " ".join(f"P{x}" for x in sq)
            out = tnet2(text_in)
            mval = max(sq)
            exp = ["MAX" if x == mval else "NO" for x in sq]
            if out != exp:
                bad_tok += 1
        dt_tok = time.perf_counter() - t0
        # Reject unknown symbol and overflow
        rej_unk = rej_len = False
        try:
            tnet2("P1 P9")
        except ValueError:
            rej_unk = True
        try:
            tnet2("P0 P1 P2 P3 P4 P5")
        except ValueError:
            rej_len = True
        assert bad_tok == 0 and rej_unk and rej_len
        print(f"TokenizedNet bundle: {p.stat().st_size:,} bytes | 7,776 string seqs wrong={bad_tok} | {7776/dt_tok:,.0f} seq/s | reject_unk={rej_unk} reject_len={rej_len}")

    corpus = [
        "Weightsmith biên dịch trọng số transformer chính xác 100% không cần train.",
        "Kiểm chứng đột biến trên cả head và MLP giúp phát hiện trọng số thừa.",
        "Xuất sang ONNX, C99 và PyTorch để chạy production với độ trễ micro-giây.",
        "The quick brown fox jumps over the lazy dog 0123456789! @#$%^&*()",
    ] * 25
    bpe1 = ByteBPETokenizer.train(corpus, vocab_size=320)
    bpe2 = ByteBPETokenizer.train(corpus, vocab_size=320)
    assert bpe1.merges == bpe2.merges, "ByteBPE must be deterministic!"
    test_strings = [
        "Xin chào Việt Nam! Tiếng Việt có dấu: ă â đ ê ô ơ ư ế ồ ử ỹ 🚀",
        "Unseen UTF-8: 日本語 한국어 Ελληνικά ∑∫≈≠≤≥",
        "Weightsmith biên dịch trọng số transformer chính xác 100%.",
        "",
    ]
    raw_bytes = sum(len(s.encode("utf-8")) for s in test_strings)
    tok_count = 0
    t0 = time.perf_counter()
    for _ in range(200):
        for s in test_strings:
            ids = bpe1.encode(s)
            dec = bpe1.decode(ids)
            assert dec == s, f"Lossy roundtrip: {s!r} != {dec!r}"
    dt_bpe = time.perf_counter() - t0
    tok_count = sum(len(bpe1.encode(s)) for s in test_strings)
    print(
        f"ByteBPETokenizer: vocab={bpe1.vocab_size} (merges={len(bpe1.merges)}) | deterministic=True "
        f"| lossless EN/VI/CJK/Emoji=4/4 (0 OOV) | compression={raw_bytes}B->{tok_count}tok ({raw_bytes/tok_count:.2f} B/tok) "
        f"| speed={(raw_bytes*200/dt_bpe)/1e6:.2f} MB/s"
    )

    print("\n" + "=" * 78)
    print("3. EXPORT-RUNTIME (NATIVE C99 GCC -O3 vs NUMPY + ONNX OPSET 13 + PYTORCH)")
    print("=" * 78)
    with tempfile.TemporaryDirectory() as td:
        for label, mk in [("max_v6_l5", lambda: max_model(6, 5)), ("span_v6_l5", lambda: span_model(6, 5))]:
            net = mk()
            c_path = Path(td) / f"{label}.c"
            bin_path = Path(td) / f"{label}_bin"
            onnx_path = Path(td) / f"{label}.onnx"
            pt_dir = Path(td) / f"{label}_pt"

            c_info = export_c(net, str(c_path))
            onnx_info = export_onnx(net, str(onnx_path))
            pt_info = export_pytorch(net, str(pt_dir))

            # Validate PyTorch export syntax + config + safetensors keys
            ast.parse(Path(pt_info["model_py"]).read_text(encoding="utf-8"))
            cfg = json.loads(Path(pt_info["config"]).read_text(encoding="utf-8"))
            assert cfg["vocab_size"] == 6 and cfg["max_position_embeddings"] == 5

            # Compile C99 with gcc -O3 -lm and run on ALL 7,776 sequences
            subprocess.run(["gcc", "-O3", str(c_path), "-lm", "-o", str(bin_path)], check=True)
            batch_in = "\n".join(" ".join(map(str, s)) for s in all_l5) + "\n"
            t0 = time.perf_counter()
            proc = subprocess.run([str(bin_path), "--batch"], input=batch_in, text=True, capture_output=True, check=True)
            dt_c = time.perf_counter() - t0
            c_preds = [[int(x) for x in line.split()] for line in proc.stdout.strip().splitlines()]
            assert len(c_preds) == len(all_l5)

            t0 = time.perf_counter()
            np_preds = [net(s).tolist() for s in all_l5]
            dt_np = time.perf_counter() - t0
            mismatches_c = sum(1 for a, b in zip(c_preds, np_preds) if a != b)
            assert mismatches_c == 0, f"C99 mismatch on {label}: {mismatches_c}"

            # Optional ONNX Runtime verification if installed
            ort_str = "onnxruntime not installed"
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                t0 = time.perf_counter()
                ort_bad = 0
                max_diff = 0.0
                for s, np_p in zip(all_l5, np_preds):
                    logits_ort, pred_ort = sess.run(None, {"tokens": np.array(s, dtype=np.int64)})
                    if pred_ort.tolist() != np_p:
                        ort_bad += 1
                    logits_np = net.forward(s)[1:, net.lay.sl("out")][:, :net.V]
                    max_diff = max(max_diff, float(np.max(np.abs(logits_ort - logits_np))))
                dt_ort = time.perf_counter() - t0
                assert ort_bad == 0, f"ONNX Runtime mismatch on {label}: {ort_bad}"
                ort_str = f"ORT 7776/7776 exact (max_logit_diff={max_diff:.2e}, {7776/dt_ort:,.0f} seq/s)"
            except ImportError:
                pass

            print(
                f"{label:11s} | C99: 7776/7776 exact, {7776/dt_c:,.0f} seq/s vs NumPy {7776/dt_np:,.0f} seq/s "
                f"({dt_np/dt_c:.1f}x faster) | ONNX: {onnx_info['bytes']:,}B ({onnx_info['nodes']} nodes) [{ort_str}] "
                f"| PyTorch: valid AST + {pt_info['weights_bytes']:,}B"
            )

    print("\n" + "=" * 78)
    print("4. HYBRID-FREEZE-FINETUNE (FROZEN RULE BACKBONE + TRAINED/DISTILLED HEAD)")
    print("=" * 78)
    # Hybrid task: 4-class triage combining EXACT span = max(seq)-min(seq) AND noisy 6-dim sensor vector z
    # Rule:
    #   span >= 4 and z[0] + 0.8*z[1] > 0  -> class 3 (CRITICAL)
    #   span >= 4 and z[0] + 0.8*z[1] <= 0 -> class 2 (HIGH)
    #   span <  4 and z[0] + 0.8*z[1] > 0  -> class 1 (MEDIUM)
    #   span <  4 and z[0] + 0.8*z[1] <= 0 -> class 0 (LOW)
    rng = np.random.default_rng(123)
    N_train, N_test = 240, 2000

    def sample_hybrid(n):
        seqs = [rng.integers(0, 6, size=5).tolist() for _ in range(n)]
        Z = rng.normal(0.0, 1.0, size=(n, 6))
        scores = Z[:, 0] + 0.8 * Z[:, 1]
        y = np.array([
            (2 if (max(s) - min(s)) >= 4 else 0) + (1 if sc > 0 else 0)
            for s, sc in zip(seqs, scores)
        ], dtype=np.int64)
        # Simulated large-LLM teacher soft probabilities (calibrated around true signal)
        logits_t = np.zeros((n, 4))
        for i, (s, sc) in enumerate(zip(seqs, scores)):
            hi_span = 1.0 if (max(s) - min(s)) >= 4 else -1.0
            logits_t[i, 0] = -2.0 * hi_span - 2.0 * sc
            logits_t[i, 1] = -2.0 * hi_span + 2.0 * sc
            logits_t[i, 2] = +2.0 * hi_span - 2.0 * sc
            logits_t[i, 3] = +2.0 * hi_span + 2.0 * sc
        logits_t -= logits_t.max(axis=1, keepdims=True)
        teacher_p = np.exp(logits_t)
        teacher_p /= teacher_p.sum(axis=1, keepdims=True)
        return seqs, Z, y, teacher_p

    tr_seqs, tr_Z, tr_y, tr_tp = sample_hybrid(N_train)
    te_seqs, te_Z, te_y, _ = sample_hybrid(N_test)

    # Raw input for ScratchMLP: flattened 5*6 one-hot tokens + 6 fuzzy dims = 36 dims
    def raw_feats(seqs, Z):
        oh = np.zeros((len(seqs), 5 * 6))
        for i, s in enumerate(seqs):
            for j, t in enumerate(s):
                oh[i, j * 6 + t] = 1.0
        return np.concatenate([oh, Z], axis=1)

    Xtr_raw, Xte_raw = raw_feats(tr_seqs, tr_Z), raw_feats(te_seqs, te_Z)
    scratch = ScratchMLP(Xtr_raw.shape[1], hidden_dim=32, num_classes=4, seed=0)
    scratch.fit(Xtr_raw, tr_y, lr=0.03, steps=400, l2=1e-3)
    acc_scratch = float((scratch.predict(Xte_raw) == te_y).mean())

    # Rule-only baseline (knows exact span, predicts majority class per span regime -> <= 50% ceiling)
    rule_only_pred = np.array([2 if (max(s) - min(s)) >= 4 else 0 for s in te_seqs])
    acc_rule_only = float((rule_only_pred == te_y).mean())

    # Hybrid Frozen Span Backbone + Supervised Head
    bb = span_model(6, 5)
    hyb_sup = HybridFrozenNet(bb, fuzzy_dim=6, hidden_dim=32, num_classes=4, seed=0)
    chk_before = hyb_sup.backbone_checksum()
    Xtr_hyb = hyb_sup.extract_features(tr_seqs, tr_Z)
    Xte_hyb = hyb_sup.extract_features(te_seqs, te_Z)
    hyb_sup.fit(Xtr_hyb, tr_y, teacher_probs=None, lr=0.03, steps=400, l2=1e-3)
    chk_after = hyb_sup.backbone_checksum()
    acc_hyb_sup = float((hyb_sup.predict(Xte_hyb) == te_y).mean())

    # Hybrid Frozen Span Backbone + Teacher KL Distillation
    hyb_kd = HybridFrozenNet(span_model(6, 5), fuzzy_dim=6, hidden_dim=32, num_classes=4, seed=0)
    hyb_kd.fit(Xtr_hyb, tr_y, teacher_probs=tr_tp, alpha_kd=0.7, lr=0.03, steps=400, l2=1e-3)
    acc_hyb_kd = float((hyb_kd.predict(Xte_hyb) == te_y).mean())

    # Verify save/load roundtrip + 0 drift on frozen backbone invariants
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "hybrid.safetensors"
        hyb_kd.save(str(hp))
        hyb_loaded = HybridFrozenNet.load(str(hp))
        Xte_re = hyb_loaded.extract_features(te_seqs[:100], te_Z[:100])
        assert (hyb_loaded.predict(Xte_re) == hyb_kd.predict(Xte_hyb[:100])).all()
        bb_wrong = sum(1 for s in all_l5 if hyb_loaded.backbone(s).tolist() != [max(s) - min(s)] * 5)
        assert bb_wrong == 0 and chk_before == chk_after

    print(f"Rule-only baseline (no fuzzy signal) : held-out acc = {acc_rule_only:.4f}")
    print(f"ScratchMLP (raw tokens + Z, N={N_train})   : held-out acc = {acc_scratch:.4f}")
    print(f"HybridFrozenNet (supervised, N={N_train})  : held-out acc = {acc_hyb_sup:.4f} (+{acc_hyb_sup-acc_scratch:.4f} vs scratch)")
    print(f"HybridFrozenNet (teacher KD, N={N_train})  : held-out acc = {acc_hyb_kd:.4f} (+{acc_hyb_kd-acc_scratch:.4f} vs scratch)")
    print(f"Frozen backbone drift = {abs(chk_after - chk_before):.1f} | backbone exactness on 7,776 seqs: 0 wrong | roundtrip OK")

    print("\n" + "=" * 78)
    print("5. PACKAGE-AND-BENCHMARK (GATED RELEASE PIPELINE + SABOTAGE REJECTION)")
    print("=" * 78)
    with tempfile.TemporaryDirectory() as td:
        out_max = Path(td) / "release_max_v6_l5"
        rel_max = package_model(
            "max_v6_l5",
            lambda: max_model(6, 5),
            all_l15,
            lambda s, i: int(s[i] == max(s)),
            lambda n: range(n),
            str(out_max),
            mut_seqs=mut_seqs_compact,
            require_full_mutation=True,
        )
        out_span = Path(td) / "release_span_v6_l5"
        rel_span = package_model(
            "span_v6_l5",
            lambda: span_model(6, 5),
            all_l15,
            lambda s, i: max(s) - min(s),
            lambda n: range(n),
            str(out_span),
            mut_seqs=mut_seqs_span,
            require_full_mutation=False,
        )

        # Sabotage test: zero one MLP weight -> release gate MUST refuse!
        def broken_max():
            m = max_model(6, 5)
            m.layers[0]["mlp"][0][m.lay.i("frac", 0), 0] = 0.0
            return m

        sabotage_blocked = False
        try:
            package_model("broken", broken_max, all_l15[:100], lambda s, i: int(s[i] == max(s)), lambda n: range(n), str(Path(td) / "bad"))
        except RuntimeError:
            sabotage_blocked = True
        assert sabotage_blocked

        print(f"Released max_v6_l5  -> {sorted(p.name for p in out_max.iterdir())}")
        print(f"Released span_v6_l5 -> {sorted(p.name for p in out_span.iterdir())}")
        print(f"Sabotage gate check (corrupted MLP blocked from release): PASS ({sabotage_blocked})")
        print("\n--- Preview: MODEL_CARD.md (span_v6_l5) ---")
        print((out_span / "MODEL_CARD.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
