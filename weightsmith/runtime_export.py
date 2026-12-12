"""Zero-dependency production runtime exporters for weightsmith.tfm.Net.

Exports any rule-written Net to three standalone runtimes without requiring torch or onnx:
  1. export_onnx(net, path)       -> Genuine ONNX binary (IR v7, opset 13) via pure-Python protobuf encoder.
  2. export_c(net, path)          -> Standalone C99 source file with embedded weights (compile via `gcc -O3 -lm`).
  3. export_pytorch(net, out_dir) -> HuggingFace-style config.json + model.safetensors + standalone PyTorch model.py.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .export import save
from .tfm import Net


# ---- Minimal Protobuf Wire Encoder (for ONNX IR v7 / opset 13) ------------

def _varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _f_varint(field: int, val: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(val)


def _f_bytes(field: int, data: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _f_str(field: int, text: str) -> bytes:
    return _f_bytes(field, text.encode("utf-8"))


def _onnx_attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return _f_str(1, name) + _f_varint(3, val) + _f_varint(20, 2)


def _onnx_attr_ints(name: str, vals: list[int]) -> bytes:
    # ONNX proto2 AttributeProto: name=1, ints=8 (unpacked repeated int64), type=20 (INTS=7)
    return _f_str(1, name) + b"".join(_f_varint(8, v) for v in vals) + _f_varint(20, 7)


def _onnx_node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] = ()) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += _f_str(1, inp)
    for out in outputs:
        buf += _f_str(2, out)
    buf += _f_str(3, name)
    buf += _f_str(4, op_type)
    for a in attrs:
        buf += _f_bytes(5, a)
    return bytes(buf)


def _onnx_tensor(name: str, arr: np.ndarray, dtype_code: int = 1) -> bytes:
    # TensorProto: dims=1, data_type=2 (1=FLOAT, 7=INT64), name=8, raw_data=9
    np_dt = "<f4" if dtype_code == 1 else "<i8"
    raw = np.ascontiguousarray(arr, dtype=np_dt).tobytes()
    buf = bytearray()
    for d in arr.shape:
        buf += _f_varint(1, int(d))
    buf += _f_varint(2, dtype_code)
    buf += _f_str(8, name)
    buf += _f_bytes(9, raw)
    return bytes(buf)


def _onnx_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        dim_msg = _f_varint(1, d) if isinstance(d, int) else _f_str(2, d)
        shape_buf += _f_bytes(1, dim_msg)
    tensor_type = _f_varint(1, elem_type) + _f_bytes(2, bytes(shape_buf))
    type_proto = _f_bytes(1, tensor_type)
    return _f_str(1, name) + _f_bytes(2, type_proto)


def export_onnx(net: Net, path: str) -> dict:
    """Export `net` to a standalone ONNX binary (IR v7, opset 13).

    Graph signature:
      Input : `tokens` int64[N] (sequence of length N in 1..L, values 0..V-1; BOS is prepended inside the graph!)
      Output: `logits` float32[N, V] (raw output block entries 0..V-1, BOS stripped)
              `pred`   int64[N]      (argmax over V, with -1 refusal when top1 - top2 < 0.5)
    """
    lay = net.lay
    V, L, d = net.V, net.L, lay.d
    inits: list[bytes] = []
    nodes: list[bytes] = []

    def add_init(name: str, arr: np.ndarray, code: int = 1):
        inits.append(_onnx_tensor(name, arr, code))

    # Embedding lookup tables (exact match with Net.forward)
    tok_emb = np.zeros((V + 1, d), dtype=np.float32)
    for t in range(V + 1):
        tok_emb[t, lay.i("tok", t)] = 1.0
    pos_emb = np.zeros((L + 1, d), dtype=np.float32)
    for p in range(L + 1):
        pos_emb[p, lay.i("pos", p)] = 1.0

    add_init("tok_emb", tok_emb, 1)
    add_init("pos_emb", pos_emb, 1)
    add_init("bos_id", np.array([V], dtype=np.int64), 7)
    add_init("c0", np.array([0], dtype=np.int64), 7)
    add_init("c1", np.array([1], dtype=np.int64), 7)
    add_init("axes0", np.array([0], dtype=np.int64), 7)
    add_init("axes1", np.array([1], dtype=np.int64), 7)
    add_init("out_start", np.array([lay.off["out"]], dtype=np.int64), 7)
    add_init("out_end", np.array([lay.off["out"] + V], dtype=np.int64), 7)

    # Prepend BOS -> toks [T], Gather tok_emb + pos_emb[:T] -> x0 [T, d]
    nodes.append(_onnx_node("Concat", ["bos_id", "tokens"], ["toks"], "prepend_bos", [_onnx_attr_int("axis", 0)]))
    nodes.append(_onnx_node("Gather", ["tok_emb", "toks"], ["e_tok"], "gather_tok", [_onnx_attr_int("axis", 0)]))
    nodes.append(_onnx_node("Shape", ["toks"], ["T_vec"], "shape_T"))
    nodes.append(_onnx_node("Slice", ["pos_emb", "c0", "T_vec", "axes0"], ["e_pos"], "slice_pos"))
    nodes.append(_onnx_node("Add", ["e_tok", "e_pos"], ["x_0"], "embed_add"))

    if net.causal:
        full_mask = np.triu(np.full((L + 1, L + 1), -1e9, dtype=np.float32), 1)
        add_init("causal_mask_full", full_mask, 1)
        add_init("c00", np.array([0, 0], dtype=np.int64), 7)
        add_init("axes01", np.array([0, 1], dtype=np.int64), 7)
        nodes.append(_onnx_node("Concat", ["T_vec", "T_vec"], ["TT_vec"], "concat_TT", [_onnx_attr_int("axis", 0)]))
        nodes.append(_onnx_node("Slice", ["causal_mask_full", "c00", "TT_vec", "axes01"], ["causal_mask"], "slice_mask"))

    cur = "x_0"
    step = 0
    for l, ly in enumerate(net.layers):
        for h, (Wq, Wk, Wv, Wo) in enumerate(ly["heads"]):
            pfx = f"l{l}_h{h}"
            add_init(f"{pfx}_Wq", Wq.astype(np.float32), 1)
            add_init(f"{pfx}_Wk", Wk.astype(np.float32), 1)
            add_init(f"{pfx}_Wv", Wv.astype(np.float32), 1)
            add_init(f"{pfx}_Wo", Wo.astype(np.float32), 1)

            nodes.append(_onnx_node("MatMul", [cur, f"{pfx}_Wq"], [f"{pfx}_Q"], f"{pfx}_mmQ"))
            nodes.append(_onnx_node("MatMul", [cur, f"{pfx}_Wk"], [f"{pfx}_K"], f"{pfx}_mmK"))
            nodes.append(_onnx_node("Transpose", [f"{pfx}_K"], [f"{pfx}_Kt"], f"{pfx}_trK", [_onnx_attr_ints("perm", [1, 0])]))
            nodes.append(_onnx_node("MatMul", [f"{pfx}_Q", f"{pfx}_Kt"], [f"{pfx}_s0"], f"{pfx}_scores"))
            s_in = f"{pfx}_s0"
            if net.causal:
                nodes.append(_onnx_node("Add", [s_in, "causal_mask"], [f"{pfx}_s"], f"{pfx}_mask"))
                s_in = f"{pfx}_s"
            nodes.append(_onnx_node("Softmax", [s_in], [f"{pfx}_a"], f"{pfx}_sm", [_onnx_attr_int("axis", 1)]))
            nodes.append(_onnx_node("MatMul", [cur, f"{pfx}_Wv"], [f"{pfx}_V"], f"{pfx}_mmV"))
            nodes.append(_onnx_node("MatMul", [f"{pfx}_a", f"{pfx}_V"], [f"{pfx}_av"], f"{pfx}_mmAV"))
            nodes.append(_onnx_node("MatMul", [f"{pfx}_av", f"{pfx}_Wo"], [f"{pfx}_out"], f"{pfx}_mmO"))
            step += 1
            nxt = f"x_{step}"
            nodes.append(_onnx_node("Add", [cur, f"{pfx}_out"], [nxt], f"{pfx}_res"))
            cur = nxt

        if ly.get("mlp") is not None:
            W1, b1, W2 = ly["mlp"]
            pfx = f"l{l}_mlp"
            add_init(f"{pfx}_W1", W1.astype(np.float32), 1)
            add_init(f"{pfx}_b1", b1.astype(np.float32), 1)
            add_init(f"{pfx}_W2", W2.astype(np.float32), 1)
            nodes.append(_onnx_node("MatMul", [cur, f"{pfx}_W1"], [f"{pfx}_h0"], f"{pfx}_mm1"))
            nodes.append(_onnx_node("Add", [f"{pfx}_h0", f"{pfx}_b1"], [f"{pfx}_h1"], f"{pfx}_addb1"))
            nodes.append(_onnx_node("Relu", [f"{pfx}_h1"], [f"{pfx}_h"], f"{pfx}_relu"))
            nodes.append(_onnx_node("MatMul", [f"{pfx}_h", f"{pfx}_W2"], [f"{pfx}_out"], f"{pfx}_mm2"))
            step += 1
            nxt = f"x_{step}"
            nodes.append(_onnx_node("Add", [cur, f"{pfx}_out"], [nxt], f"{pfx}_res"))
            cur = nxt

    # Strip BOS row (1:T) and extract out[:, 0:V] -> logits [N, V]
    nodes.append(_onnx_node("Slice", [cur, "c1", "T_vec", "axes0"], ["x_no_bos"], "strip_bos"))
    nodes.append(_onnx_node("Slice", ["x_no_bos", "out_start", "out_end", "axes1"], ["logits"], "slice_logits"))

    # Margin refusal check: argmax with -1 when top1 - top2 < 0.5
    add_init("half", np.array([0.5], dtype=np.float32), 1)
    add_init("neg1", np.array([-1], dtype=np.int64), 7)
    nodes.append(_onnx_node("ArgMax", ["logits"], ["raw_pred"], "argmax", [_onnx_attr_int("axis", 1), _onnx_attr_int("keepdims", 0)]))
    if V >= 2:
        add_init("top2_k", np.array([2], dtype=np.int64), 7)
        add_init("c2", np.array([2], dtype=np.int64), 7)
        nodes.append(_onnx_node("TopK", ["logits", "top2_k"], ["top2_vals", "top2_idx"], "topk", [_onnx_attr_int("axis", 1)]))
        nodes.append(_onnx_node("Slice", ["top2_vals", "c0", "c1", "axes1"], ["top1_2d"], "slice_top1"))
        nodes.append(_onnx_node("Slice", ["top2_vals", "c1", "c2", "axes1"], ["top2_2d"], "slice_top2"))
        nodes.append(_onnx_node("Sub", ["top1_2d", "top2_2d"], ["margin_2d"], "margin_sub"))
        nodes.append(_onnx_node("Squeeze", ["margin_2d", "axes1"], ["margin"], "squeeze_m"))
    else:
        nodes.append(_onnx_node("Squeeze", ["logits", "axes1"], ["margin"], "squeeze_m1"))
    nodes.append(_onnx_node("Less", ["margin", "half"], ["is_refuse"], "check_refuse"))
    nodes.append(_onnx_node("Where", ["is_refuse", "neg1", "raw_pred"], ["pred"], "apply_refuse"))

    # Assemble GraphProto and ModelProto
    graph = bytearray()
    for n in nodes:
        graph += _f_bytes(1, n)
    graph += _f_str(2, "weightsmith_transformer")
    for ini in inits:
        graph += _f_bytes(5, ini)
    graph += _f_bytes(11, _onnx_value_info("tokens", 7, ["N"]))
    graph += _f_bytes(12, _onnx_value_info("logits", 1, ["N", V]))
    graph += _f_bytes(12, _onnx_value_info("pred", 7, ["N"]))

    opset = _f_str(1, "") + _f_varint(2, 13)
    model = bytearray()
    model += _f_varint(1, 7)  # ir_version = 7
    model += _f_str(2, "weightsmith")
    model += _f_str(3, "1.0")
    model += _f_bytes(7, bytes(graph))
    model += _f_bytes(8, opset)

    out_path = Path(path)
    out_path.write_bytes(bytes(model))
    return {"path": str(out_path), "bytes": len(model), "nodes": len(nodes), "initializers": len(inits), "opset": 13}


def _c_array(name: str, arr: np.ndarray) -> str:
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    def _fmt(v: float) -> str:
        s = f"{v:.8g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s + "f"
    vals = ", ".join(_fmt(float(v)) for v in flat)
    return f"static const float {name}[{len(flat)}] = {{{vals}}};"


def export_c(net: Net, path: str) -> dict:
    """Export `net` to a standalone zero-dependency C99 file (library + CLI runner).

    Compile with: `gcc -O3 -lm <path> -o model_bin`
    CLI supports both single-sequence args (`./model_bin 3 5 1 5 2`) and batch stdin (`./model_bin --batch`).
    """
    lay = net.lay
    V, L, d = net.V, net.L, lay.d
    lines = [
        "/* Auto-generated by weightsmith.runtime_export.export_c (standalone C99, zero deps). */",
        "#include <math.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        f"#define WS_V {V}",
        f"#define WS_L {L}",
        f"#define WS_D {d}",
        f"#define WS_CAUSAL {int(net.causal)}",
        f"#define WS_TOK_OFF {lay.off['tok']}",
        f"#define WS_POS_OFF {lay.off['pos']}",
        f"#define WS_OUT_OFF {lay.off['out']}",
        f"#define WS_MAX_T (WS_L + 1)",
        "",
    ]

    for l, ly in enumerate(net.layers):
        for h, (Wq, Wk, Wv, Wo) in enumerate(ly["heads"]):
            lines.append(_c_array(f"L{l}_H{h}_WQ", Wq))
            lines.append(_c_array(f"L{l}_H{h}_WK", Wk))
            lines.append(_c_array(f"L{l}_H{h}_WV", Wv))
            lines.append(_c_array(f"L{l}_H{h}_WO", Wo))
        if ly.get("mlp") is not None:
            W1, b1, W2 = ly["mlp"]
            lines.append(f"#define L{l}_MLP_H {W1.shape[1]}")
            lines.append(_c_array(f"L{l}_W1", W1))
            lines.append(_c_array(f"L{l}_B1", b1))
            lines.append(_c_array(f"L{l}_W2", W2))

    lines.append("""
static void matmul(const float *A, const float *B, float *C, int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float aik = A[i * K + k];
            if (aik == 0.0f) continue;
            const float *bk = B + k * N;
            for (int j = 0; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
}

static void run_head(float *x, int T, const float *Wq, const float *Wk, const float *Wv, const float *Wo) {
    float Q[WS_MAX_T * WS_D], K[WS_MAX_T * WS_D], Vm[WS_MAX_T * WS_D];
    float A[WS_MAX_T * WS_MAX_T], AV[WS_MAX_T * WS_D], O[WS_MAX_T * WS_D];
    matmul(x, Wq, Q, T, WS_D, WS_D);
    matmul(x, Wk, K, T, WS_D, WS_D);
    matmul(x, Wv, Vm, T, WS_D, WS_D);
    for (int i = 0; i < T; ++i) {
        float smax = -1e30f;
        for (int j = 0; j < T; ++j) {
            float s = 0.0f;
            if (WS_CAUSAL && j > i) {
                s = -1e9f;
            } else {
                for (int k = 0; k < WS_D; ++k) s += Q[i * WS_D + k] * K[j * WS_D + k];
            }
            A[i * T + j] = s;
            if (s > smax) smax = s;
        }
        float sum = 0.0f;
        for (int j = 0; j < T; ++j) {
            A[i * T + j] = expf(A[i * T + j] - smax);
            sum += A[i * T + j];
        }
        for (int j = 0; j < T; ++j) A[i * T + j] /= sum;
    }
    matmul(A, Vm, AV, T, T, WS_D);
    matmul(AV, Wo, O, T, WS_D, WS_D);
    for (int i = 0; i < T * WS_D; ++i) x[i] += O[i];
}

static void run_mlp(float *x, int T, int H, const float *W1, const float *b1, const float *W2) {
    float *h = (float *)malloc((size_t)(T * H) * sizeof(float));
    float *o = (float *)malloc((size_t)(T * WS_D) * sizeof(float));
    matmul(x, W1, h, T, WS_D, H);
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < H; ++j) {
            float v = h[i * H + j] + b1[j];
            h[i * H + j] = v > 0.0f ? v : 0.0f;
        }
    }
    matmul(h, W2, o, T, H, WS_D);
    for (int i = 0; i < T * WS_D; ++i) x[i] += o[i];
    free(h);
    free(o);
}

int ws_predict(const int *seq, int n, int *out_pred) {
    if (n < 0 || n > WS_L) return -1;
    int T = n + 1;
    float x[WS_MAX_T * WS_D];
    memset(x, 0, sizeof(x));
    x[WS_TOK_OFF + WS_V] = 1.0f;
    x[WS_POS_OFF + 0] = 1.0f;
    for (int i = 0; i < n; ++i) {
        if (seq[i] < 0 || seq[i] >= WS_V) return -2;
        x[(i + 1) * WS_D + WS_TOK_OFF + seq[i]] = 1.0f;
        x[(i + 1) * WS_D + WS_POS_OFF + (i + 1)] = 1.0f;
    }
""")

    for l, ly in enumerate(net.layers):
        for h in range(len(ly["heads"])):
            lines.append(f"    run_head(x, T, L{l}_H{h}_WQ, L{l}_H{h}_WK, L{l}_H{h}_WV, L{l}_H{h}_WO);")
        if ly.get("mlp") is not None:
            lines.append(f"    run_mlp(x, T, L{l}_MLP_H, L{l}_W1, L{l}_B1, L{l}_W2);")

    lines.append("""
    for (int i = 0; i < n; ++i) {
        const float *row = x + (i + 1) * WS_D + WS_OUT_OFF;
        int best_k = 0;
        float best1 = row[0], best2 = -1e30f;
        for (int k = 1; k < WS_V; ++k) {
            if (row[k] > best1) { best2 = best1; best1 = row[k]; best_k = k; }
            else if (row[k] > best2) { best2 = row[k]; }
        }
        if (WS_V >= 2) out_pred[i] = (best1 - best2 < 0.5f) ? -1 : best_k;
        else out_pred[i] = (best1 < 0.5f) ? -1 : 0;
    }
    return 0;
}

int main(int argc, char **argv) {
    int seq[WS_L], pred[WS_L];
    if (argc == 2 && strcmp(argv[1], "--batch") == 0) {
        char line[1024];
        while (fgets(line, sizeof(line), stdin)) {
            int n = 0;
            char *p = line;
            while (*p) {
                while (*p == ' ' || *p == '\\t' || *p == '\\r' || *p == '\\n') ++p;
                if (!*p) break;
                seq[n++] = (int)strtol(p, &p, 10);
            }
            if (n == 0) continue;
            if (ws_predict(seq, n, pred) != 0) { fprintf(stderr, "invalid input\\n"); return 1; }
            for (int i = 0; i < n; ++i) printf("%d%s", pred[i], (i + 1 < n) ? " " : "\\n");
        }
        return 0;
    }
    int n = argc - 1;
    for (int i = 0; i < n; ++i) seq[i] = atoi(argv[i + 1]);
    if (ws_predict(seq, n, pred) != 0) { fprintf(stderr, "invalid input\\n"); return 1; }
    for (int i = 0; i < n; ++i) printf("%d%s", pred[i], (i + 1 < n) ? " " : "\\n");
    return 0;
}
""")

    src = "\n".join(lines)
    out_path = Path(path)
    out_path.write_text(src, encoding="utf-8")
    return {"path": str(out_path), "bytes": len(src.encode("utf-8")), "lines": len(lines)}


def export_pytorch(net: Net, out_dir: str) -> dict:
    """Export HuggingFace-style config.json + model.safetensors + standalone PyTorch model.py."""
    d_path = Path(out_dir)
    d_path.mkdir(parents=True, exist_ok=True)

    tensors = {}
    layer_specs = []
    for l, ly in enumerate(net.layers):
        for h, (Wq, Wk, Wv, Wo) in enumerate(ly["heads"]):
            tensors[f"layers.{l}.heads.{h}.W_q"] = Wq
            tensors[f"layers.{l}.heads.{h}.W_k"] = Wk
            tensors[f"layers.{l}.heads.{h}.W_v"] = Wv
            tensors[f"layers.{l}.heads.{h}.W_o"] = Wo
        mlp_dim = 0
        if ly.get("mlp") is not None:
            W1, b1, W2 = ly["mlp"]
            mlp_dim = int(W1.shape[1])
            tensors[f"layers.{l}.mlp.W1"] = W1
            tensors[f"layers.{l}.mlp.b1"] = b1
            tensors[f"layers.{l}.mlp.W2"] = W2
        layer_specs.append({"num_heads": len(ly["heads"]), "mlp_dim": mlp_dim})

    cfg = {
        "model_type": "weightsmith_transformer",
        "vocab_size": net.V,
        "max_position_embeddings": net.L,
        "hidden_size": net.lay.d,
        "causal": net.causal,
        "extra_blocks": [list(e) for e in net.extra],
        "block_offsets": net.lay.off,
        "layers": layer_specs,
    }
    cfg_path = d_path / "config.json"
    weights_path = d_path / "model.safetensors"
    py_path = d_path / "model.py"

    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save(tensors, str(weights_path), {"format": "weightsmith-pytorch-v1", "V": net.V, "L": net.L})

    py_code = '''"""Standalone PyTorch module exported by weightsmith.runtime_export.export_pytorch."""
import json, struct
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_safetensors_torch(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        raw = data[v["data_offsets"][0]:v["data_offsets"][1]]
        out[k] = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(v["shape"]).clone()
    return out


class WeightsmithTorchTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.V = cfg["vocab_size"]
        self.L = cfg["max_position_embeddings"]
        self.d = cfg["hidden_size"]
        self.causal = cfg["causal"]
        self.off = cfg["block_offsets"]
        self.layers_params = nn.ModuleList()
        for spec in cfg["layers"]:
            heads = nn.ModuleList()
            for _ in range(spec["num_heads"]):
                h = nn.ParameterDict({
                    "W_q": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_k": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_v": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_o": nn.Parameter(torch.zeros(self.d, self.d)),
                })
                heads.append(h)
            layer = nn.ModuleDict({"heads": heads})
            if spec["mlp_dim"] > 0:
                layer["mlp"] = nn.ParameterDict({
                    "W1": nn.Parameter(torch.zeros(self.d, spec["mlp_dim"])),
                    "b1": nn.Parameter(torch.zeros(spec["mlp_dim"])),
                    "W2": nn.Parameter(torch.zeros(spec["mlp_dim"], self.d)),
                })
            self.layers_params.append(layer)

    @classmethod
    def from_pretrained(cls, directory):
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text())
        m = cls(cfg)
        sd = _load_safetensors_torch(d / "model.safetensors")
        with torch.no_grad():
            for l, layer in enumerate(m.layers_params):
                for h, hp in enumerate(layer["heads"]):
                    for k in ("W_q", "W_k", "W_v", "W_o"):
                        hp[k].copy_(sd[f"layers.{l}.heads.{h}.{k}"])
                if "mlp" in layer:
                    for k in ("W1", "b1", "W2"):
                        layer["mlp"][k].copy_(sd[f"layers.{l}.mlp.{k}"])
        return m.eval()

    def forward(self, seq):
        if len(seq) > self.L:
            raise ValueError(f"sequence length {len(seq)} > L={self.L}")
        toks = [self.V] + [int(t) for t in seq]
        T = len(toks)
        x = torch.zeros((T, self.d), dtype=torch.float32)
        for i, t in enumerate(toks):
            if i > 0 and not (0 <= t < self.V):
                raise ValueError(f"token {t} out of range 0..{self.V - 1}")
            x[i, self.off["tok"] + t] = 1.0
            x[i, self.off["pos"] + i] = 1.0
        mask = torch.triu(torch.full((T, T), -1e9), diagonal=1) if self.causal else None
        for layer in self.layers_params:
            for hp in layer["heads"]:
                s = (x @ hp["W_q"]) @ (x @ hp["W_k"]).T
                if mask is not None:
                    s = s + mask
                a = F.softmax(s, dim=-1)
                x = x + a @ (x @ hp["W_v"]) @ hp["W_o"]
            if "mlp" in layer:
                mp = layer["mlp"]
                x = x + F.relu(x @ mp["W1"] + mp["b1"]) @ mp["W2"]
        o = x[1:, self.off["out"]:self.off["out"] + self.V]
        return o

    @torch.no_grad()
    def predict(self, seq):
        o = self.forward(seq)
        pred = o.argmax(dim=-1)
        if self.V >= 2:
            top2 = torch.topk(o, 2, dim=-1).values
            pred = torch.where(top2[:, 0] - top2[:, 1] < 0.5, torch.tensor(-1), pred)
        else:
            pred = torch.where(o[:, 0] < 0.5, torch.tensor(-1), pred)
        return pred.tolist()
'''
    py_path.write_text(py_code, encoding="utf-8")
    return {
        "dir": str(d_path),
        "config": str(cfg_path),
        "weights": str(weights_path),
        "model_py": str(py_path),
        "weights_bytes": weights_path.stat().st_size,
    }
