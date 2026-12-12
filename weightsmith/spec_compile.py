"""Declarative RASP-lite Spec Compiler: JSON spec -> verified rule-written Transformer -> release bundle.

Lets an LLM write a concise JSON spec instead of hand-indexing Wq/Wk/Wv/Wo/W1/b1/W2 matrices.
One CLI command compiles, verifies exhaustively against an independent Python interpreter of the spec,
benchmarks, and exports (.safetensors, .onnx, .c, pytorch/, MODEL_CARD.md, report.json):

    python3 -m weightsmith.spec_compile spec.json -o release_dir/

Supported ops in `spec["ops"]`:
  Attention ops:
    - {"op": "count_cmp", "cmp": ">" | "<" | "==", "out": "<block>"}
        Writes frac = 1 / (#{j : tok[j] <cmp> tok[i]} + 1) into scalar block `<block>` (size 1).
    - {"op": "broadcast_peak", "from": "<frac_block>", "out": "<block>"}
        Attends uniformly to positions with peak `from == 1.0` (vs <= 0.5) and copies `tok` into `<block>`.
    - {"op": "pos_copy", "target": "prev" | "prev2" | "reverse", "src": "tok", "out": "<block>"}
        Positional attention head copying `src` from target position into `out`.
    - {"op": "match_copy", "q": "<blk>", "k": "<blk>", "v": "<blk>", "out": "<block>"}
        Content-match head attending where q[i] == k[j] and copying v[j] into `out`.
  MLP ops:
    - {"op": "is_peak", "from": "<frac_block>", "out": "<block>"}
        Maps frac == 1.0 -> one-hot [0, 1] and frac <= 0.5 -> one-hot [1, 0] into `<block>` (size 2, or `out`).
    - {"op": "count_decode", "from": "<frac_block>", "out": "out"}
        Decodes frac = 1 / (c + 1) into one-hot out[c] for c = 1..L (requires L < V).
    - {"op": "pair_map", "a": "<blkA>", "b": "<blkB>", "expr": "<safe_expr>", "filter": "<opt_expr>", "out": "<block>"}
        2-block AND-MLP: relu(a[x] + b[y] - 1) -> out[expr(x, y)]. Optional `filter` prunes unreachable pairs.
    - {"op": "unary_map", "a": "<blkA>", "expr": "<safe_expr>", "out": "<block>"}
        1-block lookup MLP: relu(a[x]) -> out[expr(x)].
"""
from __future__ import annotations

import ast
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from .benchmark import package_model
from .compose import (
    Composer,
    broadcast_flagged_tok_head,
    compare_head,
    concat_mlps,
)
from .tfm import BIG, Layout, Net, _z, count_head, count_mlp, match_head, pos_head
from .tokenizer import SchemaTokenizer, TokenizedNet


# ---- Safe AST Expression Evaluator (no eval()) ----------------------------

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}
_CMP_OPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}
_SAFE_FUNCS = {"min": min, "max": max, "abs": abs, "int": int}


def safe_eval_expr(expr: str, env: dict[str, int]):
    """Evaluate a pure arithmetic/boolean expression safely via Python AST."""
    tree = ast.parse(expr, mode="eval").body

    def _ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value) if isinstance(node.value, bool) else node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unknown variable {node.id!r} in expression {expr!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Not):
                return not bool(v)
            raise ValueError(f"Unsupported unary op in {expr!r}")
        if isinstance(node, ast.BinOp):
            fn = _BIN_OPS.get(type(node.op))
            if fn is None:
                raise ValueError(f"Unsupported binary op in {expr!r}")
            return fn(_ev(node.left), _ev(node.right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_ev(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_ev(v)) for v in node.values)
            raise ValueError(f"Unsupported bool op in {expr!r}")
        if isinstance(node, ast.Compare):
            left = _ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                fn = _CMP_OPS.get(type(op))
                if fn is None:
                    raise ValueError(f"Unsupported comparison in {expr!r}")
                right = _ev(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _ev(node.body) if _ev(node.test) else _ev(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.func.id](*[_ev(a) for a in node.args])
        raise ValueError(f"Disallowed AST construct {type(node).__name__} in {expr!r}")

    return _ev(tree)


# ---- Additional Composable Primitives for Spec Compiler -------------------

def _equal_frac_head(lay: Layout, dst: str, big: float = BIG):
    """Bidirectional head writing 1/(count(tok[i]) + 1) into `dst[0]`."""
    if dst == "frac":
        return count_head(lay)
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    V = lay.V
    for a in range(V):
        Wq[lay.i("tok", a), lay.i("tok", a)] = big
        Wk[lay.i("tok", a), lay.i("tok", a)] = 1.0
        Wk[lay.i("tok", V), lay.i("tok", a)] = 1.0
    Wv[lay.i("tok", V), lay.i(dst, 0)] = 1.0
    Wo[lay.i(dst, 0), lay.i(dst, 0)] = 1.0
    return Wq, Wk, Wv, Wo


def _is_peak_onehot_mlp(lay: Layout, src: str, dst: str):
    """2-unit ReLU MLP: frac == 1 -> dst[1] = 1, frac <= 0.5 -> dst[0] = 1."""
    if lay.dims[dst] < 2:
        raise ValueError(f"is_peak target block {dst!r} needs size >= 2, got {lay.dims[dst]}")
    W1 = np.zeros((lay.d, 2))
    b1 = np.array([-3.0, 1.0])
    W2 = np.zeros((2, lay.d))
    W1[lay.i(src, 0), 0] = 4.0
    W2[0, lay.i(dst, 1)] = 1.0
    W2[1, lay.i(dst, 0)] = 1.0
    W2[0, lay.i(dst, 0)] = -1.0
    return W1, b1, W2


def _pair_map_mlp(lay: Layout, src_a: str, src_b: str, dst: str, expr: str, flt: str | None, dom_a: int, dom_b: int):
    """General 2-block AND-MLP with domain sizes `dom_a`, `dom_b` and optional reachability filter."""
    V, L = lay.V, lay.L
    pairs = []
    for a in range(dom_a):
        for b in range(dom_b):
            env = {"a": a, "b": b, "V": V, "L": L}
            if flt is None or bool(safe_eval_expr(flt, env)):
                val = int(safe_eval_expr(expr, env))
                if not (0 <= val < lay.dims[dst]):
                    raise ValueError(f"pair_map expr={expr!r} produced {val} out of bounds for {dst} (size {lay.dims[dst]})")
                pairs.append((a, b, val))
    n = len(pairs)
    W1 = np.zeros((lay.d, n))
    b1 = -np.ones(n)
    W2 = np.zeros((n, lay.d))
    for u, (a, b, val) in enumerate(pairs):
        W1[lay.i(src_a, a), u] = 1.0
        W1[lay.i(src_b, b), u] = 1.0
        W2[u, lay.i(dst, val)] = 1.0
    return W1, b1, W2


def _unary_map_mlp(lay: Layout, src_a: str, dst: str, expr: str, dom_a: int):
    """1-block lookup MLP: relu(src_a[a]) -> dst[expr(a)]."""
    V, L = lay.V, lay.L
    W1 = np.zeros((lay.d, dom_a))
    b1 = np.zeros(dom_a)
    W2 = np.zeros((dom_a, lay.d))
    for a in range(dom_a):
        val = int(safe_eval_expr(expr, {"a": a, "V": V, "L": L}))
        if not (0 <= val < lay.dims[dst]):
            raise ValueError(f"unary_map expr={expr!r} produced {val} out of bounds for {dst}")
        W1[lay.i(src_a, a), a] = 1.0
        W2[a, lay.i(dst, val)] = 1.0
    return W1, b1, W2


# ---- Spec Compiler + Independent Reference Interpreter --------------------

_HEAD_OPS = {"count_cmp", "broadcast_peak", "pos_copy", "match_copy"}
_MLP_OPS = {"is_peak", "count_decode", "pair_map", "unary_map"}
_BUILTIN_BLOCKS = {"tok", "pos", "prev", "out"}


def _op_inputs(op: dict) -> list[str]:
    k = op["op"]
    if k == "count_cmp":
        return ["tok"]
    if k == "broadcast_peak":
        return [op["from"], "tok"]
    if k == "pos_copy":
        return [op.get("src", "tok")]
    if k == "match_copy":
        return [op["q"], op["k"], op["v"]]
    if k in ("is_peak", "count_decode"):
        return [op["from"]]
    if k == "pair_map":
        return [op["a"], op["b"]]
    if k == "unary_map":
        return [op["a"]]
    raise ValueError(f"Unknown op {k!r}")


def _infer_block_size(op: dict, V: int) -> tuple[int, int]:
    """Return (storage_size, logical_domain_size) for the output block of `op`."""
    k = op["op"]
    if k == "count_cmp":
        return 1, 1
    if k == "is_peak":
        return 2, 2
    if k in ("pos_copy", "match_copy"):
        return V + 1, V
    if k in ("broadcast_peak", "count_decode", "pair_map", "unary_map"):
        return V, V
    raise ValueError(f"Unknown op {k!r}")


def compile_spec(spec: dict) -> Net:
    """Compile a declarative JSON spec dict into a rule-written `weightsmith.tfm.Net`."""
    V = int(spec["V"])
    L = int(spec["L"])
    causal = bool(spec.get("causal", False))
    ops = list(spec["ops"])
    if not ops:
        raise ValueError("spec['ops'] must be non-empty")

    c = Composer(V, L, causal=causal)
    dom_sizes: dict[str, int] = {"tok": V, "prev": V, "out": V}

    # 1. Allocate extra subspaces automatically
    for op in ops:
        out = op["out"]
        if op["op"] == "count_decode" and op["from"] != "frac":
            raise ValueError("count_decode currently requires its input block to be named 'frac'")
        st_sz, dom_sz = _infer_block_size(op, V)
        if out not in _BUILTIN_BLOCKS and out not in dom_sizes:
            c.alloc(out, st_sz)
        dom_sizes[out] = min(dom_sz, V) if out == "out" else dom_sz

    lay = c.lay

    # 2. Schedule ops greedily into minimal (heads -> mlp) layers respecting dependencies
    # Each layer executes all its heads first, then its merged MLP.
    # An op can be placed in the current layer if:
    #   - it's a head op and all its inputs were produced in STRICTLY EARLIER layers (or are "tok"),
    #     and the current layer has not added an MLP yet;
    #   - it's an MLP op and all its inputs were produced in earlier layers OR by heads in the current layer.
    avail_before_layer: set[str] = {"tok", "pos"}
    cur_heads_out: set[str] = set()
    cur_head_ops: list[dict] = []
    cur_mlp_ops: list[dict] = []
    scheduled_layers: list[tuple[list[dict], list[dict]]] = []

    def flush_layer():
        nonlocal avail_before_layer, cur_heads_out, cur_head_ops, cur_mlp_ops
        if cur_head_ops or cur_mlp_ops:
            scheduled_layers.append((cur_head_ops, cur_mlp_ops))
            for o in cur_head_ops:
                avail_before_layer.add(o["out"])
            for o in cur_mlp_ops:
                avail_before_layer.add(o["out"])
            cur_heads_out = set()
            cur_head_ops = []
            cur_mlp_ops = []

    for op in ops:
        inps = set(_op_inputs(op))
        k = op["op"]
        if k in _HEAD_OPS:
            if cur_mlp_ops or not inps.issubset(avail_before_layer):
                flush_layer()
            if not inps.issubset(avail_before_layer):
                raise ValueError(f"Unresolved dependency for head op {op}: needs {inps - avail_before_layer}")
            cur_head_ops.append(op)
            cur_heads_out.add(op["out"])
        elif k in _MLP_OPS:
            avail_for_mlp = avail_before_layer | cur_heads_out
            if not inps.issubset(avail_for_mlp):
                flush_layer()
                avail_for_mlp = avail_before_layer | cur_heads_out
            if not inps.issubset(avail_for_mlp):
                raise ValueError(f"Unresolved dependency for MLP op {op}: needs {inps - avail_for_mlp}")
            cur_mlp_ops.append(op)
        else:
            raise ValueError(f"Unknown op {k!r}")
    flush_layer()

    # 3. Emit exact matrices for each scheduled layer
    for head_ops, mlp_ops in scheduled_layers:
        heads = []
        for op in head_ops:
            k = op["op"]
            if k == "count_cmp":
                cmp_op = op["cmp"]
                if cmp_op in (">", "<"):
                    heads.append(compare_head(lay, cmp_op, dst=op["out"]))
                elif cmp_op == "==":
                    heads.append(_equal_frac_head(lay, dst=op["out"]))
                else:
                    raise ValueError(f"Unsupported cmp {cmp_op!r}")
            elif k == "broadcast_peak":
                heads.append(broadcast_flagged_tok_head(lay, op["from"], dst=op["out"]))
            elif k == "pos_copy":
                tgt = op["target"]
                if tgt == "prev":
                    fn = lambda i: max(i - 1, 0)
                elif tgt == "prev2":
                    fn = lambda i: max(i - 2, 0)
                elif tgt == "reverse":
                    fn = lambda i, L_=L: L_ + 1 - i if i else 0
                else:
                    raise ValueError(f"Unsupported pos_copy target {tgt!r}")
                heads.append(pos_head(lay, fn, op.get("src", "tok"), op["out"]))
            elif k == "match_copy":
                heads.append(match_head(lay, op["q"], op["k"], op["v"], op["out"]))

        mlp = None
        if mlp_ops:
            built_mlps = []
            for op in mlp_ops:
                k = op["op"]
                if k == "is_peak":
                    built_mlps.append(_is_peak_onehot_mlp(lay, op["from"], op["out"]))
                elif k == "count_decode":
                    built_mlps.append(count_mlp(lay))
                elif k == "pair_map":
                    a, b = op["a"], op["b"]
                    built_mlps.append(
                        _pair_map_mlp(lay, a, b, op["out"], op["expr"], op.get("filter"), dom_sizes[a], dom_sizes[b])
                    )
                elif k == "unary_map":
                    a = op["a"]
                    built_mlps.append(_unary_map_mlp(lay, a, op["out"], op["expr"], dom_sizes[a]))
            mlp = built_mlps[0] if len(built_mlps) == 1 else concat_mlps(*built_mlps)

        c.add_layer(heads=heads, mlp=mlp)

    return c.build()


def interpret_spec(spec: dict, seq: list[int]) -> list[int]:
    """Independent pure-Python reference interpreter of `spec` (zero matrices, zero NumPy)."""
    V, L = int(spec["V"]), int(spec["L"])
    n = len(seq)
    state: dict[str, list] = {"tok": list(seq)}
    for op in spec["ops"]:
        k = op["op"]
        out = op["out"]
        if k == "count_cmp":
            cmp_op = op["cmp"]
            vals = []
            for i in range(n):
                if cmp_op == ">":
                    cnt = sum(1 for x in seq if x > seq[i])
                elif cmp_op == "<":
                    cnt = sum(1 for x in seq if x < seq[i])
                elif cmp_op == "==":
                    cnt = sum(1 for x in seq if x == seq[i])
                else:
                    raise ValueError(cmp_op)
                vals.append(1.0 / (cnt + 1))
            state[out] = vals
        elif k == "broadcast_peak":
            fracs = state[op["from"]]
            peak_toks = {seq[j] for j in range(n) if abs(fracs[j] - 1.0) < 1e-9}
            if len(peak_toks) != 1:
                state[out] = [-1] * n
            else:
                v = next(iter(peak_toks))
                state[out] = [v] * n
        elif k == "pos_copy":
            src = state[op.get("src", "tok")]
            tgt = op["target"]
            if tgt == "prev":
                state[out] = [V if i == 0 else src[i - 1] for i in range(n)]
            elif tgt == "prev2":
                state[out] = [V if i < 2 else src[i - 2] for i in range(n)]
            elif tgt == "reverse":
                state[out] = [src[L - 1 - i] if (0 <= L - 1 - i < n) else V for i in range(n)]
            else:
                raise ValueError(tgt)
        elif k == "is_peak":
            fracs = state[op["from"]]
            state[out] = [1 if abs(f - 1.0) < 1e-9 else 0 for f in fracs]
        elif k == "count_decode":
            fracs = state[op["from"]]
            state[out] = [int(round(1.0 / f - 1.0)) for f in fracs]
        elif k == "pair_map":
            sa, sb = state[op["a"]], state[op["b"]]
            expr = op["expr"]
            res = []
            for i in range(n):
                a, b = sa[i], sb[i]
                if a >= V or b >= V or a < 0 or b < 0:
                    res.append(-1)
                else:
                    res.append(int(safe_eval_expr(expr, {"a": a, "b": b, "V": V, "L": L})))
            state[out] = res
        elif k == "unary_map":
            sa = state[op["a"]]
            expr = op["expr"]
            state[out] = [int(safe_eval_expr(expr, {"a": sa[i], "V": V, "L": L})) for i in range(n)]
        else:
            raise ValueError(f"Interpreter does not support op {k!r}")
    return [int(x) for x in state["out"]]


def build_and_release_spec(spec: dict, out_dir: str, require_full_mutation: bool = False) -> dict:
    """Compile spec -> verify exhaustively -> benchmark -> export all runtimes (+ TokenizedNet if configured)."""
    name = spec.get("name", "compiled_tfm")
    V, L = int(spec["V"]), int(spec["L"])
    min_len = int(spec.get("min_len", 1))
    check_start = int(spec.get("check_pos_start", 0))

    # Build exhaustive domain if small (<= 15,000 seqs), else random 5,000 + edge cases
    total_possible = sum(V ** k for k in range(min_len, L + 1))
    if total_possible <= 15000:
        seqs = [list(s) for k in range(min_len, L + 1) for s in itertools.product(range(V), repeat=k)]
    else:
        rng = np.random.default_rng(0)
        seqs = [[a] * L for a in range(V)]
        seqs += [rng.integers(0, V, size=int(rng.integers(min_len, L + 1))).tolist() for _ in range(5000)]

    mut_seqs = [list(s) for s in itertools.product(range(V), repeat=min(2, L))] + [[a] * L for a in range(V)]
    if L >= 3 and V <= 8:
        mut_seqs += [[0, a, V - 1] for a in range(1, V - 1)]

    ref_cache = {tuple(s): interpret_spec(spec, s) for s in seqs}

    def ref_fn(sq, i):
        key = tuple(sq)
        if key not in ref_cache:
            ref_cache[key] = interpret_spec(spec, list(sq))
        return ref_cache[key][i]

    pos_fn = lambda n: range(check_start, n)

    report = package_model(
        name=name,
        make=lambda: compile_spec(spec),
        seqs=seqs,
        ref=ref_fn,
        pos=pos_fn,
        out_dir=out_dir,
        mut_seqs=mut_seqs,
        require_full_mutation=require_full_mutation,
    )

    # Also emit TokenizedNet single-file bundle if tokenizer vocab is specified
    if "tokenizer" in spec:
        tok = SchemaTokenizer(spec["tokenizer"], max_len=L, on_unknown="error")
        tnet = TokenizedNet(compile_spec(spec), tok, out_labels=spec.get("out_labels"))
        tpath = Path(out_dir) / f"{name}.tokenized.safetensors"
        tnet.save(str(tpath))
        report["exports"]["tokenized_safetensors"] = str(tpath)
        (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) < 3 or args[1] != "-o":
        print("Usage: python3 -m weightsmith.spec_compile <spec.json> -o <out_dir> [--strict-mutation]", file=sys.stderr)
        return 2
    spec_path = Path(args[0])
    out_dir = args[2]
    strict_mut = "--strict-mutation" in args[3:]
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    rep = build_and_release_spec(spec, out_dir, require_full_mutation=strict_mut)
    v = rep["verify"]
    b = rep["benchmark"]
    m = v["mutation"]
    print(json.dumps({
        "name": rep["name"],
        "passed": v["passed"],
        "sequences": v["sequences"],
        "positions": v["positions"],
        "wrong": v["wrong"],
        "min_margin": v["margins"]["min_margin"],
        "head_mutation": f"{m['head_caught']}/{m['head_total']}",
        "mlp_mutation": f"{m['mlp_caught']}/{m['mlp_total']}",
        "throughput_seq_s": b["throughput_seq_s"],
        "latency_p50_us": b["latency_p50_us"],
        "md5": v["edges"]["md5"],
        "out_dir": out_dir,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
