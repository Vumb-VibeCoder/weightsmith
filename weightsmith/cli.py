"""python -m weightsmith compile prog.ir -o model.safetensors | run model.safetensors a=3 b=5 | info model.safetensors"""
import argparse
import json
import sys
import numpy as np
from .ir import parse, build, prove, exhaustive, NEW_MACROS
from .export import save, load_with_meta


def compile_file(src, out, allow_unproven=False):
    text = open(src).read()
    P = parse(text)
    net = build(P)
    proofs = prove(P, net)
    # GEW/MUX/MUL have no structural proof: demand an exhaustive check
    new = any(l.split("#")[0].split()[2:3] in [[m] for m in NEW_MACROS] for l in text.splitlines())
    if P.c.n_in <= 16:
        proofs["exhaustive"] = exhaustive(P, net, text)
    elif new:
        proofs["exhaustive"] = False
    if not all(proofs.values()) and not allow_unproven:
        raise SystemExit(f"REFUSING to write weights, failed proofs: {[k for k, v in proofs.items() if not v]}")
    t = {}
    for i, (W, b) in enumerate(net["layers"], 1):
        t[f"W{i}"], t[f"b{i}"] = W, b
    meta = {"format": "weightsmith-threshold-net-v2-skip", "words": json.dumps(P.in_words), "n_in": P.c.n_in,
            "inputs": json.dumps([s[1] for s in net["inputs"]]), "outputs": json.dumps(net["outputs"]),
            "out_layout": json.dumps([(nm, len(b)) for nm, b in P.outs]), "proofs": json.dumps(proofs),
            "units": net["n_units"], "depth": net["depth"], "program": open(src).read()}
    save(t, out, meta)
    return proofs, net


class Model:
    """Load a .safetensors file once, then call it many times: m = Model(path); m(a=3, b=5)."""

    def __init__(self, path):
        self.t, self.m = load_with_meta(path)
        if self.m.get("format") != "weightsmith-threshold-net-v2-skip":
            raise ValueError("old file format: recompile from the embedded program")

    def __call__(self, **ints):
        t, m = self.t, self.m
        words, X = json.loads(m["words"]), np.zeros((1, int(m["n_in"])))
        for nm, (base, n) in words.items():
            if nm not in ints:
                raise KeyError(f"missing input '{nm}' ({n} bits)")
            if not 0 <= ints[nm] < 2 ** n:
                raise ValueError(f"{nm} must fit in {n} bits")
            for i in range(n):
                X[0, base + i] = (ints[nm] >> i) & 1
        h = X[:, json.loads(m["inputs"])]
        for i in range(1, int(m["depth"]) + 1):
            h = np.concatenate([h, np.tanh(h @ t[f"W{i}"] + t[f"b{i}"])], axis=1)
        bits, out, k = h[0, json.loads(m["outputs"])] > 0, {}, 0
        for nm, n in json.loads(m["out_layout"]):
            out[nm] = sum(int(bits[k + i]) << i for i in range(n))
            k += n
        return out


def run_file(path, **ints):
    """One-off call. For many calls use Model."""
    return Model(path)(**ints)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="weightsmith")
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("compile"); c.add_argument("src"); c.add_argument("-o", "--out", required=True); c.add_argument("--allow-unproven", action="store_true")
    r = sp.add_parser("run"); r.add_argument("model"); r.add_argument("assign", nargs="+", help="name=int")
    i = sp.add_parser("info"); i.add_argument("model")
    a = ap.parse_args(argv)
    if a.cmd == "compile":
        pr, net = compile_file(a.src, a.out, a.allow_unproven)
        print(json.dumps({"out": a.out, "units": net["n_units"], "depth": net["depth"], "proofs": pr}))
    elif a.cmd == "run":
        print(json.dumps(run_file(a.model, **{k: int(v, 0) for k, v in (x.split("=") for x in a.assign)})))
    else:
        _, m = load_with_meta(a.model)
        keys = ("format", "units", "depth", "words", "out_layout", "proofs", "program")
        info = {k: m[k] for k in keys if k in m}
        if "vocab" in m:   # tinychat / data-compiled files: summarise instead of dumping the vocab
            info.update({k: m[k] for k in ("pattern", "ctx") if k in m}); info["vocab_size"] = len(json.loads(m["vocab"]))
        info.update({k: m[k] for k in ("alphabet", "n_states", "V", "L", "causal", "layers", "extra") if k in m})   # fsm files
        print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
