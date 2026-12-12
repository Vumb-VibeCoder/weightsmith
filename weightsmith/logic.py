"""Logic-first compilation to DEEP threshold nets.
 1. qm_cover: Quine-McCluskey minimisation (fixes the 'one unit per minterm' blow-up).
 2. compile_circuit: any DAG of threshold gates [sum w*in >= t] -> automatically levelled multi-layer tanh net
    (skip connections carry signals across layers), so sequential logic (carry chains) gets depth instead of width.
 3. verify: exhaustive truth-table check + smallest |pre-activation| margin."""
import itertools
import numpy as np

S = 10.0


# ---------- 1. Quine-McCluskey ----------
def qm_cover(minterms, n):
    """Prime implicants (tuples of 0/1/2, 2=don't care) + greedy cover. Heuristic upper bound on minimal DNF."""
    cur = {tuple(int(b) for b in format(m, f"0{n}b")) for m in minterms}
    primes = set()
    while cur:
        nxt, used = set(), set()
        groups = {}
        for t in cur:
            groups.setdefault(t.count(1), []).append(t)
        for k, g in groups.items():
            for a in g:
                for b in groups.get(k + 1, []):
                    d = [i for i in range(n) if a[i] != b[i]]
                    if len(d) == 1 and a[d[0]] != 2 and b[d[0]] != 2:
                        nxt.add(a[:d[0]] + (2,) + a[d[0] + 1:])
                        used.update((a, b))
        primes |= cur - used
        cur = nxt
    covers = lambda p, m: all(p[i] == 2 or p[i] == (m >> (n - 1 - i)) & 1 for i in range(n))
    left, chosen, primes = set(minterms), [], sorted(primes)
    while left:
        best = max(primes, key=lambda p: sum(covers(p, m) for m in left))
        chosen.append(best)
        left -= {m for m in left if covers(best, m)}
    return chosen


# ---------- 2. gates -> deep net ----------
class Circuit:
    def __init__(self, n_in):
        self.n_in, self.gates, self.outputs = n_in, [], []  # gate: (srcs[(src,w)], t); src = ('x',i)|('g',j)

    def gate(self, srcs, t):
        self.gates.append((list(srcs), t))
        return ("g", len(self.gates) - 1)

    def add_dnf(self, terms, cache=None):
        cache = {} if cache is None else cache
        outs = []
        for p in terms:
            if p not in cache:
                lit = [(("x", i), 1 if v == 1 else -1) for i, v in enumerate(p) if v != 2]
                cache[p] = self.gate(lit, sum(v == 1 for v in p))
            outs.append(cache[p])
        return self.gate([(o, 1) for o in outs], 1)


def compile_circuit(c):
    """Levelled net with skip connections: layer L reads ALL earlier signals, so no buffer units are needed."""
    lvl = {("x", i): 0 for i in range(c.n_in)}
    for j, (srcs, _) in enumerate(c.gates):
        lvl[("g", j)] = 1 + max(lvl[s] for s, _ in srcs)
    D = max(lvl[o] for o in c.outputs)
    layers = [[("x", i) for i in range(c.n_in)]] + [[] for _ in range(max(lvl.values()))]
    for j in range(len(c.gates)):
        layers[lvl[("g", j)]].append(("g", j))
    layers = layers[:D + 1]
    pos = {s: i for i, s in enumerate(s for l in layers for s in l)}
    net, seen = [], c.n_in
    for L in range(1, D + 1):
        W, b = np.zeros((seen, len(layers[L]))), np.zeros(len(layers[L]))
        for k, node in enumerate(layers[L]):
            srcs, t = c.gates[node[1]]
            for src, w in srcs:
                W[pos[src], k] += S * w * (1 if src[0] == "x" else 0.5)
            b[k] = S * (0.5 - t + sum(w for src, w in srcs if src[0] == "g") / 2)
        net.append((W, b))
        seen += len(layers[L])
    return {"layers": net, "node_layers": layers, "inputs": layers[0], "outputs": [pos[o] for o in c.outputs],
            "n_units": seen - c.n_in, "depth": D, "width": max(len(l) for l in layers[1:]),
            "n_params": int(sum(np.count_nonzero(W) + len(b) for W, b in net))}


def run(net, X01):
    """X01: (N, n_in) 0/1 -> (bits of the outputs, smallest |pre-activation| seen)."""
    h = np.asarray(X01, float)[:, [s[1] for s in net["inputs"]]]
    margin = np.inf
    for W, b in net["layers"]:
        pre = h @ W + b
        margin = min(margin, float(np.abs(pre).min()))
        h = np.concatenate([h, np.tanh(pre)], axis=1)
    return (h[:, net["outputs"]] > 0).astype(int), margin


def all_inputs(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)


def verify(net, n_in, truth):
    """Exhaustive: truth(X01)->(N,n_out). Returns (#wrong rows, margin)."""
    X = all_inputs(n_in)
    out, m = run(net, X)
    return int((out != truth(X)).any(1).sum()), m
