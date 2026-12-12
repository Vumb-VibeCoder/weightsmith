"""Write transformer matrices BY RULE (no training). Residual stream = named subspaces; hard attention = large-scale score; MLP = ReLU AND-units.
Token 0..V-1 real, V = BOS (position 0). Output read from subspace `out` (argmax over real tokens, margin >= .5 else -1 = refuse)."""
import json
import numpy as np
from .export import save, load_with_meta
BIG = 30.0

class Layout:
    def __init__(self, V, L, extra=()):
        if isinstance(V, bool) or not isinstance(V, (int, np.integer)) or V < 1: raise ValueError(f"V must be an integer >= 1 (got {V!r})")
        if isinstance(L, bool) or not isinstance(L, (int, np.integer)) or L < 1: raise ValueError(f"L must be an integer >= 1 (got {L!r})")
        self.V, self.L, self.extra = int(V), int(L), tuple(tuple(e) for e in extra)
        self.dims = {"tok": V + 1, "pos": L + 1, "prev": V + 1, "out": V + 1, **dict(self.extra)}
        self.off, n = {}, 0
        for k, v in self.dims.items(): self.off[k] = n; n += v
        self.d = n
    def i(self, k, j): return self.off[k] + j
    def sl(self, k): return slice(self.off[k], self.off[k] + self.dims[k])

def _z(lay): return np.zeros((lay.d, lay.d))

def pos_head(lay, target, src="tok", dst="prev"):
    """Position i attends to position target(i); copies subspace `src` of that position into `dst`."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    for i in range(lay.L + 1):
        Wq[lay.i("pos", i), lay.i("pos", target(i))] = BIG; Wk[lay.i("pos", i), lay.i("pos", i)] = 1
    for a in range(lay.V + 1): Wv[lay.i(src, a), lay.i(src, a)] = 1; Wo[lay.i(src, a), lay.i(dst, a)] = 1
    return Wq, Wk, Wv, Wo

def match_head(lay, qsrc, ksrc, vsrc, dst):
    """Position i attends to positions j where subspace qsrc[i] == ksrc[j] (one-hot match); copies vsrc[j] into dst."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    for a in range(lay.V + 1):
        Wq[lay.i(qsrc, a), lay.i(qsrc, a)] = BIG; Wk[lay.i(ksrc, a), lay.i(qsrc, a)] = 1
        Wv[lay.i(vsrc, a), lay.i(vsrc, a)] = 1; Wo[lay.i(vsrc, a), lay.i(dst, a)] = 1
    return Wq, Wk, Wv, Wo

def and_mlp(lay, f):
    """Hidden unit per (tok=a, prev=b): relu(tok_a + prev_b - 1); writes one-hot f(a,b) into out."""
    V = lay.V; W1 = np.zeros((lay.d, V * V)); W2 = np.zeros((V * V, lay.d)); b1 = -np.ones(V * V)
    for a in range(V):
        for b in range(V):
            u = a * V + b; W1[lay.i("tok", a), u] = 1; W1[lay.i("prev", b), u] = 1; W2[u, lay.i("out", f(a, b))] = 1
    return W1, b1, W2

def and3_mlp(lay, f):
    """Hidden unit per (tok=a, prev=b, prev2=c): relu(tok_a + prev_b + prev2_c - 2); writes one-hot f(a,b,c) into out."""
    V = lay.V; n = V ** 3; W1 = np.zeros((lay.d, n)); W2 = np.zeros((n, lay.d)); b1 = -2 * np.ones(n)
    for a in range(V):
        for b in range(V):
            for c in range(V):
                u = (a * V + b) * V + c; W1[lay.i("tok", a), u] = W1[lay.i("prev", b), u] = W1[lay.i("prev2", c), u] = 1; W2[u, lay.i("out", f(a, b, c))] = 1
    return W1, b1, W2

def less_head(lay):
    """Position i attends (uniformly) to BOS and to every token smaller than its own; writes 1/(count_smaller+1) into `frac`.
    Bilinear score tok_i^T (Wq Wk^T) tok_j = BIG*[tok_j < tok_i] (+BIG for j = BOS)."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay); V = lay.V
    for b in range(V):
        Wq[lay.i("tok", b), lay.i("tok", b)] = BIG
        Wk[lay.i("tok", V), lay.i("tok", b)] = 1
        for a in range(b): Wk[lay.i("tok", a), lay.i("tok", b)] = 1
    Wv[lay.i("tok", V), lay.i("frac", 0)] = 1; Wo[lay.i("frac", 0), lay.i("frac", 0)] = 1
    return Wq, Wk, Wv, Wo

def rank_mlp(lay):
    """frac = 1/(r+1)  ->  one-hot `rank`[r], r < L. T_k = [rank <= k] = clip(K(frac - m_k) + .5) (two ReLUs); rank_r = T_r - T_{r-1}."""
    L = lay.L; K = 2.0 * L * (L + 1); W1 = np.zeros((lay.d, 2 * L)); b1 = np.zeros(2 * L); W2 = np.zeros((2 * L, lay.d))
    for k in range(L):
        m = (1 / (k + 1) + 1 / (k + 2)) / 2
        for u, off, sg in ((2 * k, .5, 1), (2 * k + 1, -.5, -1)):
            W1[lay.i("frac", 0), u] = K; b1[u] = -K * m + off
            W2[u, lay.i("rank", k)] = sg; W2[u, lay.i("rank", k + 1)] = -sg
    return W1, b1, W2

def rank_head(lay):
    """Position i attends to the position whose rank is i-1; copies its token into out."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay)
    for i in range(1, lay.L + 1): Wq[lay.i("pos", i), lay.i("rank", i - 1)] = BIG
    for r in range(lay.L + 1): Wk[lay.i("rank", r), lay.i("rank", r)] = 1
    for a in range(lay.V + 1): Wv[lay.i("tok", a), lay.i("tok", a)] = 1; Wo[lay.i("tok", a), lay.i("out", a)] = 1
    return Wq, Wk, Wv, Wo

class Net:
    def __init__(self, V, L, causal, layers, extra=()):
        self.lay = Layout(V, L, extra)
        self.V, self.L, self.causal, self.layers, self.extra = self.lay.V, self.lay.L, bool(causal), layers, self.lay.extra
    def forward(self, seq):
        seq = list(seq)
        if len(seq) > self.L: raise ValueError(f"sequence length {len(seq)} > L={self.L}")
        if any(isinstance(t, bool) or not isinstance(t, (int, np.integer)) or not (0 <= t < self.V) for t in seq):
            raise ValueError(f"tokens must be integers in 0..{self.V - 1} (token {self.V} is BOS)")
        lay, toks = self.lay, [self.V] + [int(t) for t in seq]; T = len(toks)
        x = np.zeros((T, lay.d))
        for i, t in enumerate(toks): x[i, lay.i("tok", t)] = 1; x[i, lay.i("pos", i)] = 1
        mask = np.triu(np.full((T, T), -1e9), 1) if self.causal else 0
        for ly in self.layers:
            for Wq, Wk, Wv, Wo in ly["heads"]:
                s = (x @ Wq) @ (x @ Wk).T + mask; a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
                x = x + a @ (x @ Wv) @ Wo
            if ly.get("mlp"):
                W1, b1, W2 = ly["mlp"]; x = x + np.maximum(x @ W1 + b1, 0) @ W2
        return x
    def __call__(self, seq):
        o = self.forward(seq)[1:, self.lay.sl("out")][:, :self.V]
        pred = o.argmax(1)
        if self.V >= 2:
            srt = np.sort(o, 1)
            pred[srt[:, -1] - srt[:, -2] < .5] = -1       # no clear winner (e.g. averaged attention) -> refuse
        else:
            pred[o[:, 0] < .5] = -1
        return pred
    def save(self, path):
        p = {}
        for l, ly in enumerate(self.layers):
            for h, ws in enumerate(ly["heads"]):
                for n, w in zip(("Wq", "Wk", "Wv", "Wo"), ws): p[f"l{l}.h{h}.{n}"] = w
            if ly.get("mlp"):
                for n, w in zip(("W1", "b1", "W2"), ly["mlp"]): p[f"l{l}.{n}"] = w
        save(p, path, {"format": "weightsmith-transformer-v1", "V": self.V, "L": self.L, "causal": int(self.causal), "extra": json.dumps(self.extra),
                       "layers": json.dumps([{"heads": len(ly["heads"]), "mlp": bool(ly.get("mlp"))} for ly in self.layers])})
    @classmethod
    def load(cls, path):
        t, m = load_with_meta(path); layers = []
        for l, spec in enumerate(json.loads(m["layers"])):
            ly = {"heads": [tuple(t[f"l{l}.h{h}.{n}"] for n in ("Wq", "Wk", "Wv", "Wo")) for h in range(spec["heads"])]}
            if spec["mlp"]: ly["mlp"] = tuple(t[f"l{l}.{n}"] for n in ("W1", "b1", "W2"))
            layers.append(ly)
        return cls(int(m["V"]), int(m["L"]), bool(int(m["causal"])), layers, json.loads(m.get("extra", "[]")))

# ---- recipes -------------------------------------------------------------------------------
def shift_model(V, L):            # out[i] = tok[i-1]  (previous-token head, causal)
    lay = Layout(V, L); return Net(V, L, True, [{"heads": [pos_head(lay, lambda i: max(i - 1, 0), "tok", "out")]}])
def reverse_model(V, L):          # out[i] = tok[L+1-i] for tokens at positions 1..L  (positional head, bidirectional)
    lay = Layout(V, L); return Net(V, L, False, [{"heads": [pos_head(lay, lambda i: L + 1 - i if i else 0, "tok", "out")]}])
def induction_model(V, L):        # layer 1: prev-token head -> `prev`; layer 2: match tok[i]==prev[j], copy tok[j] -> out  (causal)
    lay = Layout(V, L)
    return Net(V, L, True, [{"heads": [pos_head(lay, lambda i: max(i - 1, 0), "tok", "prev")]},
                            {"heads": [match_head(lay, "tok", "prev", "tok", "out")]}])
def addmod_model(V, L):           # out[i] = (tok[i] + tok[i-1]) mod V : prev-token head + AND-MLP
    lay = Layout(V, L)
    return Net(V, L, True, [{"heads": [pos_head(lay, lambda i: max(i - 1, 0), "tok", "prev")], "mlp": and_mlp(lay, lambda a, b: (a + b) % V)}])

def lag2_model(V, L, f=None):     # out[i] = f(tok[i], tok[i-1], tok[i-2]) : two heads in ONE layer + 3-input AND-MLP
    f = f or (lambda a, b, c: (a * b + c) % V); lay = Layout(V, L, (("prev2", V + 1),))
    return Net(V, L, True, [{"heads": [pos_head(lay, lambda i: max(i - 1, 0), "tok", "prev"), pos_head(lay, lambda i: max(i - 2, 0), "tok", "prev2")],
                             "mlp": and3_mlp(lay, f)}], (("prev2", V + 1),))
def sort_model(V, L):             # out[i] = i-th smallest token (distinct tokens): rank by attention + MLP, then route by rank (bidirectional, 2 layers)
    ex = (("frac", 1), ("rank", L + 1)); lay = Layout(V, L, ex)
    return Net(V, L, False, [{"heads": [less_head(lay)], "mlp": rank_mlp(lay)}, {"heads": [rank_head(lay)]}], ex)

def count_head(lay):
    """Position i attends uniformly to BOS and to every position with the SAME token (itself included); writes 1/(count+1) into `frac`."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay); V = lay.V
    for a in range(V):
        Wq[lay.i("tok", a), lay.i("tok", a)] = BIG; Wk[lay.i("tok", a), lay.i("tok", a)] = 1; Wk[lay.i("tok", V), lay.i("tok", a)] = 1
    Wv[lay.i("tok", V), lay.i("frac", 0)] = 1; Wo[lay.i("frac", 0), lay.i("frac", 0)] = 1
    return Wq, Wk, Wv, Wo

def count_mlp(lay):
    """frac = 1/(c+1) -> out[c] for c = 1..L (needs L < V so the count is a token id). Like rank_mlp but ALSO covers c = L."""
    L = lay.L
    if not (1 <= L < lay.V): raise ValueError(f"count_mlp needs 1 <= L < V (got L={L}, V={lay.V})")
    K = 2.0 * (L + 1) * (L + 2); W1 = np.zeros((lay.d, 2 * (L + 1))); b1 = np.zeros(2 * (L + 1)); W2 = np.zeros((2 * (L + 1), lay.d))
    for k in range(L + 1):
        m = (1 / (k + 1) + 1 / (k + 2)) / 2 if k < L else (1 / (L + 1)) / 2
        for u, off, sg in ((2 * k, .5, 1), (2 * k + 1, -.5, -1)):
            W1[lay.i("frac", 0), u] = K; b1[u] = -K * m + off
            if k >= 1: W2[u, lay.i("out", k)] = sg
            if k < L: W2[u, lay.i("out", k + 1)] = -sg
    return W1, b1, W2

def count_model(V, L):            # out[i] = number of occurrences of tok[i] in the whole sequence (bidirectional, 1 layer); needs L < V
    ex = (("frac", 1),); lay = Layout(V, L, ex)
    return Net(V, L, False, [{"heads": [count_head(lay)], "mlp": count_mlp(lay)}], ex)

def greater_head(lay):
    """Position i attends (uniformly) to BOS and to every token strictly GREATER than its own; writes 1/(#greater+1) into `frac` (needs ("frac", 1))."""
    Wq, Wk, Wv, Wo = _z(lay), _z(lay), _z(lay), _z(lay); V = lay.V
    for a in range(V):
        for b in range(a + 1, V + 1): Wq[lay.i("tok", a), lay.i("tok", b)] = BIG       # b = V is BOS
    for b in range(1, V + 1): Wk[lay.i("tok", b), lay.i("tok", b)] = 1                   # token 0 is never greater than anything
    Wv[lay.i("tok", V), lay.i("frac", 0)] = 1; Wo[lay.i("frac", 0), lay.i("frac", 0)] = 1
    return Wq, Wk, Wv, Wo

def max_mlp(lay):
    """frac == 1 (nothing greater) -> out[1]; frac <= 1/2 -> out[0]. h0 = relu(4 frac - 3); constant unit h1 = 1 (W2 has no bias); out0 = h1 - h0."""
    W1 = np.zeros((lay.d, 2)); b1 = np.array([-3.0, 1.0]); W2 = np.zeros((2, lay.d)); W1[lay.i("frac", 0), 0] = 4
    W2[0, lay.i("out", 1)] = 1; W2[1, lay.i("out", 0)] = 1; W2[0, lay.i("out", 0)] = -1
    return W1, b1, W2

def max_model(V, L):              # out[i] = 1 if tok[i] equals the maximum of the whole sequence (all ties marked), else 0 (bidirectional, 1 layer, V >= 2)
    if V < 2: raise ValueError("max_model needs V >= 2")
    ex = (("frac", 1),); lay = Layout(V, L, ex)
    return Net(V, L, False, [{"heads": [greater_head(lay)], "mlp": max_mlp(lay)}], ex)

def mutation_test(make, seqs, ref, pos):
    """Zero each non-zero entry of every head matrix (Wq,Wk,Wv,Wo), one at a time, on a fresh net from make(); the check is: some (seq, position i in pos(len(seq)))
    gives net(seq)[i] != ref(seq, i). Returns (caught, total, missed). MLP weights are not mutated."""
    base = make(); caught = tot = 0; missed = []
    for l, ly in enumerate(base.layers):
        for h, ws in enumerate(ly["heads"]):
            for n, w in enumerate(ws):
                for j in np.argwhere(w != 0):
                    net = make(); net.layers[l]["heads"][h][n][tuple(j)] = 0; tot += 1
                    if any(net(sq)[i] != ref(sq, i) for sq in seqs for i in pos(len(sq))): caught += 1
                    else: missed.append((l, h, "QKVO"[n], tuple(int(x) for x in j)))
    return caught, tot, missed

MODELS = {"max": max_model, "count": count_model, "shift": shift_model, "reverse": reverse_model, "induction": induction_model, "addmod": addmod_model, "lag2": lag2_model, "sort": sort_model}

if __name__ == "__main__":      # python -m weightsmith.tfm build NAME V L out.safetensors | run model.safetensors t1 t2 ...
    import sys
    if sys.argv[1] == "build": MODELS[sys.argv[2]](int(sys.argv[3]), int(sys.argv[4])).save(sys.argv[5])
    else: print(Net.load(sys.argv[2])([int(t) for t in sys.argv[3:]]).tolist())
