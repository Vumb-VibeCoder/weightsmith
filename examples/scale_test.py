"""Tests the three scaling risks: (1) logic blow-up, (2) depth vs width, (3) compiled skeleton + learned head."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weightsmith.logic import Circuit, compile_circuit, qm_cover, verify, all_inputs, run

# ---- 1. branching rule: (A&B&~C) | (D&~E) | (A&E&F) over 8 vars (G,H irrelevant) ----
print("== 1. logic blow-up: naive minterm units vs Quine-McCluskey")
n = 8
rule = lambda X: ((X[:, 0] & X[:, 1] & (1 - X[:, 2])) | (X[:, 3] & (1 - X[:, 4])) | (X[:, 0] & X[:, 4] & X[:, 5]))[:, None]
mins = [i for i, x in enumerate(all_inputs(n)) if rule(x[None])[0, 0]]
for name, terms in (("naive minterms", [tuple(int(b) for b in format(m, f"0{n}b")) for m in mins]), ("QM-minimised ", qm_cover(mins, n))):
    c = Circuit(n); c.outputs = [c.add_dnf(terms)]
    net = compile_circuit(c)
    wrong, m = verify(net, n, rule)
    print(f"{name}: units {net['n_units']:4d} depth {net['depth']} wrong {wrong}/256 margin {m:.1f}")

# ---- 2. n-bit adder: shallow DNF vs auto-levelled deep circuit ----
print("== 2. depth vs width: n-bit adder (ripple carry)")


def adder(nb):
    c = Circuit(2 * nb)  # inputs: a_{nb-1..0} then b_{nb-1..0}; bit i of a = x[nb-1-i]
    a = lambda i: ("x", nb - 1 - i)
    b = lambda i: ("x", 2 * nb - 1 - i)
    carry, sums = None, []
    for i in range(nb):
        ins = [(a(i), 1), (b(i), 1)] + ([(carry, 1)] if carry else [])
        t1, t2 = c.gate(ins, 1), c.gate(ins, 2)
        if carry:
            t3 = c.gate(ins, 3)
            sums.append(c.gate([(t1, 1), (t2, -1), (t3, 1)], 1))
        else:
            sums.append(c.gate([(t1, 1), (t2, -1)], 1))
        carry = t2
    c.outputs = [carry] + sums[::-1]
    return c


def add_truth(nb):
    def f(X):
        w = 1 << np.arange(nb - 1, -1, -1)
        s = (X[:, :nb] @ w) + (X[:, nb:] @ w)
        return ((s[:, None] >> np.arange(nb, -1, -1)) & 1)
    return f


for nb in (2, 3, 4, 5, 6):
    t0 = time.time(); net = compile_circuit(adder(nb)); wrong, m = verify(net, 2 * nb, add_truth(nb))
    row = f"n={nb}: deep units {net['n_units']:4d} depth {net['depth']:2d} width {net['width']:2d} wrong {wrong}/{4 ** nb} margin {m:.1f}"
    if nb <= 4:
        X, T = all_inputs(2 * nb), add_truth(nb)(all_inputs(2 * nb))
        cache, tot = {}, 0
        c = Circuit(2 * nb); outs = []
        for k in range(nb + 1):
            mins_k = [i for i in range(4 ** nb) if T[i, k]]
            outs.append(c.add_dnf(qm_cover(mins_k, 2 * nb), cache))
        c.outputs = outs
        sn = compile_circuit(c)
        row += f" | shallow-QM units {sn['n_units']:4d} depth {sn['depth']}"
    print(row)

# ---- 3. hybrid: frozen compiled adder + learned head vs from-scratch MLP on noisy labels ----
print("== 3. hybrid: compiled skeleton + learned head (4-bit a+b >= 16?, 10% label noise, 40 train samples)")
nb = 4
net = compile_circuit(adder(nb))
Xall = all_inputs(2 * nb)
truth = (add_truth(nb)(Xall) @ (1 << np.arange(nb, -1, -1)) >= 16).astype(float)


def fit_logreg(F, y, steps=2000, lr=0.3):
    w, b = np.zeros(F.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(F @ w + b)))
        w -= lr * F.T @ (p - y) / len(y); b -= lr * (p - y).mean()
    return lambda G: ((G @ w + b) > 0).astype(float)


def fit_mlp(X, y, seed, h=16, steps=2000, lr=0.02):
    r = np.random.default_rng(seed)
    W1, b1, W2, b2 = r.normal(0, .5, (X.shape[1], h)), np.zeros(h), r.normal(0, .5, h), 0.0
    P = [W1, b1, W2, np.array(b2)]; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        a = np.tanh(X @ P[0] + P[1]); p = 1 / (1 + np.exp(-(a @ P[2] + P[3]))); d = (p - y) / len(y)
        da = np.outer(d, P[2]) * (1 - a * a)
        g = [X.T @ da, da.sum(0), a.T @ d, np.array(d.sum())]
        for i in range(4):
            m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] ** 2
            P[i] = P[i] - lr * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    return lambda Z: ((np.tanh(Z @ P[0] + P[1]) @ P[2] + P[3]) > 0).astype(float)


res = {"hybrid": [], "scratch": []}
for seed in range(10):
    r = np.random.default_rng(seed)
    idx = r.choice(len(Xall), 40, replace=False)
    y = truth[idx].copy(); flip = r.random(40) < 0.1; y[flip] = 1 - y[flip]
    feats = lambda X: run(net, X)[0].astype(float) * 2 - 1  # frozen compiled sum bits (+-1)
    res["hybrid"].append((fit_logreg(feats(Xall[idx]), y)(feats(Xall)) == truth).mean())
    res["scratch"].append((fit_mlp(Xall[idx].astype(float), y, seed)(Xall.astype(float)) == truth).mean())
for k, v in res.items():
    print(f"{k:8s}: clean-test acc mean {np.mean(v):.3f}  min {np.min(v):.3f}  (10 seeds)")
