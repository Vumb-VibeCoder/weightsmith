"""Compile weights from a spec by a fixed LAW (no randomness, no SGD).

Law: every hidden unit is one rule  "if ctx[pos_i] == c_i for all i in mask then token y".
  W1[pos*V+c, unit] = s ; b1[unit] = -s*(|mask|-0.5)   -> tanh ~ +1 only on exact match, ~ -1 otherwise
  W2[unit, y] = c ; b2[y] = c*#rules(y)                 -> logit[y] = c * sum_{rules->y}(h+1) = 2c per matched rule
Rules are minimised (drop context positions the data shows are irrelevant) and sorted canonically,
so the same spec always yields byte-identical weights."""
import hashlib
import numpy as np
from .model import K, VOCAB


def minimal_rules(X, Y):
    """Greedy, deterministic: drop positions 0..K-1 in order while the rule stays consistent with all data."""
    rules = set()
    for x, y in zip(X, Y):
        mask = list(range(K))
        for pos in range(K):
            trial = [m for m in mask if m != pos]
            same = np.all(X[:, trial] == x[trial], axis=1) if trial else np.ones(len(X), bool)
            if np.all(Y[same] == y):
                mask = trial
        rules.add((tuple(mask), tuple(int(x[m]) for m in mask), int(y)))
    return sorted(rules)


def compile_weights(X, Y, s=10.0, c=1.0):
    X, Y = np.asarray(X), np.asarray(Y)
    for x in {tuple(r) for r in X}:  # same context must not map to two targets
        ys = set(Y[np.all(X == np.array(x), axis=1)])
        if len(ys) > 1:
            raise ValueError(f"spec conflict: context {x} -> {sorted(ys)}")
    rules = minimal_rules(X, Y)
    V, R = len(VOCAB), len(rules)
    W1, b1, W2, b2 = np.zeros((K * V, R)), np.zeros(R), np.zeros((R, V)), np.zeros(V)
    for j, (mask, key, y) in enumerate(rules):
        for m, ch in zip(mask, key):
            W1[m * V + ch, j] = s
        b1[j] = -s * (len(mask) - 0.5)
        W2[j, y] = c
        b2[y] += c
    return {"E": np.eye(V), "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def weight_hash(p):
    h = hashlib.sha256()
    for k in sorted(p):
        h.update(k.encode() + np.ascontiguousarray(p[k], dtype="<f4").tobytes())
    return h.hexdigest()[:16]


def min_margin(p, X, Y):
    """Smallest (logit[target] - best other logit) over the spec; > 0 means the spec is satisfied everywhere."""
    from .model import forward
    _, _, lg = forward(p, np.asarray(X))
    n = np.arange(len(Y))
    t = lg[n, Y].copy()
    lg[n, Y] = -np.inf
    return float((t - lg.max(1)).min())
